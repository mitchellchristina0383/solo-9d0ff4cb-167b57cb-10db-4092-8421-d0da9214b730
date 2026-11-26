"""记录缩短器测试：精简完毕、预算耗尽、未复现即停止。"""

import pytest

import app.replay.minimize as minimize_mod
from app.replay import ReplayError, minimize_record, parse_record, replay_record


CLASSIC = "查代理\n换版 build-2\n推进时钟 20\n查代理\n推进时钟 20\n查代理"
MINIMAL_STALE = "查代理\n换版 build-2\n查代理"

# 旧实现会误报 minimal 的记录：第一次旧版在第 4 步 (build-2/build-1)，
# 其后末次查询早已恢复；截断出的 4 步前缀含两个重复的首个“查代理”，
# 任删其中一个仍能在末步复现，真正最短只有 3 步。
FALSE_MINIMAL = (
    "查代理\n查代理\n换版 build-2\n查代理\n推进时钟 30\n换版 build-3\n"
    "查代理\n查代理\n查代理\n查代理\n换版 build-4\n推进时钟 10\n查代理"
)

# 第一次旧版对是 (build-2, build-1)，后面还出现过另一对 (build-3, build-2)，
# 末次查询恢复为 (build-3, build-3)。
MULTI_STALE = (
    "查代理\n换版 build-2\n查代理\n推进时钟 30\n查代理\n"
    "换版 build-3\n查代理\n推进时钟 30\n查代理"
)


def steps(text: str):
    return parse_record(text)


class TestMinimizeMinimal:
    def test_classic_record_reduces_to_three_steps(self):
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=100)
        assert report.status == "minimal"
        assert report.checks_done is True
        assert report.exhausted is False
        assert [s.raw for s in report.shortest_steps] == MINIMAL_STALE.split("\n")
        # 末步固定查询，且复现同一对版本。
        assert report.shortest_steps[-1].op == "query"
        assert report.target_pair == ("build-2", "build-1")
        assert report.shortest_trace.reproduced is True
        # 连“推进时钟”都可省：换版后立刻查询，缓存里仍是旧构建号。
        assert all(s.op != "advance" for s in report.shortest_steps)

    def test_each_single_prefix_deletion_fails_to_reproduce(self):
        """需求口径：单独删掉任一前置操作都无法复现，才算精简完毕。"""
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=100)
        minimal = report.shortest_steps
        prefix = minimal[:-1]
        tail = minimal[-1:]
        for i in range(len(prefix)):
            candidate = prefix[:i] + prefix[i + 1:] + tail
            result = replay_record(
                candidate, ttl=30,
                target_origin_version="build-2",
                target_proxy_version="build-1",
            )
            assert result.reproduced is False, f"删除第 {i + 1} 个前置操作后竟然仍复现"

    def test_irrelevant_advance_removed(self):
        # 额外的无关等待在 TTL 内，应被缩掉。
        text = "查代理\n推进时钟 1\n换版 build-2\n推进时钟 20\n查代理"
        report = minimize_record(steps(text), ttl=30, replay_limit=100)
        assert report.status == "minimal"
        raws = [s.raw for s in report.shortest_steps]
        assert "推进时钟 1" not in raws
        assert "推进时钟 20" not in raws  # 换版后立刻查即可见旧版
        assert report.target_pair == ("build-2", "build-1")

    def test_budget_respected(self):
        # limit=1 只够原记录首跑，必然未核完；兜底截断给出末步即复现的记录。
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=1)
        assert report.status == "unverified"
        assert report.exhausted is True
        assert report.checks_done is False
        assert report.replays_used == 1
        assert report.shortest_steps[-1].op == "query"
        assert len(report.shortest_steps) < len(report.original_steps)
        assert report.target_pair == ("build-2", "build-1")

    def test_budget_runs_out_midway_marks_unverified(self):
        # 给少量预算，允许部分缩减但无法完成单删核验。
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=2)
        assert report.status == "unverified"
        assert report.exhausted is True
        # 最短记录必须仍然可复现目标版本对。
        check = replay_record(
            report.shortest_steps, ttl=30,
            target_origin_version=report.target_pair[0],
            target_proxy_version=report.target_pair[1],
        )
        assert check.reproduced is True
        assert (check.final_origin_version, check.final_proxy_version) == (
            "build-2", "build-1",
        )

    def test_every_attempt_is_separate_replay_and_counted(self):
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=100)
        # 结论行不是回放，其余日志每行对应一次从同一初态开始的回放。
        replay_logs = [entry for entry in report.log if entry["kind"] != "结论"]
        assert report.replays_used == len(replay_logs)
        assert report.replays_used <= 100
        # 每次尝试都从同一初态：日志里同长度尝试的版本对应一致。
        for entry in replay_logs:
            if entry["origin_version"] is not None:
                assert entry["proxy_version"] in {"build-1", "build-2"}


class TestNotReproduced:
    def test_no_stale_read_stops_and_reports_both_versions(self):
        # TTL 已过，代理回源，末步两边版本一致。
        text = "查代理\n换版 build-2\n推进时钟 40\n查代理"
        report = minimize_record(steps(text), ttl=30, replay_limit=100)
        assert report.status == "not_reproduced"
        assert report.replays_used == 1  # 只跑原记录，立即停止
        assert report.target_pair == ("build-2", "build-2")
        assert report.shortest_steps == report.original_steps

    def test_invalid_limit(self):
        with pytest.raises(ReplayError, match="回放次数上限"):
            minimize_record(steps(MINIMAL_STALE), ttl=30, replay_limit=0)


def _single_deletions_all_fail(report, ttl=30):
    """独立复核：删掉返回记录的任一前置操作后都无法在末步复现。"""
    target = report.target_pair
    prefix = report.shortest_steps[:-1]
    tail = report.shortest_steps[-1:]
    for i in range(len(prefix)):
        candidate = prefix[:i] + prefix[i + 1:] + tail
        result = replay_record(
            candidate, ttl=ttl,
            target_origin_version=target[0],
            target_proxy_version=target[1],
        )
        if result.reproduced:
            return False, i
    return True, None


def _install_replay_spy(monkeypatch):
    real = minimize_mod.replay_record
    state = {"calls": 0}

    def spy(*args, **kwargs):
        state["calls"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(minimize_mod, "replay_record", spy)
    return state


class TestUnifiedReplayBudget:
    def test_limit_one_performs_exactly_one_actual_replay(self, monkeypatch):
        # 回归：旧实现在 limit=1 时仍会偷偷回放“兜底截断”，Web 层还会再
        # 回放一次原轨迹；现在所有实际回放共用同一上限，limit=1 只回放一次。
        state = _install_replay_spy(monkeypatch)
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=1)
        assert state["calls"] == 1
        assert report.replays_used == 1
        assert report.status == "unverified"
        assert report.exhausted is True
        assert report.checks_done is False
        # 唯一一次回放就是完整原记录，完整轨迹仍在。
        assert len(report.original_result.trace) == len(steps(CLASSIC))

    @pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 8, 13, 40, 100])
    def test_actual_calls_equal_reported_count_and_never_exceed(
        self, monkeypatch, limit
    ):
        state = _install_replay_spy(monkeypatch)
        report = minimize_record(steps(FALSE_MINIMAL), ttl=20, replay_limit=limit)
        assert state["calls"] == report.replays_used
        assert state["calls"] <= limit
        # 每条非结论日志恰好对应一次计数内的实际回放，编号连续不重复。
        replay_logs = [e for e in report.log if e["kind"] != "结论"]
        assert len(replay_logs) == report.replays_used
        assert [e["replay_no"] for e in replay_logs] == list(
            range(1, report.replays_used + 1)
        )

    def test_limit_one_returns_trace_proven_cut(self):
        report = minimize_record(steps(CLASSIC), ttl=30, replay_limit=1)
        # 截断到第一次旧版查询（第 4 步），该前缀由首跑轨迹直接证实。
        assert len(report.shortest_steps) == 4
        assert report.shortest_steps[-1].op == "query"
        assert report.shortest_trace.reproduced is True
        assert (
            report.shortest_trace.final_origin_version,
            report.shortest_trace.final_proxy_version,
        ) == ("build-2", "build-1")


class TestFalseMinimalFixed:
    def test_redundant_leading_queries_are_removed_and_verified(self):
        report = minimize_record(
            steps(FALSE_MINIMAL), ttl=20, replay_limit=100
        )
        assert report.target_pair == ("build-2", "build-1")
        assert report.status == "minimal"
        assert report.checks_done is True
        assert report.exhausted is False
        assert [s.raw for s in report.shortest_steps] == [
            "查代理",
            "换版 build-2",
            "查代理",
        ]
        ok, idx = _single_deletions_all_fail(report, ttl=20)
        assert ok, f"删除第 {idx} 个前置操作仍复现，却被标成 minimal"

    def test_minimal_verification_log_covers_every_prefix_op(self):
        report = minimize_record(
            steps(FALSE_MINIMAL), ttl=20, replay_limit=100
        )
        # 最终返回 3 步 => 2 个前置操作，最后一轮必须各有一条“单删核验”
        # 且结果都是未复现。
        checks = [e for e in report.log if e["kind"] == "单删核验"]
        assert checks, "缺少逐一回删核验记录"
        final_two = checks[-2:]
        assert all(e["reproduced"] is False for e in final_two)


class TestFirstStalePairTarget:
    def test_target_is_first_stale_pair_not_later_one(self):
        report = minimize_record(steps(MULTI_STALE), ttl=30, replay_limit=100)
        assert report.target_pair == ("build-2", "build-1")
        assert report.target_pair != ("build-3", "build-2")
        assert report.status == "minimal"
        assert [s.raw for s in report.shortest_steps] == [
            "查代理",
            "换版 build-2",
            "查代理",
        ]
        ok, idx = _single_deletions_all_fail(report, ttl=30)
        assert ok, f"删除第 {idx} 个前置操作仍复现"
