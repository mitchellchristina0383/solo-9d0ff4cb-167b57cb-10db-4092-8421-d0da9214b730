"""Flask HTTP 层测试：页面、回放 API、错误处理与内置源站/代理演示接口。"""

import pytest

from app import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


CLASSIC = "查代理\n换版 build-2\n推进时钟 20\n查代理\n推进时钟 20\n查代理"


def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "故障步骤回放台".encode() in resp.data


def test_healthz(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}


def test_api_replay_minimal(client):
    resp = client.post(
        "/api/replay",
        data={"record": CLASSIC, "ttl": "30", "replay_limit": "100",
              "initial_version": "build-1"},
    )
    assert resp.status_code == 200
    d = resp.get_json()
    assert d["status"] == "minimal"
    assert d["target_pair"] == ["build-2", "build-1"]
    assert d["shortest_steps"][-1]["op"] == "query"
    assert len(d["shortest_steps"]) == 3
    # 最短记录末步复现同一对版本。
    st = d["shortest_trace"]
    assert (st["final_origin_version"], st["final_proxy_version"]) == ("build-2", "build-1")
    assert st["reproduced"] is True


def test_api_replay_not_reproduced(client):
    resp = client.post(
        "/api/replay",
        data={"record": "查代理\n换版 build-2\n推进时钟 40\n查代理",
              "ttl": "30", "replay_limit": "100"},
    )
    d = resp.get_json()
    assert d["status"] == "not_reproduced"
    assert d["target_pair"] == ["build-2", "build-2"]


def test_api_replay_budget_exhausted(client):
    resp = client.post(
        "/api/replay",
        data={"record": CLASSIC, "ttl": "30", "replay_limit": "1"},
    )
    d = resp.get_json()
    assert d["status"] == "unverified"
    assert d["exhausted"] is True
    assert d["remaining_budget"] == 0


def test_api_validation_errors(client):
    # 空记录
    r1 = client.post("/api/replay", data={"record": "   "})
    assert r1.status_code == 400
    assert "操作记录为空" in r1.get_json()["error"]
    # 末步非查询
    r2 = client.post("/api/replay", data={"record": "换版 build-2"})
    assert r2.status_code == 400
    assert "末步必须固定为查询" in r2.get_json()["error"]
    # TTL 非法
    r3 = client.post("/api/replay", data={"record": "查代理", "ttl": "0"})
    assert r3.status_code == 400
    assert "TTL" in r3.get_json()["error"]


def test_demo_endpoints_stale_scenario(client):
    assert client.post("/demo/reset", data={"ttl": "30", "initial_version": "build-1"}).status_code == 200
    q1 = client.get("/demo/query").get_json()
    assert q1["served_from"] == "origin"
    assert q1["proxy_version"] == "build-1"
    client.post("/demo/deploy", data={"version": "build-2"})
    client.post("/demo/advance", data={"seconds": "20"})
    q2 = client.get("/demo/query").get_json()
    assert q2["served_from"] == "cache"
    assert q2["proxy_version"] == "build-1"  # 代理仍是旧构建号
    assert q2["origin_version"] == "build-2"
    client.post("/demo/advance", data={"seconds": "10"})  # 累计 30s，TTL 到边界
    q3 = client.get("/demo/query").get_json()
    assert q3["served_from"] == "origin"
    assert q3["proxy_version"] == "build-2"


def test_demo_reset_restores_initial_state(client):
    client.post("/demo/deploy", data={"version": "build-9"})
    client.post("/demo/reset", data={"ttl": "15", "initial_version": "build-1"})
    d = client.get("/demo/query").get_json()
    assert d["origin_version"] == "build-1"
    assert d["proxy_version"] == "build-1"
    assert d["clock"] == 0


FALSE_MINIMAL_RECORD = (
    "查代理\n查代理\n换版 build-2\n查代理\n推进时钟 30\n换版 build-3\n"
    "查代理\n查代理\n查代理\n查代理\n换版 build-4\n推进时钟 10\n查代理"
)


def test_api_limit_one_no_extra_replay_and_full_original_trace(client, monkeypatch):
    import app.replay.minimize as minimize_mod

    real = minimize_mod.replay_record
    state = {"calls": 0}

    def spy(*args, **kwargs):
        state["calls"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(minimize_mod, "replay_record", spy)

    resp = client.post(
        "/api/replay",
        data={"record": CLASSIC, "ttl": "30", "replay_limit": "1"},
    )
    assert resp.status_code == 200
    d = resp.get_json()
    # Web 层不再为 original_trace 额外回放；整个请求只实际回放 1 次。
    assert state["calls"] == 1
    assert d["replays_used"] == 1
    assert d["replay_limit"] == 1
    assert d["remaining_budget"] == 0
    assert d["status"] == "unverified"
    assert d["exhausted"] is True
    # 网页仍拿到完整原轨迹（6 步），而不是截断后的。
    assert len(d["original_trace"]["trace"]) == len(CLASSIC.splitlines())
    assert len(d["original_result"]["trace"]) == len(CLASSIC.splitlines())


def test_api_replay_log_numbers_sequential_and_count_matches(client):
    resp = client.post(
        "/api/replay",
        data={"record": CLASSIC, "ttl": "30", "replay_limit": "100"},
    )
    d = resp.get_json()
    replay_rows = [row for row in d["log"] if row["kind"] != "结论"]
    assert len(replay_rows) == d["replays_used"]
    assert [row["replay_no"] for row in replay_rows] == list(
        range(1, d["replays_used"] + 1)
    )


def test_api_false_minimal_scenario_is_now_verified(client):
    resp = client.post(
        "/api/replay",
        data={
            "record": FALSE_MINIMAL_RECORD,
            "ttl": "20",
            "replay_limit": "100",
        },
    )
    assert resp.status_code == 200
    d = resp.get_json()
    assert d["status"] == "minimal"
    assert d["target_pair"] == ["build-2", "build-1"]
    assert [s["raw"] for s in d["shortest_steps"]] == [
        "查代理",
        "换版 build-2",
        "查代理",
    ]
    # 必须真的带逐一回删核验记录，且最终两个前置操作核验均未复现。
    checks = [row for row in d["log"] if row["kind"] == "单删核验"]
    assert len(checks) >= 2
    assert all(row["reproduced"] is False for row in checks[-2:])
    # 完整原轨迹仍为全部 13 步。
    assert len(d["original_trace"]["trace"]) == 13
