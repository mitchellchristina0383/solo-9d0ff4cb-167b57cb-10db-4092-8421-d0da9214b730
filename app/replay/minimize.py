"""操作记录缩短（最小化）。

策略：
1. 先从同一初态完整回放原记录（计入上限的第 1 次实际回放），在轨迹中找
   第一次“代理版本 ≠ 源站版本”的查询，以该 (源站版本, 代理版本) 作为
   复现目标对，并记下该步位置。
2. 第一次回放的轨迹前缀（截断到第一次读到旧版的查询步）本身就已经在末步
   复现了目标版本对；由于引擎确定性、每次从同一初态回放，这份“基准记录”
   由首跑直接证实，截取轨迹即可，**不再额外发起一次计划外回放**。
3. 随后用 Zeller ddmin 式的分块删除高效缩短（粗粒度阶段）。
4. 最后对“当前准备返回的最短记录”做强制性的逐一回删核验：依次单独删掉
   它的每个前置操作并实际回放；只要有一步删除后仍在末步复现，就采用这条
   更短记录并重新开始核验。只有完整轮核验下来“任删一步都无法复现”，才
   标记 ``minimal``（精简完毕）。

次数口径（与需求对齐）：
- 首跑、试删、逐一核验以及任何用于生成报告轨迹的实际回放，都经过同一个
  预算网关，严格满足 ``replays_used <= replay_limit``；
- 预算耗尽而逐一核验尚未完成时，状态置 ``unverified``（未核完），返回迄今
  已证实可在末步复现的最短记录。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .engine import ReplayResult, Step, replay_record
from .errors import ReplayError


@dataclass
class MinimizeReport:
    status: str  # minimal | unverified | not_reproduced | error
    original_steps: List[Step]
    shortest_steps: List[Step]
    ttl: int
    initial_version: str
    target_pair: Optional[Tuple[str, str]]
    replays_used: int
    replay_limit: int
    checks_done: bool
    exhausted: bool
    log: List[Dict[str, Any]] = field(default_factory=list)
    shortest_trace: Optional[ReplayResult] = None
    original_result: Optional[ReplayResult] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "original_steps": [s.to_dict() for s in self.original_steps],
            "shortest_steps": [s.to_dict() for s in self.shortest_steps],
            "ttl": self.ttl,
            "initial_version": self.initial_version,
            "target_pair": list(self.target_pair) if self.target_pair else None,
            "replays_used": self.replays_used,
            "replay_limit": self.replay_limit,
            "remaining_budget": max(0, self.replay_limit - self.replays_used),
            "checks_done": self.checks_done,
            "exhausted": self.exhausted,
            "log": self.log,
            "shortest_trace": (
                self.shortest_trace.to_dict() if self.shortest_trace else None
            ),
            "original_result": (
                self.original_result.to_dict() if self.original_result else None
            ),
            "error": self.error,
        }


def _split_chunks(seq: List[Step], n: int) -> List[Tuple[int, int]]:
    """把 seq 尽量均分为 n 段，返回每段的 (起, 止) 下标（左闭右开）。"""
    length = len(seq)
    k, b = divmod(length, n)
    ranges: List[Tuple[int, int]] = []
    pos = 0
    for i in range(n):
        size = k + (1 if i < b else 0)
        ranges.append((pos, pos + size))
        pos += size
    return ranges


def _find_first_stale(
    result: ReplayResult,
) -> Tuple[Optional[Tuple[str, str]], Optional[int]]:
    """找轨迹中第一次“代理读到旧版”的查询。

    返回 ``((源站版本, 代理版本), 该步 index)``；整条轨迹没有陈旧查询时
    返回 ``(None, None)``。陈旧定义：该查询时刻代理版本 ≠ 源站版本。
    """
    for row in result.trace:
        if row.op == "query" and row.proxy_version != row.origin_version:
            return (row.origin_version, row.proxy_version), row.index
    return None, None


def _find_stale_pair(result: ReplayResult) -> Optional[Tuple[str, str]]:
    """兼容旧调用：只返回第一次陈旧查询的 (源站版本, 代理版本)。"""
    pair, _index = _find_first_stale(result)
    return pair


def _prefix_result(
    first: ReplayResult, keep: int, target_pair: Tuple[str, str]
) -> ReplayResult:
    """从首跑完整轨迹中截取前 ``keep`` 步，构造对应前缀记录的回放结果。

    引擎每次从同一初态确定性回放，因此原记录前 ``keep`` 步在首跑轨迹中的
    样子，与单独回放这条前缀记录完全一致；这不是一次新的实际回放，不占预算。
    """
    rows = list(first.trace[:keep])
    last = rows[-1]
    return ReplayResult(
        ok=True,
        trace=rows,
        final_origin_version=last.origin_version,
        final_proxy_version=last.proxy_version,
        target_origin_version=target_pair[0],
        target_proxy_version=target_pair[1],
        reproduced=(
            last.origin_version == target_pair[0]
            and last.proxy_version == target_pair[1]
        ),
    )


def minimize_record(
    steps: List[Step],
    *,
    ttl: int,
    initial_version: str = "build-1",
    replay_limit: int = 100,
) -> MinimizeReport:
    """对已解析的操作记录执行缩短，全程受 ``replay_limit`` 约束。"""
    if replay_limit < 1:
        raise ReplayError("回放次数上限必须 >= 1")
    if not steps or steps[-1].op != "query":
        raise ReplayError("记录的末步必须固定为查询（查代理 / query）")

    limit = int(replay_limit)
    log: List[Dict[str, Any]] = []
    used = 0

    # ---- 第 1 次实际回放：完整原记录（上限 >=1，必定执行）。----
    used += 1
    first = replay_record(list(steps), ttl=ttl, initial_version=initial_version)
    target_pair, stale_index = _find_first_stale(first)
    log.append(
        {
            "replay_no": used,
            "kind": "原记录",
            "note": (
                "从同一初态回放原始记录，"
                + (
                    f"在第 {stale_index} 步第一次查到旧版，确定目标版本对"
                    if target_pair is not None
                    else "未在任何查询步读到旧版"
                )
            ),
            "length": len(steps),
            "reproduced": None,
            "origin_version": first.final_origin_version,
            "proxy_version": first.final_proxy_version,
            "remaining_budget": limit - used,
        }
    )

    # 原记录没有读到旧版：报出末步两边版本并停止，不做缩短。
    if target_pair is None:
        pair = (first.final_origin_version, first.final_proxy_version)
        log.append(
            {
                "replay_no": used,
                "kind": "结论",
                "note": (
                    f"所有查询步代理版本均与源站一致"
                    f"（末步：源站 {first.final_origin_version} / "
                    f"代理 {first.final_proxy_version}），未读到旧版，停止"
                ),
                "length": len(steps),
                "reproduced": False,
                "origin_version": first.final_origin_version,
                "proxy_version": first.final_proxy_version,
                "remaining_budget": limit - used,
            }
        )
        return MinimizeReport(
            status="not_reproduced",
            original_steps=list(steps),
            shortest_steps=list(steps),
            ttl=ttl,
            initial_version=initial_version,
            target_pair=pair,
            replays_used=used,
            replay_limit=limit,
            checks_done=False,
            exhausted=False,
            log=log,
            shortest_trace=first,
            original_result=first,
        )

    assert stale_index is not None
    pair = target_pair

    def run(candidate: List[Step], kind: str, note: str) -> Optional[ReplayResult]:
        """执行一次实际回放并计入同一上限；预算耗尽时返回 None（不回放）。"""
        nonlocal used
        if used >= limit:
            return None
        used += 1
        result = replay_record(
            candidate,
            ttl=ttl,
            initial_version=initial_version,
            target_origin_version=pair[0],
            target_proxy_version=pair[1],
        )
        reproduced = (
            result.final_origin_version == pair[0]
            and result.final_proxy_version == pair[1]
        )
        result.reproduced = reproduced
        log.append(
            {
                "replay_no": used,
                "kind": kind,
                "note": note,
                "length": len(candidate),
                "reproduced": reproduced,
                "origin_version": result.final_origin_version,
                "proxy_version": result.final_proxy_version,
                "remaining_budget": limit - used,
            }
        )
        return result

    # 已证实末步复现目标对的最短记录。初始基准 = 首跑轨迹前缀
    # （截断到第一次读到旧版的查询步），由第 1 次回放直接证实。
    cut = stale_index
    best: List[Step] = list(steps[:cut])
    best_result: ReplayResult = _prefix_result(first, cut, pair)

    # ---- 粗粒度 ddmin 分块删除：高效寻找更短的可复现记录。----
    # 仍在“完整前置 + 原末步查询”的空间里搜索，保留算法原有的搜索广度。
    seq: List[Step] = list(steps[:-1])
    tail: List[Step] = [steps[-1]]
    n = 2
    while seq:
        if used >= limit:
            break
        n = min(n, len(seq))
        # 纯单元素粒度的删除统一交给后面的“返回记录逐一回删核验”阶段，
        # 避免对同一结论做重复回放；这里只跑至少含一个多元素块的划分。
        if n >= len(seq):
            break
        ranges = _split_chunks(seq, n)
        reduced = False
        budget_done = False
        for start, end in ranges:
            if used >= limit:
                budget_done = True
                break
            removed = seq[start:end]
            candidate = seq[:start] + seq[end:] + tail
            removed_desc = "、".join(s.raw for s in removed)
            result = run(candidate, "缩短尝试", f"尝试删除：{removed_desc}")
            if result is None:
                budget_done = True
                break
            if result.reproduced:
                seq = seq[:start] + seq[end:]
                reduced = True
                if len(candidate) < len(best):
                    best = list(candidate)
                    best_result = result
                n = max(n - 1, 2)
                break
        if budget_done:
            break
        if reduced:
            continue
        n = min(n * 2, len(seq))

    # ---- 强制性逐一回删核验（唯一的 minimal 判定口径）。----
    # 对“当前准备返回的 best”逐个删除其前置操作并实际回放；一旦某一步删除
    # 后仍复现，就采用更短记录并在更短记录上重新开始整轮核验。只有完整一轮
    # 所有前置操作都核过、且无一复现，才算核验完成。
    verification_done = False
    while True:
        prefix = best[:-1]
        if not prefix:
            # 只剩末步查询：没有前置操作需要核验，空真命题，直接算核完。
            verification_done = True
            break

        deleted = False
        completed_all = True
        i = 0
        while i < len(prefix):
            if used >= limit:
                completed_all = False
                break
            candidate = prefix[:i] + prefix[i + 1:] + best[-1:]
            target_step = prefix[i]
            result = run(
                candidate,
                "单删核验",
                f"逐一核验：尝试单独删除第 {i + 1} 个前置操作「{target_step.raw}」并核对末步",
            )
            if result is None:
                completed_all = False
                break
            if result.reproduced:
                # 删了仍复现：原记录还能缩短，采用这条更短的已证实记录。
                best = list(candidate)
                best_result = result
                deleted = True
                break  # 在更短的记录上重新开始整轮核验
            i += 1

        if deleted:
            continue
        verification_done = completed_all
        break

    checks_done = verification_done
    status = "minimal" if verification_done else "unverified"
    exhausted = not verification_done

    if verification_done:
        note = (
            f"已逐一实际回放核验返回记录的全部 {max(len(best) - 1, 0)} 个前置操作："
            "单独删除其中任一步后，末步均无法复现目标版本对，精简完毕"
        )
    else:
        note = (
            f"回放次数上限 {limit} 已用 {used} 次，返回记录的前置操作尚未逐一核完；"
            "以下是已证实末步可复现的最短记录，标记为未核完"
        )
    log.append(
        {
            "replay_no": used,
            "kind": "结论",
            "note": note,
            "length": len(best),
            "reproduced": True,
            "origin_version": pair[0],
            "proxy_version": pair[1],
            "remaining_budget": max(0, limit - used),
        }
    )

    return MinimizeReport(
        status=status,
        original_steps=list(steps),
        shortest_steps=best,
        ttl=ttl,
        initial_version=initial_version,
        target_pair=pair,
        replays_used=used,
        replay_limit=limit,
        checks_done=checks_done,
        exhausted=exhausted,
        log=log,
        shortest_trace=best_result,
        original_result=first,
    )
