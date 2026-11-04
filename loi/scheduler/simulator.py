"""
simulator.py — 统一的调度模拟驱动。

原实现把"驱动循环 + 结果统计"抄在每个 test/benchmark 里，且都用 `time.time()`
统计延迟、用"扫描 running 列表"检测完成——前者得到的是墙钟噪声，
后者因为 finished 请求当步就被移出 running 而**永远统计不到**（长尾测试
因此显示"短请求完成数=0"却依然 PASS）。本模块把这两件事一次性做对：

  - 时间：统一走 `virtual_clock`，1 step = step_ms，结果确定可复现；
  - 完成检测：按**对象引用**记录（不依赖请求当时是否还在 running 列表里）；
  - 终止条件：等待/运行/降级三个队列都空且所有请求已提交。

公式：
    latency_s(r)  = r.finished_at - r.arrived_at
    latency_ms(r) = latency_s(r) * 1000
    makespan_s    = steps * step_ms / 1000
    P_q (nearest-rank) = sorted_latencies[ceil(q/100 * N) - 1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .scheduler_v1 import FCFSScheduler, Request
from .virtual_clock import clock

DEFAULT_MAX_STEPS = 500_000


def percentile(values: Sequence[float], q: float) -> float:
    """
    最近秩（nearest-rank）百分位，和监控系统里的 P99 口径一致。
    原实现用 `sorted(x)[int(n*0.99)]`：n=16 时取到的是最大值（≈P100），
    小样本下系统性高估尾延迟。
    """
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = math.ceil(q / 100.0 * len(s)) - 1
    k = max(0, min(len(s) - 1, k))
    return float(s[k])


@dataclass
class SimResult:
    name: str
    steps: int = 0
    submitted: int = 0
    completed: int = 0
    unfinished: List[str] = field(default_factory=list)
    latencies_ms: Dict[str, float] = field(default_factory=dict)
    short_latencies_ms: List[float] = field(default_factory=list)
    long_latencies_ms: List[float] = field(default_factory=list)
    kv_peak_blocks: int = 0
    kv_over_budget_steps: int = 0
    preemptions: int = 0
    skipped_admissions: int = 0
    scheduler_stats: dict = field(default_factory=dict)

    @property
    def makespan_s(self) -> float:
        return self.steps * clock.step_ms / 1000.0

    def summary(self) -> dict:
        return {
            "name": self.name,
            "steps": self.steps,
            "makespan_s": round(self.makespan_s, 2),
            "submitted": self.submitted,
            "completed": self.completed,
            "unfinished": len(self.unfinished),
            "short_n": len(self.short_latencies_ms),
            "short_P50_ms": round(percentile(self.short_latencies_ms, 50), 1),
            "short_P99_ms": round(percentile(self.short_latencies_ms, 99), 1),
            "long_n": len(self.long_latencies_ms),
            "long_P50_ms": round(percentile(self.long_latencies_ms, 50), 1),
            "long_P99_ms": round(percentile(self.long_latencies_ms, 99), 1),
            "kv_peak_blocks": self.kv_peak_blocks,
            "kv_over_budget_steps": self.kv_over_budget_steps,
            "preemptions": self.preemptions,
            "skipped_admissions": self.skipped_admissions,
            "scheduler_stats": self.scheduler_stats,
        }


def run(scheduler: FCFSScheduler, requests: Sequence[Request],
        arrival_steps: Optional[Sequence[int]] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        name: str = "") -> SimResult:
    """
    跑完一整轮模拟。

    :param scheduler: 待评测的调度器实例（内部状态必须为空）
    :param requests:  全部请求对象
    :param arrival_steps: 每个请求的到达 step（默认全部 step 0 = 突发到达）
    :param max_steps: 安全上限；超限说明存在饥饿/丢请求，会体现在 unfinished

    .. warning::
       本函数会**就地修改**传入的 Request（写 `arrived_at` / `generated` /
       `started_at` / `finished_at`）。因此同一批请求对象**只能跑一次**：拿跑过一轮的
       对象再跑第二遍，`generated` 已是满值、`remaining` 为 0，所有请求会在第一步
       全部"完成"，延迟变成一步（20 ms）——**数字看着正常，其实全错**。

       这是实测踩到的坑：对比四个策略时若复用同一份 workload，只有第一个策略的
       结果是可信的。请为每次 `run()` 重新构造 workload；下面的检查会在传入已污染
       的请求时直接报错，而不是悄悄产生错误结果。
    """
    dirty = [r.rid for r in requests
             if getattr(r, "generated", 0) or getattr(r, "finished_at", None) is not None]
    if dirty:
        raise ValueError(
            f"传入的 {len(dirty)} 个请求对象已被上一轮模拟修改（例如 {dirty[:3]}），"
            f"复用会导致所有请求在第一步就'完成'。请为每次 run() 重新构造 workload。")

    clock.reset()

    reqs = list(requests)
    if arrival_steps is None:
        arrival_steps = [0] * len(reqs)
    if len(arrival_steps) != len(reqs):
        raise ValueError("arrival_steps 与 requests 数量不一致")

    # 到达时间由驱动统一盖章，避免依赖请求的构造顺序/构造时刻
    pending = sorted(
        [(int(st), i, r) for i, (st, r) in enumerate(zip(arrival_steps, reqs))],
        key=lambda x: (x[0], x[1]),
    )
    for st, _, r in pending:
        r.arrived_at = clock.steps_to_seconds(st)

    finished: Dict[str, float] = {}
    res = SimResult(name=name or type(scheduler).__name__, submitted=len(reqs))
    idx = 0
    steps = 0

    while steps < max_steps:
        while idx < len(pending) and pending[idx][0] <= steps:
            scheduler.submit(pending[idx][2])
            idx += 1

        if idx >= len(pending) and not scheduler.has_work:
            break

        active = scheduler.schedule()      # 本步要跑的请求（这些才可能在本步结束）
        # KV 会随生成增长：准入时够用 ≠ 生成过程中一直够用。
        # 这里如实记录"KV 已经超过预算"的步数——它量化的是 05 层（预算水位线 /
        # 抢占 / 换出）要解决的问题，而不是靠调度器准入就能消除的。
        if hasattr(scheduler, "_kv_used") and scheduler._kv_used() > getattr(
                scheduler, "max_kv_blocks", float("inf")):
            res.kv_over_budget_steps += 1
        clock.advance(1)
        scheduler.step()
        steps += 1

        # 按引用检测完成：请求当步就会被移出 running，扫描 running 必然漏统计；
        # 而 schedule() 的返回值正是"本步参与 decode 的请求"，逐个查引用即可。
        for r in active:
            if r.finished_at is not None and r.rid not in finished:
                finished[r.rid] = r.latency_s() or 0.0

    res.steps = steps
    res.completed = len(finished)
    res.latencies_ms = {rid: round(lat * 1000.0, 1) for rid, lat in finished.items()}
    res.unfinished = [r.rid for r in reqs if r.finished_at is None]

    for r in reqs:
        if r.rid not in finished:
            continue
        (res.long_latencies_ms if r.max_output_len >= 4096
         else res.short_latencies_ms).append(finished[r.rid] * 1000.0)

    stats = scheduler.stats()
    res.scheduler_stats = stats
    res.kv_peak_blocks = stats.get("kv_peak_blocks", 0)
    res.preemptions = stats.get("preemptions", 0)
    res.skipped_admissions = stats.get("skipped_admissions", 0)
    return res


__all__ = ["run", "percentile", "SimResult", "DEFAULT_MAX_STEPS"]
