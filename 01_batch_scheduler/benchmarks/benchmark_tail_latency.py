"""
benchmarks/benchmark_tail_latency.py — 对比 v1~v4 的尾延迟与防饿死能力。

两个场景（都基于 virtual_clock 的模拟时间，结果确定可复现）：

  A. 长尾阻塞（burst）：一批长请求与大量短请求同时到达，batch 立刻被占满。
     度量：短请求 P50/P99、长请求 P50/P99、makespan、KV 峰值。
     预期：v2+ 牺牲长请求换短请求尾延迟。

  B. 持续短请求压力（sustained）：短请求按固定间隔不断涌入，队列始终不为空。
     度量：长请求是否在有界时间内完成（防饿死）。
     预期：v2 无老化机制，长请求永远排不上；v3/v4 靠老化 + 强制准入兜底。

用法（Windows / Linux 一致）：
    python -m 01_batch_scheduler.benchmarks.benchmark_tail_latency
    python 01_batch_scheduler/benchmarks/benchmark_tail_latency.py
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# 数字前缀的包名不是合法 Python 标识符，无法用 import 语句直接引用 → 走 importlib
_sched = importlib.import_module("01_batch_scheduler")
_sim = importlib.import_module("01_batch_scheduler.simulator")
_wl = importlib.import_module("01_batch_scheduler.workload")
_ru = importlib.import_module("report_utils")

Request = _sched.Request
FCFSScheduler = _sched.FCFSScheduler
LongOutputAwareScheduler = _sched.LongOutputAwareScheduler
AgingPriorityScheduler = _sched.AgingPriorityScheduler
DynamicBatchScheduler = _sched.DynamicBatchScheduler
run_sim = _sim.run

# 统一实验参数：batch 6 / KV 预算 8192 blocks。
# 预算与 batch 必须紧到会产生准入竞争，否则四个调度器测得完全一样。
BATCH_SIZE = 6
KV_BLOCKS = 8192

# 场景 A
A_N_LONG, A_N_SHORT = 4, 32
A_MAX_STEPS = 200_000

# 场景 B（持续压力：短请求每 60 步来一个，30k 步内不断）
B_N_LONG, B_N_SHORT, B_GAP, B_MAX_STEPS = 2, 500, 60, 30_000

SCHEDULERS = [
    ("v1 FCFS", FCFSScheduler),
    ("v2 LongOutputAware", LongOutputAwareScheduler),
    ("v3 AgingPriority", AgingPriorityScheduler),
    ("v4 DynamicBatch", DynamicBatchScheduler),
]


def _build(cls, max_batch_size: int = BATCH_SIZE, max_kv_blocks: int = KV_BLOCKS):
    return cls(max_batch_size=max_batch_size, max_kv_blocks=max_kv_blocks)


def scenario_burst(verbose: bool = True) -> dict:
    rows, results = [], []
    for name, cls in SCHEDULERS:
        reqs, arrivals = _wl.make_long_tail_workload(n_long=A_N_LONG, n_short=A_N_SHORT)
        s = run_sim(_build(cls), reqs, arrivals, max_steps=A_MAX_STEPS, name=name).summary()
        results.append(s)
        rows.append([name, f"{s['short_P50_ms']:.0f}", f"{s['short_P99_ms']:.0f}",
                     f"{s['long_P50_ms']:.0f}", f"{s['long_P99_ms']:.0f}",
                     f"{s['completed']}/{s['submitted']}", f"{s['makespan_s']:.0f}",
                     s["kv_peak_blocks"], s["preemptions"]])

    if verbose:
        print(f"[A] 长尾阻塞场景：{A_N_LONG} 个 {8192}-out 长请求 + {A_N_SHORT} 个短请求"
              f"(256/512/1024/2048) 同时到达；batch={BATCH_SIZE}, KV={KV_BLOCKS} blocks")
        print(_ru.table(
            ["调度策略", "短P50", "短P99", "长P50", "长P99", "完成", "makespan", "KV峰值", "抢占"],
            rows))
        base = results[0]
        print()
        for r in results[1:]:
            d = (r["short_P99_ms"] / base["short_P99_ms"] - 1) * 100
            dl = (r["long_P99_ms"] / base["long_P99_ms"] - 1) * 100
            print(f"  相对 v1：{r['name']:20s} 短P99 {d:+6.1f}%   长P99 {dl:+6.1f}%")
        print("  （单位 ms，模拟时间；1 step = 20ms）")

    return {"scenario": "burst_long_tail",
            "params": {"batch_size": BATCH_SIZE, "kv_blocks": KV_BLOCKS,
                       "n_long": A_N_LONG, "n_short": A_N_SHORT, "step_ms": 20.0},
            "results": results}


def scenario_sustained(verbose: bool = True) -> dict:
    rows, results = [], []
    for name, cls in SCHEDULERS:
        reqs, arrivals = _wl.make_sustained_short_pressure(
            n_long=B_N_LONG, n_short=B_N_SHORT, arrival_gap_steps=B_GAP)
        res = run_sim(_build(cls), reqs, arrivals, max_steps=B_MAX_STEPS, name=name)
        s = res.summary()
        long_done = s["long_P99_ms"] if s["long_n"] == B_N_LONG else None
        capped = "未跑完" if s["completed"] < s["submitted"] else f"{s['makespan_s']:.0f}"
        results.append(s)
        rows.append([name, f"{s['completed']}/{s['submitted']}",
                     f"{s['long_n']}/{B_N_LONG}",
                     f"{long_done:.0f}" if long_done else "未完成",
                     f"{s['short_P50_ms']:.0f}", f"{s['short_P99_ms']:.0f}",
                     capped, s["preemptions"]])

    if verbose:
        print(f"\n[B] 持续短请求压力：{B_N_LONG} 个长请求(8192) + {B_N_SHORT} 个短请求"
              f"（开头 {6} 个与长请求同时到达占满 batch，之后每 {B_GAP} 步来一个）；"
              f"上限 {B_MAX_STEPS} 步")
        print(_ru.table(
            ["调度策略", "完成/总数", "长请求完成", "长请求P99", "短P50", "短P99",
             "makespan", "抢占"], rows,
            aligns=["left", "right", "right", "right", "right", "right", "right", "right"]))
        starved = [r["name"] for r in results if r["long_n"] < B_N_LONG]
        if starved:
            print(f"  ⚠ 长请求被饿死（未完成）: {', '.join(starved)}")
        else:
            print("  所有策略都完成了长请求（无人被饿死）")

    return {"scenario": "sustained_short_pressure",
            "params": {"batch_size": BATCH_SIZE, "kv_blocks": KV_BLOCKS,
                       "n_long": B_N_LONG, "n_short": B_N_SHORT,
                       "arrival_gap_steps": B_GAP, "max_steps": B_MAX_STEPS,
                       "step_ms": 20.0},
            "results": results}


def collect(verbose: bool = True) -> dict:
    a = scenario_burst(verbose=verbose)
    b = scenario_sustained(verbose=verbose)
    return {"experiment": "tail_latency", "scenarios": [a, b]}


def main(verbose: bool = True) -> dict:
    return collect(verbose=verbose)


if __name__ == "__main__":
    main()
