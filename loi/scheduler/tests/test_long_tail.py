"""
tests/test_long_tail.py — 模拟 8K 输出阻塞 2K 输出的长尾场景。

对比 v1(FCFS) 与 v2(长输出感知) 下短请求的完成时间（尾延迟）。

修复记录：原实现用 `for r in list(s.running)` 检测短请求完成，但请求在
`step()` 里一完成就被移出 running，扫描必然为空 → 打印"短请求完成数=0"，
而断言 `len(sv2) >= len(sf)`（0 >= 0）依然 PASS。现在统一用 simulator 的
引用式统计，并断言真正想验证的性质。
"""

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_sched = importlib.import_module("loi.scheduler")
_sim = importlib.import_module("loi.scheduler.simulator")
_wl = importlib.import_module("loi.scheduler.workload")
_ru = importlib.import_module("loi.reporting")

# batch 必须被先到的长请求 + 短请求同时占满，才谈得上"阻塞"
BATCH, KV = 6, 8192
N_LONG, N_SHORT = 2, 16


def _run(cls, n_long=N_LONG, n_short=N_SHORT):
    reqs, arrivals = _wl.make_long_tail_workload(n_long=n_long, n_short=n_short)
    s = cls(max_batch_size=BATCH, max_kv_blocks=KV)
    return _sim.run(s, reqs, arrivals, name=cls.__name__)


def test_long_tail_blocking():
    v1 = _run(_sched.FCFSScheduler)
    v2 = _run(_sched.LongOutputAwareScheduler)

    assert v1.completed == v1.submitted, f"v1 未跑完: {v1.unfinished}"
    assert v2.completed == v2.submitted, f"v2 未跑完: {v2.unfinished}"
    # 原实现这里恒为 0（统计漏了），现在必须真的统计到全部短请求
    assert len(v1.short_latencies_ms) == N_SHORT, "v1 短请求统计数不对"
    assert len(v2.short_latencies_ms) == N_SHORT, "v2 短请求统计数不对"

    p99_v1 = _sim.percentile(v1.short_latencies_ms, 99)
    p99_v2 = _sim.percentile(v2.short_latencies_ms, 99)

    print(_ru.table(
        ["策略", "短P50(ms)", "短P99(ms)", "长P99(ms)", "makespan(s)"],
        [["v1 FCFS", f"{_sim.percentile(v1.short_latencies_ms, 50):.0f}", f"{p99_v1:.0f}",
          f"{_sim.percentile(v1.long_latencies_ms, 99):.0f}", f"{v1.makespan_s:.0f}"],
         ["v2 LongOutputAware", f"{_sim.percentile(v2.short_latencies_ms, 50):.0f}",
          f"{p99_v2:.0f}", f"{_sim.percentile(v2.long_latencies_ms, 99):.0f}",
          f"{v2.makespan_s:.0f}"]]))
    print(f"  短请求 P99 改善: {(1 - p99_v2 / p99_v1) * 100:.1f}%")

    # 核心命题：长输出感知调度显著降低短请求尾延迟（这正是长尾阻塞的解法）
    assert p99_v2 < p99_v1, f"v2 未改善短请求 P99: {p99_v2} vs {p99_v1}"
    print("[PASS] test_long_tail_blocking — v2 显著降低短请求尾延迟")


def test_all_strategies_complete():
    """四个策略都必须把所有请求跑完（没有任何请求被静默丢弃）。"""
    for cls in (_sched.FCFSScheduler, _sched.LongOutputAwareScheduler,
                _sched.AgingPriorityScheduler, _sched.DynamicBatchScheduler):
        res = _run(cls)
        assert res.completed == res.submitted, \
            f"{cls.__name__} 丢请求/未完成: {res.unfinished}"
        assert res.kv_peak_blocks <= KV, \
            f"{cls.__name__} 突破 KV 上限: {res.kv_peak_blocks} > {KV}"
    print("[PASS] test_all_strategies_complete — 四策略均无丢请求、未超 KV 上限")


def test_reproducible():
    """同样的负载必须得到完全相同的数值（原实现用墙钟，每次结果都不同）。"""
    a = _run(_sched.DynamicBatchScheduler)
    b = _run(_sched.DynamicBatchScheduler)
    assert a.latencies_ms == b.latencies_ms, "结果不可复现（是否又用回了墙钟？）"
    print("[PASS] test_reproducible — 结果确定可复现")


if __name__ == "__main__":
    test_long_tail_blocking()
    test_all_strategies_complete()
    test_reproducible()
