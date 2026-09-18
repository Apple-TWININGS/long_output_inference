"""
tests/test_prefill_decode.py — chunk size 调优 / P-D 占比分析 / CPU 阻塞追踪的回归测试。
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ct = importlib.import_module("02_prefill_decode_cpu_gpu.chunked_prefill_tuner")
pa = importlib.import_module("02_prefill_decode_cpu_gpu.prefill_decode_ratio_analyzer")
tc = importlib.import_module("02_prefill_decode_cpu_gpu.profiler.trace_cpu_blocking")
cd = importlib.import_module("02_prefill_decode_cpu_gpu.experiments.compare_disaggregated")
ci = importlib.import_module("02_prefill_decode_cpu_gpu.cpu_idle_monitor")

ChunkedPrefillTuner = ct.ChunkedPrefillTuner
PrefillDecodeRatioAnalyzer = pa.PrefillDecodeRatioAnalyzer
CPURhythmTracer = tc.CPURhythmTracer
CPUIdleMonitor = ci.CPUIdleMonitor


def test_decode_step_is_monotonic_in_chunk():
    t = ChunkedPrefillTuner(base_decode_ms=12.0, k=0.004, target_decode_ms=25.0)
    vals = [t.decode_step_ms(c) for c in (32, 64, 128, 256, 512, 1024, 2048)]
    assert vals == sorted(vals), "chunk 越大 decode 单步延迟必须单调不减"
    assert abs(t.decode_step_ms(2048) - (12.0 + 0.004 * 2048)) < 1e-9
    print("[PASS] test_decode_step_is_monotonic_in_chunk")


def test_tune_picks_largest_feasible_chunk():
    # 目标 16ms：12 + 0.004*chunk <= 16 → chunk <= 1000 → 扫描步长 32 下应取 992
    t = ChunkedPrefillTuner(base_decode_ms=12.0, k=0.004, target_decode_ms=16.0)
    res = t.tune(max_chunk=2048, step=32)
    assert res.feasible
    assert res.chunk_size == 992, res.chunk_size
    assert res.expected_decode_step_ms <= 16.0
    # 再大一个步长就超出目标（说明取到的是"最大的可行 chunk"）
    assert t.decode_step_ms(res.chunk_size + 32) > 16.0
    assert res.prefill_overhead_ratio > 1.0
    # 目标宽松时上限由 max_chunk 决定
    loose = ChunkedPrefillTuner(base_decode_ms=12.0, k=0.004, target_decode_ms=25.0)
    assert loose.tune(max_chunk=2048, step=32).chunk_size == 2048
    print("[PASS] test_tune_picks_largest_feasible_chunk", res.chunk_size,
          res.expected_decode_step_ms)


def test_tune_reports_infeasible_instead_of_silently_returning_32():
    """目标过严时不能假装 32 就是最优解，必须显式标记不可行。"""
    t = ChunkedPrefillTuner(base_decode_ms=40.0, k=0.004, target_decode_ms=25.0)
    res = t.tune(max_chunk=2048, step=32)
    assert res.feasible is False
    assert res.chunk_size == 32 and res.expected_decode_step_ms > 25.0
    assert res.scanned, "应带上扫描明细，便于调用方判断差距"
    print("[PASS] test_tune_reports_infeasible_instead_of_silently_returning_32")


def test_ratio_analyzer_says_decode_dominates():
    a = PrefillDecodeRatioAnalyzer()
    a.record_prefill(180.0)
    for _ in range(8192):
        a.record_decode_step(20.0)
    r = a.report()
    assert r["decode_steps"] == 8192
    assert r["decode_ratio"] > 0.99, "长输出场景 decode 必须是绝对主体"
    assert abs(r["prefill_ratio"] + r["decode_ratio"] - 1.0) < 1e-3
    assert r["avg_decode_step_ms"] == 20.0
    print("[PASS] test_ratio_analyzer_says_decode_dominates", r["decode_ratio"])


def test_cpu_rhythm_tracer_summary():
    tr = CPURhythmTracer()
    assert tr.last_step_ms == 0.0, "首次 step 之前读取不应 AttributeError"
    assert tr.summary() == {"steps_traced": 0, "block_events": 0}
    for _ in range(3):
        with tr.step():
            pass
    tr.record_block("tokenize", 4.0)
    tr.record_block("postprocess", 1.0)
    s = tr.summary()
    assert s["steps_traced"] == 3 and s["block_events"] == 2
    assert s["total_blocked_ms"] == 5.0 and s["worst_block"] == "tokenize"
    assert 0.0 <= s["blocked_ratio"] <= 1.0
    print("[PASS] test_cpu_rhythm_tracer_summary")


def test_disaggregation_lowers_decode_p99():
    res = cd.collect(verbose=False)
    a, b = res["results"]
    assert b["decode_p99_ms"] < a["decode_p99_ms"]
    assert b["steps_over_budget_ratio"] < a["steps_over_budget_ratio"]
    assert res["verdict"]["decode_total_reduction_pct"] > 0
    # 交织模式均值 28ms 本身就超过 25ms 预算 → 大部分步都超
    assert a["steps_over_budget_ratio"] > 0.3
    assert b["steps_over_budget_ratio"] == 0.0
    print("[PASS] test_disaggregation_lowers_decode_p99",
          res["verdict"])


def test_cpu_idle_monitor_degrades_gracefully():
    """Windows/容器里没有 /proc/stat，必须安全退化为 1.0 而不是抛异常。"""
    m = CPUIdleMonitor()
    ratio = m.sample()
    assert 0.0 <= ratio <= 1.0
    print("[PASS] test_cpu_idle_monitor_degrades_gracefully", ratio)


if __name__ == "__main__":
    test_decode_step_is_monotonic_in_chunk()
    test_tune_picks_largest_feasible_chunk()
    test_tune_reports_infeasible_instead_of_silently_returning_32()
    test_ratio_analyzer_says_decode_dominates()
    test_cpu_rhythm_tracer_summary()
    test_disaggregation_lowers_decode_p99()
    test_cpu_idle_monitor_degrades_gracefully()
