"""
tests/test_prefill_decode.py — chunk size 调优 / P-D 占比分析 / CPU 阻塞追踪的回归测试。
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ct = importlib.import_module("loi.prefill_decode.chunked_prefill_tuner")
pa = importlib.import_module("loi.prefill_decode.prefill_decode_ratio_analyzer")
tc = importlib.import_module("loi.prefill_decode.profiler.trace_cpu_blocking")
cd = importlib.import_module("loi.prefill_decode.experiments.compare_disaggregated")
ci = importlib.import_module("loi.prefill_decode.cpu_idle_monitor")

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


def test_from_gpu_profile_uses_measured_values():
    """
    用真实 GPU 实测数据构造 tuner：base/k 必须来自 JSON 而不是默认示例值，
    并且给出的建议必须与示例参数**明显不同**（这正是它存在的意义）。
    """
    t = ChunkedPrefillTuner.from_gpu_profile(target_decode_ms=25.0)
    calib = t.calibration
    assert t.base_decode == calib["measured_base_decode_ms"] == 21.183
    assert abs(t.k - 0.0997) < 0.002, t.k
    assert abs(t.k / 0.004) > 20, "实测 k 应比示例值大一个量级"
    assert "A800" in (calib["gpu"] or "")

    measured = t.tune(max_chunk=2048, step=32)
    assumed = ChunkedPrefillTuner(base_decode_ms=12.0, k=0.004,
                                  target_decode_ms=25.0).tune(max_chunk=2048, step=32)
    assert measured.chunk_size == 32 and assumed.chunk_size == 2048
    assert measured.chunk_size < assumed.chunk_size, "实测标定应给出更保守的 chunk"
    assert t.decode_step_ms(2048) > 200, "实测参数下 chunk=2048 的单步应有 200ms 量级"
    print("[PASS] test_from_gpu_profile_uses_measured_values",
          f"实测建议 chunk={measured.chunk_size} vs 示例建议 {assumed.chunk_size}")


def test_calibrated_chunk_size_arithmetic_matches_docs():
    """
    README 与 docs/gpu_calibration.md 用一段算式解释了"同一份 25ms 预算，
    为什么标定后是 chunk=32 而不是默认的 2048"。这里把那段算式钉死：
    参数一旦变动而文档没跟着改，测试就会失败。
    """
    target = 25.0
    t = ChunkedPrefillTuner.from_gpu_profile(target_decode_ms=target)
    base, k = t.base_decode, t.k

    # 纯 decode 单步已吃掉大部分预算，只剩很小一块留给 prefill（文档写 3.82ms）
    left = target - base
    assert 3.5 < left < 4.2, f"剩余预算 {left:.2f}ms 与文档中的 3.82ms 不符"
    # 换算成 token 数（文档写 ~38），按扫描步长 32 取整后得到 32
    assert 35 < left / k < 42, f"{left / k:.1f} tokens 与文档中的 ~38 不符"
    assert t.tune(max_chunk=2048, step=32).chunk_size == 32

    # chunk=2048 会把单步推到预算的约 9 倍（文档写 225ms / 9.0x）
    step_2048 = t.decode_step_ms(2048)
    assert 220 < step_2048 < 230, f"chunk=2048 单步 {step_2048:.1f}ms 与文档的 225ms 不符"
    assert 8.5 < step_2048 / target < 9.5
    print("[PASS] test_calibrated_chunk_size_arithmetic_matches_docs",
          f"base={base:.2f}ms k={k:.4f} -> chunk=32; "
          f"chunk=2048={step_2048:.1f}ms ({step_2048 / target:.1f}x budget)")


def test_from_gpu_profile_missing_file_raises():
    try:
        ChunkedPrefillTuner.from_gpu_profile(path="/nonexistent/gpu_profile.json")
    except FileNotFoundError as exc:
        assert "profile_real_gpu.py" in str(exc)
        print("[PASS] test_from_gpu_profile_missing_file_raises")
        return
    raise AssertionError("缺少实测文件时应抛 FileNotFoundError")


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


def test_from_gpu_profile_batch_aware_base():
    """
    `base_decode_ms` 必须能按 batch 取，否则 chunk 预算会被系统性高估。

    实测（A800，Llama-3-8B 形状）：纯 decode 单步 21.183 / 23.026 / 42.961 ms
    分别对应 batch 1 / 8 / 32。用 batch-1 的值去算生产（batch 6 甚至更高）的 chunk
    预算，等于假设"单条请求的步长"就是"批里的步长"——这是错的。
    """
    t1 = ChunkedPrefillTuner.from_gpu_profile(batch_size=1)
    assert abs(t1.base_decode - 21.183) < 1e-6
    assert t1.calibration["base_decode_source"] == "measured:batch1"
    assert t1.tune(step=32).chunk_size == 32          # 文档里的校准点

    t8 = ChunkedPrefillTuner.from_gpu_profile(batch_size=8)
    assert abs(t8.base_decode - 23.026) < 1e-6
    assert t8.calibration["base_decode_source"] == "measured:batch8"
    # 25 ms 预算下只剩 1.97 ms 给 prefill → 19.8 token，连 32 都放不进
    assert abs(t8.max_chunk_tokens() - 19.8) < 0.3, t8.max_chunk_tokens()
    assert t8.tune(step=32).feasible is False
    assert t8.tune(step=16).chunk_size == 16

    # batch 6 没有实测档位 → 线性插值，并**如实标注**是插值而非测量
    t6 = ChunkedPrefillTuner.from_gpu_profile(batch_size=6)
    assert 21.183 < t6.base_decode < 23.026
    assert t6.calibration["base_decode_source"] == "interpolated:batch1..batch8"
    assert abs(t6.base_decode - 22.499) < 1e-2

    # batch 32 时纯 decode 一步就超过 25 ms → 任何 chunk 都不可行
    t32 = ChunkedPrefillTuner.from_gpu_profile(batch_size=32)
    assert t32.max_chunk_tokens() < 0
    assert t32.tune(step=16).feasible is False
    print("[PASS] test_from_gpu_profile_batch_aware_base",
          {"b1": round(t1.max_chunk_tokens(), 1),
           "b6": round(t6.max_chunk_tokens(), 1),
           "b8": round(t8.max_chunk_tokens(), 1),
           "b32": round(t32.max_chunk_tokens(), 1)})


def test_calibrated_chunk_size_is_batch1_upper_bound():
    """
    文档里的 chunk=32 是 **batch-1 上界**，必须这样标注；生产 batch 下它只会更小。

    这条测试的作用是防止将来有人把 32 当成"通用推荐值"——那是把最乐观的单条步长
    当成批量步长用。
    """
    t1 = ChunkedPrefillTuner.from_gpu_profile(batch_size=1)
    t6 = ChunkedPrefillTuner.from_gpu_profile(batch_size=6)
    assert t6.max_chunk_tokens() < t1.max_chunk_tokens()
    assert t1.max_chunk_tokens() > 30 and t6.max_chunk_tokens() < 30
    print("[PASS] test_calibrated_chunk_size_is_batch1_upper_bound")


def test_no_mixing_base_from_one_model_with_k_of_another():
    """
    防一个我差点犯的错：拿 A 模型的 base 乘 B 模型的 k 去算绝对 chunk 大小。

    `docs/results/decode_step_vs_batch.json`（Qwen2.5-1.5B + vLLM CUDA graph，batch-1
    为 5.40 ms）与 `gpu_profile.json`（Llama-3-8B 形状 + transformers，batch-1 为
    21.18 ms）在 batch-1 就差 3.9 倍——混用会得出"chunk 可以到 196 token"这种
    与实际部署无关的数字。可迁移的只有 batch 惩罚的**相对倍数**。
    """
    dvb = importlib.import_module("json").load(open(
        os.path.join(_ROOT, "docs", "results", "decode_step_vs_batch.json"),
        encoding="utf-8"))
    prof = importlib.import_module("json").load(open(
        os.path.join(_ROOT, "docs", "results", "gpu_profile.json"),
        encoding="utf-8"))

    engine_b1 = dvb["rows"][0]["step_p50_ms"]
    profile_b1 = prof["measurements"]["decode_pure"]["batch1"]["p50_ms"]
    # 两者不可互换：差 3 倍以上，且模型与实现都不同
    assert engine_b1 < profile_b1 / 3, (engine_b1, profile_b1)
    # 产物里必须写明这条警告
    assert "不要" in dvb["warning"] or "不要" in dvb.get("warning", "")
    # 可迁移的是相对倍数：两条测量都显示 batch 惩罚随 batch 单调增
    eng = [r["step_p50_ms"] for r in dvb["rows"]]
    assert eng == sorted(eng), eng
    prof_vals = [prof["measurements"]["decode_pure"][k]["p50_ms"]
                 for k in ("batch1", "batch8", "batch32")]
    assert prof_vals == sorted(prof_vals), prof_vals
    print("[PASS] test_no_mixing_base_from_one_model_with_k_of_another",
          f"engine_b1={engine_b1} profile_b1={profile_b1}")


if __name__ == "__main__":
    test_decode_step_is_monotonic_in_chunk()
    test_tune_picks_largest_feasible_chunk()
    test_tune_reports_infeasible_instead_of_silently_returning_32()
    test_from_gpu_profile_uses_measured_values()
    test_from_gpu_profile_batch_aware_base()
    test_calibrated_chunk_size_is_batch1_upper_bound()
    test_no_mixing_base_from_one_model_with_k_of_another()
    test_calibrated_chunk_size_arithmetic_matches_docs()
    test_from_gpu_profile_missing_file_raises()
    test_ratio_analyzer_says_decode_dominates()
    test_cpu_rhythm_tracer_summary()
    test_disaggregation_lowers_decode_p99()
    test_cpu_idle_monitor_degrades_gracefully()
