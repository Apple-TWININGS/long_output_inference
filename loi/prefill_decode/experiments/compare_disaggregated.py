"""
experiments/compare_disaggregated.py — 对比两种部署的端到端长输出延迟：
  A) prefill 与 decode 交织在同一 GPU（默认 Continuous Batching）
  B) prefill 专用节点 + decode 专用节点（disaggregated / 分离部署）

本模块用简化时延模型量化"分离"对 decode 节奏稳定性的收益。

注意：这里的单步延迟分布是**模型假设**（不是实测），模型显式写在下面，
任何人都可以替换成自己机器上的 profile 数据。报告里除了均值，还给出
P50/P95/P99 与"超出 decode 预算的步数占比"——长输出场景下 8192 步里
只要有 1% 的步被 prefill 抢占，尾延迟就被放大 82 步。

用法（Windows / Linux 一致）：
    python -m loi.prefill_decode.experiments.compare_disaggregated
"""

from __future__ import annotations

import importlib
import math
import os
import random
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_analyzer_mod = importlib.import_module(
    "loi.prefill_decode.prefill_decode_ratio_analyzer")
_sim = importlib.import_module("loi.scheduler.simulator")   # 复用百分位口径
_ru = importlib.import_module("loi.reporting")
PrefillDecodeRatioAnalyzer = _analyzer_mod.PrefillDecodeRatioAnalyzer

INPUT_LEN = 2048
OUTPUT_LEN = 8192
DECODE_BUDGET_MS = 25.0          # decode 单步延迟预算（抖动超过它就算"节奏被打断"）

# 两种部署的假设模型：(均值 ms, 标准差 ms, prefill 总耗时 ms)
#
# 实测校正（A800 80GB + Llama-3-8B 形状，见 docs/gpu_calibration.md）：
#   - prefill(2048) 实测 186ms（这里的 180/200 误差 3%，可用）
#   - 纯 decode 单步实测 21.2ms（这里的 16ms 偏低）
#   - **交织惩罚实测 3.41×**（即交织单步 ≈ 72ms），而这里假设的是 28/16 = 1.75×。
#     也就是本文件**低估**了分离部署的收益。注意 3.41× 是把 decode 与 chunked
#     prefill 串行执行得到的上界，真实引擎会部分重叠；要拿准数需在目标引擎上实测。
MODEL = {
    "interleaved": {"mean": 28.0, "sd": 8.0, "prefill_ms": 180.0,
                    "desc": "prefill 与 decode 在同一 GPU 交织，decode 被大块计算抢占"},
    "disaggregated": {"mean": 16.0, "sd": 2.0, "prefill_ms": 200.0,
                      "desc": "prefill 在专用节点，decode 节点节奏稳定（prefill 略慢：跨节点传 KV）"},
}
SEED = 0


def simulate(mode: str, input_len: int = INPUT_LEN, output_len: int = OUTPUT_LEN) -> dict:
    cfg = MODEL[mode]
    rng = random.Random(SEED)
    a = PrefillDecodeRatioAnalyzer()
    a.record_prefill(cfg["prefill_ms"])

    steps = [max(1.0, rng.gauss(cfg["mean"], cfg["sd"])) for _ in range(output_len)]
    for s in steps:
        a.record_decode_step(s)

    rep = a.report()
    over = sum(1 for s in steps if s > DECODE_BUDGET_MS)
    e2e_ms = cfg["prefill_ms"] + rep["decode_total_ms"]
    return {
        "mode": mode,
        "desc": cfg["desc"],
        "assumed_model": {"mean_ms": cfg["mean"], "sd_ms": cfg["sd"],
                          "prefill_ms": cfg["prefill_ms"], "seed": SEED},
        "decode_steps": rep["decode_steps"],
        "decode_p50_ms": round(_sim.percentile(steps, 50), 2),
        "decode_p95_ms": round(_sim.percentile(steps, 95), 2),
        "decode_p99_ms": round(_sim.percentile(steps, 99), 2),
        "decode_sd_ms": round(_stdev(steps), 2),
        "decode_total_ms": round(rep["decode_total_ms"], 1),
        "decode_total_s": round(rep["decode_total_ms"] / 1000.0, 1),
        "prefill_ms": rep["prefill_ms"],
        "e2e_s": round(e2e_ms / 1000.0, 1),
        "prefill_ratio": rep["prefill_ratio"],
        "decode_ratio": rep["decode_ratio"],
        "steps_over_budget": over,
        "steps_over_budget_ratio": round(over / len(steps), 4),
    }


def _stdev(xs: list) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def collect(verbose: bool = True) -> dict:
    a = simulate("interleaved")
    b = simulate("disaggregated")

    if verbose:
        print(f"load {INPUT_LEN} in / {OUTPUT_LEN} out; decode step budget "
              f"{DECODE_BUDGET_MS}ms (distribution is a model assumption, replaceable with a real profile)")
        rows = []
        for r in (a, b):
            rows.append([r["mode"], f"{r['decode_p50_ms']:.1f}", f"{r['decode_p95_ms']:.1f}",
                         f"{r['decode_p99_ms']:.1f}", f"{r['decode_sd_ms']:.1f}",
                         f"{r['decode_total_s']:.1f}", f"{r['e2e_s']:.1f}",
                         f"{r['steps_over_budget_ratio']:.1%}"])
        print(_ru.table(
            ["Deployment", "decode P50", "decode P95", "decode P99", "Std dev",
             "decode total(s)", "end-to-end(s)", f"over {DECODE_BUDGET_MS:.0f}ms share"], rows))
        print()
        print(f"  A interleaved : {a['desc']}")
        print(f"  B disaggregated: {b['desc']}")
        print(f"  decode total time down {(1 - b['decode_total_ms'] / a['decode_total_ms']) * 100:.1f}%; "
              f"decode share {a['decode_ratio']:.1%} (prefill only {a['prefill_ratio']:.1%})"
              f"→ the optimization focus is decode, see docs/problem_statement/typical_load_profile.md")

    assert b["decode_p99_ms"] < a["decode_p99_ms"], "disaggregation should make decode more stable"
    return {"experiment": "prefill_decode_disaggregation",
            "params": {"input_len": INPUT_LEN, "output_len": OUTPUT_LEN,
                       "decode_budget_ms": DECODE_BUDGET_MS, "seed": SEED,
                       "model_assumption": MODEL},
            "results": [a, b],
            "verdict": {
                "decode_total_reduction_pct": round(
                    (1 - b["decode_total_ms"] / a["decode_total_ms"]) * 100, 1),
                "decode_p99_reduction_pct": round(
                    (1 - b["decode_p99_ms"] / a["decode_p99_ms"]) * 100, 1),
                "over_budget_ratio_before": a["steps_over_budget_ratio"],
                "over_budget_ratio_after": b["steps_over_budget_ratio"],
            }}


def main(verbose: bool = True) -> dict:
    return collect(verbose=verbose)


if __name__ == "__main__":
    main()
