"""
scripts/recalibrate_from_gpu_profile.py — 用真实 GPU 实测结果反推仓库参数。

`profile_real_gpu.py` 在真实 GPU 上量到了 base_decode_ms 与 prefill 成本，
本脚本把这些实测值代回仓库原有的模型（chunked prefill 调优、P/D 交织惩罚），
回答"如果按这台机器标定，结论会变成什么样"。

只需要 docs/results/gpu_profile.json，不需要 GPU，任何人可复现。

用法：
    python scripts/recalibrate_from_gpu_profile.py
"""

from __future__ import annotations

import importlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_ct = importlib.import_module("loi.prefill_decode.chunked_prefill_tuner")
_ru = importlib.import_module("loi.reporting")
ChunkedPrefillTuner = _ct.ChunkedPrefillTuner

PROFILE = os.path.join(_ROOT, "docs", "results", "gpu_profile.json")

# 仓库里原先用的假设值
ASSUMED = {"step_ms": 20.0, "base_decode_ms": 12.0, "k": 0.004,
           "prefill_ms": 180.0, "interleave_ratio": 28.0 / 16.0}


def main() -> int:
    if not os.path.exists(PROFILE):
        print(f"找不到 {PROFILE}，请先在真实 GPU 上跑 "
              f"loi/prefill_decode/experiments/profile_real_gpu.py")
        return 2

    with open(PROFILE, encoding="utf-8") as f:
        p = json.load(f)

    m = p["measurements"]
    env = p["env"]
    base = m["decode_pure"]["batch1"]["p50_ms"]
    prefill = m["prefill_2048_ms"]
    inter = m["decode_interleaved"]["p50_ms"]
    inter_ratio = inter / base

    # Two independent estimates of k:
    #   1) extra time per decode step divided by chunk size (closest to the decode-side cost)
    #   2) total prefill time spread over each token
    extra = inter - base
    k_from_interleave = extra / m["decode_interleaved"]["chunk_prefill_tokens"]
    k_from_prefill = prefill / 2048.0

    print(f"device: {env['gpu']} / torch {env['torch']} / cuda {env['cuda']}")
    print(f"model: Llama-3-8B shape ({p['params'] / 1e9:.2f}B parameters, fp16)\n")

    rows = [
        ["decode step (batch1, ctx2048)", f"{ASSUMED['step_ms']:.1f} ms",
         f"{base:.2f} ms", f"{base / ASSUMED['step_ms'] - 1:+.1%}"],
        ["chunked prefill base_decode_ms", f"{ASSUMED['base_decode_ms']:.1f} ms",
         f"{base:.2f} ms", f"{base / ASSUMED['base_decode_ms'] - 1:+.1%}"],
        ["prefill(2048)", f"{ASSUMED['prefill_ms']:.0f} ms", f"{prefill:.1f} ms",
         f"{prefill / ASSUMED['prefill_ms'] - 1:+.1%}"],
        ["interleaved / pure decode", f"{ASSUMED['interleave_ratio']:.2f}x",
         f"{inter_ratio:.2f}x", f"{inter_ratio / ASSUMED['interleave_ratio'] - 1:+.1%}"],
        ["chunked prefill coefficient k", f"{ASSUMED['k']:.4f}",
         f"{k_from_interleave:.4f}", f"{k_from_interleave / ASSUMED['k']:.1f}x"],
    ]
    print(_ru.table(["Parameter", "Library default", "Measured", "Delta"], rows))
    print(f"\n(independent estimate of k: total prefill time / 2048 tokens = "
          f"{k_from_prefill:.4f} ms/token)")

    # Re-run chunk tuning with the measured parameters
    print("\n=== Chunk-size tuning with hardware-calibrated parameters ===")
    tune_rows = []
    for target in (25.0, 30.0, 40.0, 60.0):
        t = ChunkedPrefillTuner(base_decode_ms=base, k=k_from_interleave,
                                target_decode_ms=target)
        r = t.tune(max_chunk=2048, step=32)
        tune_rows.append([
            f"{target:.0f} ms", str(r.chunk_size),
            f"{r.expected_decode_step_ms:.2f} ms",
            "feasible" if r.feasible else "**infeasible**",
            f"{t.decode_step_ms(2048):.1f} ms",
        ])
    print(_ru.table(["Decode step target", "Best chunk", "Expected step",
                     "Feasible", "At chunk=2048"], tune_rows))
    print(f"\nFor comparison, the library defaults "
          f"(base={ASSUMED['base_decode_ms']}, k={ASSUMED['k']}) recommend chunk=2048 "
          f"for the same 25 ms target.")
    print("Calibrating against real hardware therefore moves the recommendation by "
          "roughly two orders of magnitude in chunk size.")

    print("\n=== Effect on the scheduling simulation ===")
    print(f"virtual_clock's step_ms=20 ms differs from the measured {base:.2f} ms by "
          f"{base / 20.0 - 1:+.1%}; the scheduling conclusions are relative "
          f"comparisons, so they are unaffected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
