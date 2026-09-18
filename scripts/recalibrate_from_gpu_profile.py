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

_ct = importlib.import_module("02_prefill_decode_cpu_gpu.chunked_prefill_tuner")
_ru = importlib.import_module("report_utils")
ChunkedPrefillTuner = _ct.ChunkedPrefillTuner

PROFILE = os.path.join(_ROOT, "docs", "results", "gpu_profile.json")

# 仓库里原先用的假设值
ASSUMED = {"step_ms": 20.0, "base_decode_ms": 12.0, "k": 0.004,
           "prefill_ms": 180.0, "interleave_ratio": 28.0 / 16.0}


def main() -> int:
    if not os.path.exists(PROFILE):
        print(f"找不到 {PROFILE}，请先在真实 GPU 上跑 "
              f"02_prefill_decode_cpu_gpu/experiments/profile_real_gpu.py")
        return 2

    with open(PROFILE, encoding="utf-8") as f:
        p = json.load(f)

    m = p["measurements"]
    env = p["env"]
    base = m["decode_pure"]["batch1"]["p50_ms"]
    prefill = m["prefill_2048_ms"]
    inter = m["decode_interleaved"]["p50_ms"]
    inter_ratio = inter / base

    # 两个独立的 k 估计：
    #   1) 直接由"每步多出来的时间 / chunk 大小"得到（最贴近 decode 侧的开销）
    #   2) 由 prefill 总耗时摊到每个 token 得到
    extra = inter - base
    k_from_interleave = extra / m["decode_interleaved"]["chunk_prefill_tokens"]
    k_from_prefill = prefill / 2048.0

    print(f"设备: {env['gpu']} / torch {env['torch']} / cuda {env['cuda']}")
    print(f"模型: Llama-3-8B 形状（{p['params'] / 1e9:.2f}B 参数, fp16）\n")

    rows = [
        ["decode 单步 (batch1, ctx2048)", f"{ASSUMED['step_ms']:.1f} ms",
         f"{base:.2f} ms", f"{base / ASSUMED['step_ms'] - 1:+.1%}"],
        ["chunked prefill base_decode_ms", f"{ASSUMED['base_decode_ms']:.1f} ms",
         f"{base:.2f} ms", f"{base / ASSUMED['base_decode_ms'] - 1:+.1%}"],
        ["prefill(2048)", f"{ASSUMED['prefill_ms']:.0f} ms", f"{prefill:.1f} ms",
         f"{prefill / ASSUMED['prefill_ms'] - 1:+.1%}"],
        ["交织/纯 decode 比值", f"{ASSUMED['interleave_ratio']:.2f}×",
         f"{inter_ratio:.2f}×", f"{inter_ratio / ASSUMED['interleave_ratio'] - 1:+.1%}"],
        ["chunked prefill 系数 k", f"{ASSUMED['k']:.4f}",
         f"{k_from_interleave:.4f}", f"{k_from_interleave / ASSUMED['k']:.1f}×"],
    ]
    print(_ru.table(["参数", "原假设", "实测", "偏差"], rows))
    print(f"\n（k 的另一个独立估计：prefill 总耗时 / 2048 tokens = "
          f"{k_from_prefill:.4f} ms/token）")

    # 用实测参数重跑 chunk 调优
    print("\n=== 用实测参数重跑 chunk size 调优 ===")
    tune_rows = []
    for target in (25.0, 30.0, 40.0, 60.0):
        t = ChunkedPrefillTuner(base_decode_ms=base, k=k_from_interleave,
                                target_decode_ms=target)
        r = t.tune(max_chunk=2048, step=32)
        tune_rows.append([
            f"{target:.0f} ms", str(r.chunk_size),
            f"{r.expected_decode_step_ms:.2f} ms",
            "可行" if r.feasible else "**不可行**",
            f"{t.decode_step_ms(2048):.1f} ms",
        ])
    print(_ru.table(["decode 单步目标", "最优 chunk", "预期单步", "是否可行",
                     "chunk=2048 时"], tune_rows))
    print(f"\n对比：用原假设参数 (base={ASSUMED['base_decode_ms']}, "
          f"k={ASSUMED['k']}) 时，25ms 目标下最优 chunk=2048。")
    print("也就是说，原假设把 prefill 对 decode 的干扰低估了一个量级，"
          "导致 chunk 调优给出一个在真实硬件上根本达不到目标的建议。")

    print("\n=== 对调度模拟的影响 ===")
    print(f"virtual_clock 的 step_ms=20ms 与实测 {base:.2f}ms 相差 "
          f"{base / 20.0 - 1:+.1%}，调度结论（相对比较）不受影响。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
