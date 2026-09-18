"""
experiments/tune_chunk_size.py — 扫描不同 chunk size 下的 decode 单步延迟，选最优。

用法（Windows / Linux 一致）：
    python -m 02_prefill_decode_cpu_gpu.experiments.tune_chunk_size
    python 02_prefill_decode_cpu_gpu/experiments/tune_chunk_size.py
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_tuner_mod = importlib.import_module(
    "02_prefill_decode_cpu_gpu.chunked_prefill_tuner")
_ru = importlib.import_module("report_utils")
ChunkedPrefillTuner = _tuner_mod.ChunkedPrefillTuner

BASE_DECODE_MS = 12.0
K = 0.004
TARGET_DECODE_MS = 25.0
CANDIDATES = [32, 64, 128, 256, 512, 1024, 2048]


def collect(verbose: bool = True) -> dict:
    tuner = ChunkedPrefillTuner(base_decode_ms=BASE_DECODE_MS, k=K,
                                target_decode_ms=TARGET_DECODE_MS)
    rows = []
    for c in CANDIDATES:
        d = tuner.decode_step_ms(c)
        rows.append([str(c), f"{d:.2f}", f"{tuner.prefill_overhead(c):.3f}",
                     f"{tuner.prefill_total_ms(c):.1f}",
                     "YES" if d <= tuner.target else "NO"])
    res = tuner.tune()

    if verbose:
        print(f"模型 decode_step_ms(chunk) = {BASE_DECODE_MS} + {K} * chunk，"
              f"目标 ≤ {TARGET_DECODE_MS}ms")
        print(_ru.table(["chunk", "decode_step_ms", "prefill_overhead",
                         "prefill_total_ms", "满足目标"], rows))
        print(f"\n[最优] chunk_size={res.chunk_size}, "
              f"预期 decode_step={res.expected_decode_step_ms}ms, "
              f"prefill 开销 ×{res.prefill_overhead_ratio}, feasible={res.feasible}")

    return {
        "experiment": "chunk_size_tuning",
        "params": {"base_decode_ms": BASE_DECODE_MS, "k": K,
                   "target_decode_ms": TARGET_DECODE_MS},
        # 注意：这里必须对每个 chunk 重新求值。若写成复用外层循环变量 d，
        # 所有行都会拿到最后一次迭代的值（每行都显示同一个 20.19）——
        # 这类作用域陷阱会直接把错误数字写进文档。
        "scan": [{"chunk": c, "decode_step_ms": round(tuner.decode_step_ms(c), 2),
                  "prefill_overhead": round(tuner.prefill_overhead(c), 3),
                  "prefill_total_ms": round(tuner.prefill_total_ms(c), 1),
                  "meets_target": tuner.decode_step_ms(c) <= tuner.target}
                 for c in CANDIDATES],
        "best": {"chunk_size": res.chunk_size,
                 "expected_decode_step_ms": res.expected_decode_step_ms,
                 "prefill_overhead_ratio": res.prefill_overhead_ratio,
                 "feasible": res.feasible},
    }


def main(verbose: bool = True) -> dict:
    return collect(verbose=verbose)


if __name__ == "__main__":
    main()
