"""
experiments/tune_chunk_size.py — 扫描不同 chunk size 下的 decode 单步延迟，选最优。

用法（Windows / Linux 一致）：
    python -m loi.prefill_decode.experiments.tune_chunk_size
    python loi/prefill_decode/experiments/tune_chunk_size.py
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_tuner_mod = importlib.import_module(
    "loi.prefill_decode.chunked_prefill_tuner")
_ru = importlib.import_module("loi.reporting")
ChunkedPrefillTuner = _tuner_mod.ChunkedPrefillTuner

BASE_DECODE_MS = 12.0
K = 0.004
TARGET_DECODE_MS = 25.0
CANDIDATES = [32, 64, 128, 256, 512, 1024, 2048]


def collect(verbose: bool = True, calibrated: bool = False) -> dict:
    """
    :param calibrated: True 时改用 docs/results/gpu_profile.json 里的**实测**参数。
        默认 False 保持示例参数，以便 CI 的结果漂移校验稳定。
    """
    if calibrated:
        tuner = ChunkedPrefillTuner.from_gpu_profile(
            target_decode_ms=TARGET_DECODE_MS)
        calib = getattr(tuner, "calibration", {})
        base_decode = tuner.base_decode
        k = tuner.k
    else:
        tuner = ChunkedPrefillTuner(base_decode_ms=BASE_DECODE_MS, k=K,
                                    target_decode_ms=TARGET_DECODE_MS)
        calib, base_decode, k = None, BASE_DECODE_MS, K

    rows = []
    for c in CANDIDATES:
        d = tuner.decode_step_ms(c)
        rows.append([str(c), f"{d:.2f}", f"{tuner.prefill_overhead(c):.3f}",
                     f"{tuner.prefill_total_ms(c):.1f}",
                     "YES" if d <= tuner.target else "NO"])
    res = tuner.tune()

    if verbose:
        tag = "measured calibration" if calibrated else "example parameters"
        print(f"[{tag}] decode_step_ms(chunk) = {base_decode:.2f} + {k:.5f} * chunk, "
              f"target ≤ {tuner.target}ms")
        if calib:
            print(f"  parameter source: {calib['source']} ({calib['gpu']})")
            print(f"  measured: base={calib['measured_base_decode_ms']}ms, "
                  f"k={calib['measured_k_ms_per_token']}ms/token, "
                  f"interleaved/pure-decode={calib['interleave_ratio']}×")
        print(_ru.table(["chunk", "decode_step_ms", "prefill_overhead",
                         "prefill_total_ms", "Meets target"], rows))
        print(f"\n[Best] chunk_size={res.chunk_size}, "
              f"expected decode_step={res.expected_decode_step_ms}ms, "
              f"prefill overhead ×{res.prefill_overhead_ratio}, feasible={res.feasible}")

    return {
        "experiment": "chunk_size_tuning",
        "calibrated": calibrated,
        "calibration": calib,
        "params": {"base_decode_ms": base_decode, "k": k,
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
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", action="store_true",
                    help="use measured parameters from docs/results/gpu_profile.json")
    a = ap.parse_args()
    collect(verbose=True, calibrated=a.calibrated)
