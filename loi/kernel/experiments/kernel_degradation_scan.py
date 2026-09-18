"""
experiments/kernel_degradation_scan.py — 长上下文 kernel 选择与退化检测的量化表。

输出两张表，供文档直接引用：
  A. 各序列长度下推荐的 attention kernel（inspector 与 selector 必须一致）
  B. 退化检测：假设退回 naive 路径后 attention 耗时会涨到基线的 NAIVE_FACTOR 倍，
     给出 FallbackDetector 在什么序列长度/实测耗时上会报警。

用法：
    python -m loi.kernel.experiments.kernel_degradation_scan
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ki_mod = importlib.import_module("loi.kernel.kernel_inspector")
fd_mod = importlib.import_module("loi.kernel.fallback_detector")
sel_mod = importlib.import_module(
    "loi.kernel.fixes.long_context_attention_selector")
_ru = importlib.import_module("loi.reporting")

KernelInspector = ki_mod.KernelInspector
FallbackDetector = fd_mod.FallbackDetector
LongContextAttentionSelector = sel_mod.LongContextAttentionSelector
VARLEN_THRESHOLD = sel_mod.VARLEN_THRESHOLD

SEQ_LENS = [512, 2048, 4096, 8192, 16384, 32768]
BASELINE_MS_AT_4K = 8.0
NAIVE_FACTOR = 4.0          # 假设：退回 naive attention 后耗时涨到 4 倍（可替换为实测）


def collect(verbose: bool = True) -> dict:
    ki = KernelInspector()
    sel = LongContextAttentionSelector()
    fd = FallbackDetector(baseline_ms_at_4k=BASELINE_MS_AT_4K, ratio_threshold=2.0)

    rows_a, out_a = [], []
    for seq in SEQ_LENS:
        rec, choice = ki.recommend(seq), sel.select(seq)
        assert rec == choice.name, f"seq={seq} the two components recommend differently"
        rows_a.append([str(seq), rec, f"{choice.supports_varlen}",
                       "above varlen threshold" if seq > VARLEN_THRESHOLD else "standard flash"])
        out_a.append({"seq_len": seq, "recommended": rec,
                      "supports_varlen": choice.supports_varlen})

    rows_b, out_b = [], []
    for seq in SEQ_LENS:
        baseline = fd.baseline * (seq / 4096.0)
        threshold = baseline * fd.ratio
        # 分别看不同退化倍数能否被检出（检出条件是 observed > baseline * ratio）
        checks = {f"×{f:.1f}": fd.check(seq, baseline * f) is not None
                  for f in (1.5, 2.0, 4.0)}
        rows_b.append([str(seq), f"{baseline:.1f}", f"{threshold:.1f}",
                       "detected" if checks["×1.5"] else "missed",
                       "at threshold" if checks["×2.0"] else "missed",
                       "detected" if checks["×4.0"] else "missed"])
        out_b.append({"seq_len": seq, "baseline_ms": round(baseline, 2),
                      "alert_threshold_ms": round(threshold, 2),
                      "detected": {k: v for k, v in checks.items()}})

    if verbose:
        print("=== A. Long-context kernel selection (varlen threshold %d) ===" % VARLEN_THRESHOLD)
        print(_ru.table(["seq_len", "recommended kernel", "supports varlen", "basis"], rows_a))
        print(f"\n=== B. Degradation detection sensitivity (baseline {BASELINE_MS_AT_4K}ms@4K, "
              f"alert ratio ×{fd.ratio:.0f}) ===")
        print(_ru.table(
            ["seq_len", "baseline ms", "alert threshold ms", "degrade×1.5", "degrade×2.0", "degrade×4.0"],
            rows_b))
        print(f"\nConclusion: the detection window is ({fd.ratio:.0f}× baseline, ∞). "
              f"Degradation within {fd.ratio:.0f}× is always missed — for more sensitivity, "
              f"lower ratio_threshold, at the cost of alerting on normal jitter.")

    return {
        "experiment": "kernel_degradation_scan",
        "params": {"varlen_threshold": VARLEN_THRESHOLD,
                   "baseline_ms_at_4k": BASELINE_MS_AT_4K,
                   "naive_factor": NAIVE_FACTOR, "alert_ratio": fd.ratio},
        "kernel_choices": out_a,
        "fallback_detection": out_b,
    }


def main(verbose: bool = True) -> dict:
    return collect(verbose=verbose)


if __name__ == "__main__":
    main()
