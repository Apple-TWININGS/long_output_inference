"""
experiments/kernel_degradation_scan.py — 长上下文 kernel 选择与退化检测的量化表。

输出两张表，供文档直接引用：
  A. 各序列长度下推荐的 attention kernel（inspector 与 selector 必须一致）
  B. 退化检测：假设退回 naive 路径后 attention 耗时会涨到基线的 NAIVE_FACTOR 倍，
     给出 FallbackDetector 在什么序列长度/实测耗时上会报警。

用法：
    python -m 03_kernel_degradation.experiments.kernel_degradation_scan
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

ki_mod = importlib.import_module("03_kernel_degradation.kernel_inspector")
fd_mod = importlib.import_module("03_kernel_degradation.fallback_detector")
sel_mod = importlib.import_module(
    "03_kernel_degradation.fixes.long_context_attention_selector")
_ru = importlib.import_module("report_utils")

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
        assert rec == choice.name, f"seq={seq} 两个组件推荐不一致"
        rows_a.append([str(seq), rec, f"{choice.supports_varlen}",
                       "超过 varlen 阈值" if seq > VARLEN_THRESHOLD else "标准 flash"])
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
                       "检出" if checks["×1.5"] else "漏报",
                       "临界" if checks["×2.0"] else "漏报",
                       "检出" if checks["×4.0"] else "漏报"])
        out_b.append({"seq_len": seq, "baseline_ms": round(baseline, 2),
                      "alert_threshold_ms": round(threshold, 2),
                      "detected": {k: v for k, v in checks.items()}})

    if verbose:
        print("=== A. 长上下文 kernel 选择（varlen 阈值 %d）===" % VARLEN_THRESHOLD)
        print(_ru.table(["seq_len", "推荐 kernel", "支持 varlen", "依据"], rows_a))
        print(f"\n=== B. 退化检测灵敏度（基线 {BASELINE_MS_AT_4K}ms@4K，"
              f"报警倍率 ×{fd.ratio:.0f}）===")
        print(_ru.table(
            ["seq_len", "基线ms", "报警阈值ms", "退化×1.5", "退化×2.0", "退化×4.0"],
            rows_b))
        print(f"\n结论：检测窗口是 ({fd.ratio:.0f}× 基线, ∞)。"
              f"退化 {fd.ratio:.0f} 倍以内一律漏报 —— 想更灵敏就得下调 ratio_threshold，"
              f"代价是正常抖动也会报警。")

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
