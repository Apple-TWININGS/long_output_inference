"""
tests/test_relative_threshold.py — 钉住"相对阈值跨模型可移植、绝对阈值不行"这个结论。

背景：绝对 repeat_threshold 在 1.5B 上最优的 0.02 搬到 7B 上是 100% 误报（健康基线
本身差 4.5 倍）。改成相对阈值（score > k × 该模型健康 P50）后，两个模型可以在
同一个 k 上同时零误报。这些断言直接读已提交的标定 JSON，所以文档里的数字一变，
测试就会红。
"""

from __future__ import annotations

import importlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

rts = importlib.import_module("loi.taskflow.experiments.relative_threshold_scan")

Q15 = os.path.join(_ROOT, "docs", "results", "quality_threshold.json")
Q7B = os.path.join(_ROOT, "docs", "results", "quality_threshold_7b.json")


def test_baselines_differ_by_4_5x():
    """两个模型的健康基线差 4.5 倍 —— 这就是绝对阈值不可移植的根源。"""
    m15, m7 = rts.load_model(Q15), rts.load_model(Q7B)
    assert abs(m15["baseline_p50"] - 0.006) < 1e-9, m15["baseline_p50"]
    assert abs(m7["baseline_p50"] - 0.027) < 1e-9, m7["baseline_p50"]
    ratio = m7["baseline_p50"] / m15["baseline_p50"]
    assert abs(ratio - 4.5) < 1e-6, ratio
    print("[PASS] test_baselines_differ_by_4_5x", f"{ratio:.2f}x")


def test_absolute_threshold_does_not_transfer():
    """0.02 在 1.5B 上零误报，在 7B 上是 100% 误报。"""
    m15, m7 = rts.load_model(Q15), rts.load_model(Q7B)
    fp15 = sum(1 for s in m15["healthy"] if s > 0.02) / len(m15["healthy"])
    fp7 = sum(1 for s in m7["healthy"] if s > 0.02) / len(m7["healthy"])
    assert fp15 == 0.0, fp15
    assert fp7 == 1.0, fp7
    print("[PASS] test_absolute_threshold_does_not_transfer",
          f"FP 1.5B={fp15:.0%} 7B={fp7:.0%}")


def test_relative_threshold_transfers():
    """
    相对阈值在 3× 处对两个模型都零误报，且检出率不低于绝对阈值方案。

    这是对"4-gram 指标是死路"这一批评的部分回应：指标仍然不是语义的，但
    "必须为每个模型单独挑一个绝对数"这个缺陷可以靠归一化消掉。
    """
    m15, m7 = rts.load_model(Q15), rts.load_model(Q7B)
    s15 = {r["multiplier"]: r for r in rts.scan(m15, [3])}
    s7 = {r["multiplier"]: r for r in rts.scan(m7, [3])}
    assert s15[3]["fp_rate"] == 0.0, s15[3]
    assert s7[3]["fp_rate"] == 0.0, s7[3]
    # 检出率：1.5B 与绝对阈值 0.02 的最佳水平持平，7B 从"全误报"变成可用
    assert s15[3]["detection"] >= 0.5, s15[3]
    assert s7[3]["detection"] >= 0.4, s7[3]
    print("[PASS] test_relative_threshold_transfers",
          f"3x -> FP 0%/0%, det {s15[3]['detection']:.0%}/{s7[3]['detection']:.0%}")


def test_relative_scan_is_monotonic_in_multiplier():
    """乘数越大阈值越松：检出率单调不增，误报率单调不增。"""
    m15 = rts.load_model(Q15)
    rows = rts.scan(m15, [3, 5, 10, 20])
    dets = [r["detection"] for r in rows]
    fps = [r["fp_rate"] for r in rows]
    assert dets == sorted(dets, reverse=True), dets
    assert fps == sorted(fps, reverse=True), fps
    print("[PASS] test_relative_scan_is_monotonic_in_multiplier", dets)


if __name__ == "__main__":
    test_baselines_differ_by_4_5x()
    test_absolute_threshold_does_not_transfer()
    test_relative_threshold_transfers()
    test_relative_scan_is_monotonic_in_multiplier()
