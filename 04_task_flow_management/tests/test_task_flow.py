"""
tests/test_task_flow.py — 大纲 / 断点续写 / 长度预测 / 质量监控的回归测试。
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

og = importlib.import_module("04_task_flow_management.outline_generator")
ck = importlib.import_module("04_task_flow_management.checkpointable_generation")
dl = importlib.import_module("04_task_flow_management.dynamic_length_estimator")
qm = importlib.import_module("04_task_flow_management.quality_monitor")

OutlineGenerator = og.OutlineGenerator
CheckpointableGenerator = ck.CheckpointableGenerator
DynamicLengthEstimator = dl.DynamicLengthEstimator
QualityMonitor = qm.QualityMonitor


def test_outline_structure():
    gen = OutlineGenerator()
    outline = gen.generate_outline("写一篇关于深海探索的科幻短篇小说", n_chapters=5)
    assert len(outline.chapters) == 5
    assert outline.title == "写一篇关于深海探索的科幻短篇小说"
    plan = outline.to_plan()
    assert plan.startswith("[") and "第1章" in plan
    assert len(gen.plan_chapters(outline)) == 5
    print("[PASS] test_outline_structure")


def test_checkpoint_crosses_interval_boundary():
    """
    修复验证：原实现要求 generated_tokens 恰好整除 interval，
    真实累加（如 1505、3017）永远打不上 checkpoint。
    """
    g = CheckpointableGenerator(checkpoint_interval=1024)
    assert g.should_checkpoint(0) is False
    assert g.should_checkpoint(500) is False
    assert g.should_checkpoint(1024) is True
    g.save(1024, "x" * 2048)
    assert g.should_checkpoint(1505) is False        # 同一区间内不重复打点
    assert g.should_checkpoint(2048) is True
    g.save(2048, "x" * 4096)
    assert g.should_checkpoint(3017) is False        # 仍在 [2048, 3072) 区间
    assert g.should_checkpoint(3100) is True, "跨过 3072 边界应打点"
    assert g.latest().step == 2048
    print("[PASS] test_checkpoint_crosses_interval_boundary")


def test_checkpoint_serialization_is_stable():
    g = CheckpointableGenerator(checkpoint_interval=1024)
    g.save(1024, "abc", kv_ref="kv:deadbeef")
    js = g.to_json()
    assert "deadbeef" in js
    assert g.resume_from(g.latest()) == "abc"
    print("[PASS] test_checkpoint_serialization_is_stable")


def test_length_estimator():
    est = DynamicLengthEstimator(early_stop_progress=0.95)
    e = est.estimate(4096, 8192)
    assert (e.remaining, e.progress) == (4096, 0.5)
    est.maybe_suggest_stop(e)
    assert e.suggest_stop is False
    e2 = est.estimate(7900, 8192)
    est.maybe_suggest_stop(e2)
    assert e2.suggest_stop is True
    e3 = est.estimate(100, 8192)
    est.maybe_suggest_stop(e3, quality_bad=True)
    assert e3.suggest_stop is True, "质量退化时应建议提前停止"
    assert est.estimate(0, 0).progress == 0.0
    print("[PASS] test_length_estimator")


def test_quality_monitor_flags_degeneration():
    mon = QualityMonitor(repeat_threshold=0.25, stuck_run=16)
    # 真实度较高的文本：不应误报
    good = "深海潜艇缓缓下沉，声呐在冰层下回荡。洋流带着盐雾掠过舱门，坐标逐渐清晰。"
    assert mon.check(good).degraded is False, "正常文本被误判为退化"
    # 严重重复：应报退化
    bad = "深海的回声" * 200
    rep = mon.check(bad)
    assert rep.degraded and "重复" in rep.reason
    # 停滞：连续相同 token
    stuck = mon.check("正常开头" + "啊" * 64, recent_tokens=["啊"] * 32)
    assert stuck.degraded and (stuck.stuck or stuck.repeat_score > 0.25)
    print("[PASS] test_quality_monitor_flags_degeneration", rep.repeat_score)


if __name__ == "__main__":
    test_outline_structure()
    test_checkpoint_crosses_interval_boundary()
    test_checkpoint_serialization_is_stable()
    test_length_estimator()
    test_quality_monitor_flags_degeneration()
