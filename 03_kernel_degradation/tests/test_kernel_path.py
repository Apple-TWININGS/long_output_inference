"""
tests/test_kernel_path.py — 验证长上下文下 kernel 选择与退化检测。

修复：原文件用 `sys.path.insert(0, 上级目录)` + `from ..kernel_inspector import`
的组合，直接 `python 03_kernel_degradation/tests/test_kernel_path.py` 会
ImportError（相对导入没有父包）。现在统一走 importlib + 仓库根路径。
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
pc_mod = importlib.import_module("03_kernel_degradation.perf_counters")
sel_mod = importlib.import_module(
    "03_kernel_degradation.fixes.long_context_attention_selector")
patch_mod = importlib.import_module(
    "03_kernel_degradation.fixes.force_flash_attn_patch")

KernelInspector = ki_mod.KernelInspector
FallbackDetector = fd_mod.FallbackDetector
PerfCounters = pc_mod.PerfCounters
LongContextAttentionSelector = sel_mod.LongContextAttentionSelector


def test_long_context_uses_varlen():
    ki = KernelInspector()
    assert ki.recommend(8192) == "flash_attn_varlen", "长序列应推荐 varlen"
    assert ki.recommend(4097) == "flash_attn_varlen", "4096 以上即 varlen"
    assert ki.recommend(2048) == "flash_attn"
    assert ki.recommend(512) == "flash_attn"
    print("[PASS] test_long_context_uses_varlen")


def test_selector_matches_inspector_boundary():
    """两个组件对"长上下文"的边界必须一致，否则运行时会来回切换 kernel。"""
    ki, sel = KernelInspector(), LongContextAttentionSelector(window_size=4096)
    for seq in (512, 4096, 8192, 16384):
        assert ki.recommend(seq) == sel.select(seq).name, f"seq={seq} 推荐不一致"
    assert sel.select(8192).supports_varlen is True
    assert sel.select(2048).supports_varlen is False
    print("[PASS] test_selector_matches_inspector_boundary")


def test_fallback_detector():
    d = FallbackDetector(baseline_ms_at_4k=8.0, ratio_threshold=2.0)
    # 4K 处基线 8ms，实测 9ms → 正常
    assert d.check(4096, 9.0) is None
    # 8K 处基线 16ms，实测 20ms → 正常
    assert d.check(8192, 20.0) is None
    # 8K 处实测 40ms > 16*2 → 报警
    alert = d.check(8192, 40.0)
    assert alert is not None and alert.reason
    assert alert.baseline_ms == 16.0
    # 长上下文回退的典型表现：seq 越大超得越狠
    assert d.check(16384, 40.0) is None, "16K 基线 32ms，40ms 未超 2 倍"
    assert d.check(16384, 70.0) is not None
    print("[PASS] test_fallback_detector")


def test_perf_counters_percentile():
    pc = PerfCounters(window=1000)
    for i in range(1, 101):          # 1..100
        pc.record_attn(float(i))
    pc.record_fallback()
    rep = pc.report()
    assert rep["samples"] == 100
    assert rep["attn_p50_ms"] == 50.0
    assert rep["attn_p99_ms"] == 99.0, "应取第 99 个而不是最大值 100"
    assert rep["attn_max_ms"] == 100.0
    assert rep["fallback_alerts"] == 1
    assert PerfCounters().report() == {"samples": 0}
    print("[PASS] test_perf_counters_percentile")


def test_force_flash_attn_patch_sets_env():
    env = patch_mod.apply(force_varlen=True)
    assert env["ATTN_BACKEND"] == "flash_attn_varlen"
    assert os.environ["USE_FLASH_ATTN"] == "1"
    env2 = patch_mod.apply(force_varlen=False)
    assert env2["ATTN_BACKEND"] == "flash_attn"
    print("[PASS] test_force_flash_attn_patch_sets_env")


if __name__ == "__main__":
    test_long_context_uses_varlen()
    test_selector_matches_inspector_boundary()
    test_fallback_detector()
    test_perf_counters_percentile()
    test_force_flash_attn_patch_sets_env()
