"""
tests/test_engine_benchmark.py — 真引擎对比脚本里纯逻辑部分的回归测试。

不依赖任何引擎：只验证工作负载构造、优先级映射与百分位口径，
这样改名/调参时脚本本身不会被悄悄改坏。
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

bench = importlib.import_module("loi.scheduler.benchmarks.compare_engine_scheduling")
sim = importlib.import_module("loi.scheduler.simulator")


def test_workload_shape_matches_simulator():
    """真引擎脚本的负载形状必须与模拟器一致，否则两边没法对比。"""
    wl = bench.build_workload(n_long=4, n_short=32, long_out=8192)
    assert len(wl) == 36
    kinds = [k for _, k, _ in wl]
    assert kinds[:4] == ["long"] * 4, "长请求必须排在前面（先到达）"
    assert kinds[4:] == ["short"] * 32
    assert all(mt == 8192 for _, k, mt in wl if k == "long")
    assert all(mt in bench.SHORT_OUTPUT_CHOICES for _, k, mt in wl if k == "short")
    # 同一个种子必须给同样的短请求长度
    assert wl == bench.build_workload(n_long=4, n_short=32, long_out=8192)
    print("[PASS] test_workload_shape_matches_simulator")


def test_priority_mapping_puts_shorts_first():
    """
    vLLM: **lower priority value = earlier handling**。所以短请求必须拿到更小的值，
    长请求拿到更大的值。这里把方向钉死：写反了，整个对比就变成"长请求优先"，
    实验结论会反过来（我们真的踩过这个坑）。
    """
    long_p = bench.priority_for("long", "by-length", 8192)
    short_p = bench.priority_for("short", "by-length", 256)
    assert long_p == 8192 and short_p == 256
    assert short_p < long_p, "短请求必须拿到更小的优先级数值（vLLM: 越小越先处理）"
    assert bench.priority_for("long", "none", 8192) is None
    print("[PASS] test_priority_mapping_puts_shorts_first")


def test_percentile_matches_simulator_convention():
    vals = list(range(1, 101))
    assert bench.pct(vals, 50) == sim.percentile(vals, 50)
    assert bench.pct(vals, 99) == sim.percentile(vals, 99)
    assert bench.pct([], 99) == 0.0
    print("[PASS] test_percentile_matches_simulator_convention")


def test_prompts_are_distinct():
    """
    每个请求的 prompt 必须互不相同，且不共享长前缀。

    否则引擎的前缀缓存会把除第一个之外的每次 prefill 变成近乎免费的命中——实测命中率
    达到 94.5%——于是这个基准想压的"prefill 与 decode 争抢"根本不会发生，测出来的
    只有排队。这个坑真的踩过，所以用测试钉住。
    """
    wl = bench.build_workload(n_long=4, n_short=32, long_out=8192)
    prompts = [bench.make_prompt(rid, kind, mt) for rid, kind, mt in wl]
    assert len(set(prompts)) == len(prompts), "prompt 必须两两不同"

    def lcp(a: str, b: str) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    longs = [p for p, (_, k, _) in zip(prompts, wl) if k == "long"]
    worst = max(lcp(a, b) for i, a in enumerate(longs) for j, b in enumerate(longs) if i != j)
    assert worst <= 20, f"长请求之间公共前缀过长: {worst} chars"
    # 同一请求重复调用必须稳定（种子确定）
    assert bench.make_prompt("long-00", "long", 8192) == prompts[0]
    print("[PASS] test_prompts_are_distinct", f"最长公共前缀 {worst} chars")


if __name__ == "__main__":
    test_workload_shape_matches_simulator()
    test_priority_mapping_puts_shorts_first()
    test_percentile_matches_simulator_convention()
    test_prompts_are_distinct()
