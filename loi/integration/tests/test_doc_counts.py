"""
tests/test_doc_counts.py — 文档里的"X 个测试"必须等于代码里真实的测试数。

为什么需要这个：论文 §4 曾写 "45 regression tests"，而 §8 写 "60 passed" —— 这类
不一致正是 drift guard 应该抓却抓不到的类型（那个 guard 只比对模拟结果的数值，不管
文本里的计数）。现在改成主动校验：数一遍 AST 里的 `def test_*`，与文档里的数字比对，
不一致就让 CI 红。

用 AST 而不是调用 pytest 收集：后者要起子进程、可能递归，而且慢；`def test_*` 的
静态计数与 pytest 的收集数在本仓库是相等的（由本测试自身保证一致性）。
"""

from __future__ import annotations

import ast
import glob
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def count_test_functions() -> int:
    """静态统计 loi/*/tests/test_*.py 里的 `def test_*` 数量。"""
    total = 0
    for path in sorted(glob.glob(os.path.join(_ROOT, "loi", "*", "tests",
                                              "test_*.py"))):
        tree = ast.parse(open(path, encoding="utf-8").read())
        total += sum(1 for n in tree.body
                     if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
    return total


def documented_counts() -> dict:
    """从 README 与 PAPER 里抽出所有 "N regression tests" / "N passed" 形式的数字。"""
    found = {}
    for rel in ("README.md", os.path.join("docs", "PAPER.md")):
        path = os.path.join(_ROOT, rel)
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8").read()
        for m in re.finditer(r"\*\*(\d+) regression tests\*\*", text):
            found.setdefault(rel, set()).add(int(m.group(1)))
        for m in re.finditer(r"\*\*(\d+) passed\*\*", text):
            found.setdefault(rel, set()).add(int(m.group(1)))
    return found


def test_documented_test_count_is_current():
    """
    文档里声明的测试数必须唯一、且等于真实数量。

    这条会同时抓两类问题：文档写错数字，以及两份文档互相不一致。
    """
    real = count_test_functions()
    found = documented_counts()

    assert found, "在 README / PAPER 里没找到任何测试数声明（文档格式变了？）"
    all_declared = set()
    for rel, nums in found.items():
        assert len(nums) == 1, f"{rel} 里出现了多个不同的测试数: {sorted(nums)}"
        all_declared |= nums
    assert len(all_declared) == 1, (
        f"README 与 PAPER 声明的测试数不一致: {found}")
    declared = all_declared.pop()
    assert declared == real, (
        f"文档声明 {declared} 个测试，实际有 {real} 个 —— 请更新文档里的数字")
    print(f"[PASS] test_documented_test_count_is_current ({real} tests)")


def test_paper_and_readme_agree_on_test_count():
    """单独再钉一次跨文档一致性，便于失败时快速定位是哪一类问题。"""
    found = documented_counts()
    vals = {rel: sorted(nums) for rel, nums in found.items()}
    distinct = {v[0] for v in vals.values() if v}
    assert len(distinct) <= 1, f"跨文档不一致: {vals}"
    print("[PASS] test_paper_and_readme_agree_on_test_count", vals)


if __name__ == "__main__":
    test_documented_test_count_is_current()
    test_paper_and_readme_agree_on_test_count()
