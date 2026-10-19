"""
tests/test_semantic_entropy.py — 语义熵的纯逻辑测试（不加载任何模型）。

为什么要测这些：语义熵这套机制的唯一价值来自它的**等价判定 oracle**。一旦 oracle 在
目标文本上失效，熵就退化成"不同样本的个数"，恒等于 1.0，看起来有数其实没有信息。
本文件固定三件事：
  1. 单簇熵为 0；完全均匀分布的归一化熵为 1
  2. 用假 oracle 验证并查集聚类确实按等价关系分组
  3. **oracle 自检必须能否决一个不可靠的 oracle** —— 这是防止"用坏 oracle 出漂亮数字"
     的那道闸门
"""

from __future__ import annotations

import importlib
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

mse = importlib.import_module("loi.taskflow.experiments.measure_semantic_entropy")


class FakeEntailer:
    """按给定等价表判定的假 oracle，避免测试依赖 500MB 的 NLI 模型。"""

    def __init__(self, groups: list[list[int]], probs: dict | None = None):
        self.groups = groups
        self.probs = probs or {}

    def _same(self, i: int, j: int) -> bool:
        return any(i in g and j in g for g in self.groups)

    def same_meaning(self, a, b, thr):
        if a.strip() == b.strip():
            return True
        return self.probs.get((a, b), False)


def test_entropy_single_cluster_is_zero():
    H, Hn = mse.semantic_entropy([[0, 1, 2, 3]], 4)
    assert H == 0.0 and Hn == 0.0, (H, Hn)
    print("[PASS] test_entropy_single_cluster_is_zero")


def test_entropy_all_distinct_is_one():
    H, Hn = mse.semantic_entropy([[0], [1], [2], [3]], 4)
    assert abs(H - math.log(4)) < 1e-12
    assert abs(Hn - 1.0) < 1e-12
    print("[PASS] test_entropy_all_distinct_is_one", round(Hn, 3))


def test_entropy_is_normalized_over_pairs():
    """两簇各半 → H = log2，归一化后 = 0.5。"""
    H, Hn = mse.semantic_entropy([[0, 1], [2, 3]], 4)
    assert abs(Hn - 0.5) < 1e-12, Hn
    print("[PASS] test_entropy_is_normalized_over_pairs", round(Hn, 3))


def test_clustering_groups_equivalents():
    """
    用假 oracle 验证聚类：a~b 等价、c 独立，应得簇 {a,b} 与 {c}。
    注意等价关系未必传递，并查集给出的是稳定近似分组。
    """
    samples = ["aa", "bb", "cc"]
    fake = FakeEntailer([[0, 1]], probs={("aa", "bb"): True, ("bb", "aa"): True})
    clusters = mse.cluster(samples, fake, 0.5)
    sizes = sorted((len(c) for c in clusters), reverse=True)
    assert sizes == [2, 1], sizes
    print("[PASS] test_clustering_groups_equivalents", sizes)


def test_identical_texts_always_collapse():
    """完全相同的文本必须同簇——任何 oracle 都不该否认同一性。"""
    fake = FakeEntailer([])          # oracle 什么都不判等价
    clusters = mse.cluster(["同样的句子", "同样的句子"], fake, 0.5)
    assert len(clusters) == 1, clusters
    print("[PASS] test_identical_texts_always_collapse")


def test_oracle_selftest_rejects_unreliable_oracle():
    """
    自检必须否决"相同文本 entailment 很低"的 oracle。

    实测过：现成多语言 XNLI 模型在 200 token 中文文本上，相同文本 entailment 只有
    0.14，与无关文本 0.02 的差距不足以定阈值——此时熵会饱和成 1.0，失去区分力。
    自检的作用就是把这种 oracle 挡在论证之外。
    """

    class BadEntailer(mse.Entailer):
        def __init__(self):
            self.device = "cpu"          # 不加载模型

        def entail_prob(self, premise, hypothesis):
            return 0.15 if premise == hypothesis else 0.02

    out = BadEntailer().self_test()
    assert out["trustworthy"] is False, out
    assert out["gap_identical_vs_unrelated"] < 0.5, out
    print("[PASS] test_oracle_selftest_rejects_unreliable_oracle",
          f"identical={out['entailment_identical']}")

    class GoodEntailer(mse.Entailer):
        def __init__(self):
            self.device = "cpu"

        def entail_prob(self, premise, hypothesis):
            if premise == hypothesis:
                return 0.98
            return 0.02

    out2 = GoodEntailer().self_test()
    assert out2["trustworthy"] is True, out2
    print("[PASS] test_oracle_selftest_accepts_reliable_oracle", out2["trustworthy"])


if __name__ == "__main__":
    test_entropy_single_cluster_is_zero()
    test_entropy_all_distinct_is_one()
    test_entropy_is_normalized_over_pairs()
    test_clustering_groups_equivalents()
    test_identical_texts_always_collapse()
    test_oracle_selftest_rejects_unreliable_oracle()
