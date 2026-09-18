"""
dsa_eviction_policy.py — DSA 树距离 + 注意力浓度驱动的 KV 驱逐策略（强化 SwapPolicy）。

原 `SwapPolicy.select_victims` 用纯 LRU（最久未访）选驱逐对象；
本策略用 **DSA 先验**：离当前 query 树距离越远、注意力浓度越低的 key 越冗余，
优先驱逐 —— 对应长上下文里"砍掉冗余远场注意力"的物理先验。

兼容接口：与 SwapPolicy 同签名（select_victims），可直接替换/组合使用。
"""
from __future__ import annotations

try:
    from .swap_policy import BlockMeta, SwapPolicy
except ImportError:  # standalone / 无包上下文时
    from swap_policy import BlockMeta, SwapPolicy


class DSABlockMeta(BlockMeta):
    """带 DSA 打分字段的 KV 块元信息（distance / attention 由调用方按当前 query 填充）。"""

    def __init__(self, key: str, last_accessed_step: int, size_mb: float = 16.0,
                 distance: float = 0.0, attention: float = 0.0):
        super().__init__(key, last_accessed_step, size_mb)
        self.distance = distance      # 到当前 query 的树距离（越远越冗余）
        self.attention = attention    # 该 key 的注意力浓度（越低越冗余）


class DSAAttentionEvictionPolicy(SwapPolicy):
    """继承 SwapPolicy，但 select_victims 用 DSA 分数（树距离 + 注意力），而非纯 LRU。

    分数 = distance * dw  +  (1 - attention) * aw  (+ 极小 LRU 做平局)
    分数越高越该驱逐。
    """

    def __init__(self, gpu_pressure_threshold: float = 0.85,
                 recompute_if_size_below_mb: float = 8.0,
                 distance_weight: float = 1.0, attention_weight: float = 1.0):
        super().__init__(gpu_pressure_threshold, recompute_if_size_below_mb)
        self.dw = distance_weight
        self.aw = attention_weight

    def _score(self, block, current_step):
        d = getattr(block, "distance", 0.0)
        a = getattr(block, "attention", 1.0)
        return (d * self.dw) + ((1.0 - a) * self.aw) + (current_step - block.last_accessed_step) * 1e-4

    def select_victims(self, blocks, gpu_used_ratio, current_step, n=4):
        # 只有显存压力大时才做 DSA 驱逐；压力小时交给父类同一判据（返回空列表）
        if not self.under_pressure(gpu_used_ratio):
            return []
        scored = [(b, self._score(b, current_step)) for b in blocks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [b for b, _ in scored[:n]]


__all__ = ["DSABlockMeta", "DSAAttentionEvictionPolicy"]
