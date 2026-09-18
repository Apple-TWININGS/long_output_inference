"""
swap_policy.py — 决定何时 offload KV 到 CPU/磁盘，何时重计算。

策略信号：
  - GPU 显存压力（used_ratio）高 → 优先 swap 最久未访问的块
  - 若被 swap 的块预期很快再用 → 重计算比 swap-in 更划算（短前缀时）
本模块给出 SwapPolicy，供调度器在内存紧张时调用。
"""

from dataclasses import dataclass
from enum import Enum


class SwapDecision(Enum):
    KEEP = "keep"          # 留在 GPU
    OFFLOAD = "offload"    # swap out 到 CPU/磁盘
    RECOMPUTE = "recompute"  # 丢弃，需要时重算


@dataclass
class BlockMeta:
    key: str
    last_accessed_step: int
    size_mb: float = 16.0


class SwapPolicy:
    def __init__(self, gpu_pressure_threshold: float = 0.85,
                 recompute_if_size_below_mb: float = 8.0):
        self.pressure_thr = gpu_pressure_threshold
        self.recomp_thr = recompute_if_size_below_mb

    def under_pressure(self, gpu_used_ratio: float) -> bool:
        """显存压力是否超过阈值（所有驱逐决策共用同一判据）。"""
        return gpu_used_ratio >= self.pressure_thr

    def decide(self, block: BlockMeta, gpu_used_ratio: float, current_step: int) -> SwapDecision:
        if not self.under_pressure(gpu_used_ratio):
            return SwapDecision.KEEP
        # 压力大：优先 offload 最久未访问的块
        idle_steps = current_step - block.last_accessed_step
        if block.size_mb <= self.recomp_thr and idle_steps > 200:
            # 小块且久未用：重计算比 swap-in 更划算
            return SwapDecision.RECOMPUTE
        return SwapDecision.OFFLOAD

    def select_victims(self, blocks: list[BlockMeta], gpu_used_ratio: float,
                       current_step: int, n: int = 4) -> list[BlockMeta]:
        """
        选出 n 个最适合 swap-out 的块（最久未访问优先）。

        修复：原实现**完全忽略** `gpu_used_ratio`，无论显存多宽松都会挑出
        一批"受害者"，与 `decide()`（压力不足时返回 KEEP）自相矛盾。
        现在统一用 `under_pressure()` 判定：压力不足就不驱逐。
        """
        if not self.under_pressure(gpu_used_ratio):
            return []
        scored = [(b, current_step - b.last_accessed_step) for b in blocks]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [b for b, _ in scored[:n]]
