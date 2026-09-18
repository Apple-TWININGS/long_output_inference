"""
budget_enforcer.py — 按请求设置 KV 预算水位线。

为防单个长请求无限扩张 KV 挤掉其他请求，本模块为每个请求分配 KV 预算上限
（如 max 4096 tokens 的 KV），接近水位线时触发策略：swap（offload）或 recompute。
"""

from dataclasses import dataclass
from enum import Enum


class BudgetAction(Enum):
    ALLOW = "allow"
    SWAP = "swap"        # offload 到 CPU/磁盘
    RECOMPUTE = "recompute"  # 释放并标记需重算
    ABORT = "abort"      # 极端：截断生成


@dataclass
class Budget:
    max_tokens: int = 4096
    swap_threshold: float = 0.85   # 达 85% 触发 swap
    abort_threshold: float = 1.0


class BudgetEnforcer:
    def __init__(self, budget: Budget | None = None):
        self.budget = budget or Budget()

    # 便捷属性：直接读写内层 Budget 的字段。
    # 没有这些 property 时，`enforcer.max_tokens = 2000` 会在 enforcer 上
    # 静默创建一个**遮蔽属性**，而 evaluate() 读的仍是内层 Budget 的旧值
    # —— 调用方以为改了预算，实际上什么都没发生。
    @property
    def max_tokens(self) -> int:
        return self.budget.max_tokens

    @max_tokens.setter
    def max_tokens(self, value: int) -> None:
        self.budget.max_tokens = value

    @property
    def swap_threshold(self) -> float:
        return self.budget.swap_threshold

    @swap_threshold.setter
    def swap_threshold(self, value: float) -> None:
        self.budget.swap_threshold = value

    @property
    def abort_threshold(self) -> float:
        return self.budget.abort_threshold

    @abort_threshold.setter
    def abort_threshold(self, value: float) -> None:
        self.budget.abort_threshold = value

    def evaluate(self, used_tokens: int) -> BudgetAction:
        if self.budget.max_tokens <= 0:
            raise ValueError("max_tokens 必须为正数")
        ratio = used_tokens / self.budget.max_tokens
        if ratio >= self.budget.abort_threshold:
            return BudgetAction.ABORT
        if ratio >= self.budget.swap_threshold:
            return BudgetAction.SWAP
        return BudgetAction.ALLOW

    def remaining(self, used_tokens: int) -> int:
        return max(0, self.budget.max_tokens - used_tokens)

    def ratio(self, used_tokens: int) -> float:
        """当前水位（0~1+），便于监控面板直接打点。"""
        if self.budget.max_tokens <= 0:
            raise ValueError("max_tokens 必须为正数")
        return round(used_tokens / self.budget.max_tokens, 4)
