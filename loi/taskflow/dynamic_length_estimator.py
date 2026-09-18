"""
dynamic_length_estimator.py — 实时预测剩余生成长度，辅助调度决策。

为调度器（01 层）提供"该请求大概还要生成多少 token"的信号。
朴素实现：基于已生成 token 数与目标 max_tokens 的线性剩余估计；
可扩展为基于已生成文本的信号（如是否出现收尾句）做早期停止建议。
"""

from dataclasses import dataclass


@dataclass
class LengthEstimate:
    generated: int
    target: int
    remaining: int
    progress: float            # 0~1
    suggest_stop: bool = False # 是否建议提前停止（质量/跑偏，由 quality_monitor 触发）


class DynamicLengthEstimator:
    def __init__(self, early_stop_progress: float = 0.95):
        self.early_stop = early_stop_progress

    def estimate(self, generated: int, target: int) -> LengthEstimate:
        remaining = max(0, target - generated)
        progress = min(1.0, generated / target) if target > 0 else 0.0
        return LengthEstimate(generated=generated, target=target,
                             remaining=remaining, progress=progress)

    def maybe_suggest_stop(self, est: LengthEstimate, quality_bad: bool = False) -> LengthEstimate:
        """若质量恶化或已接近目标，建议停止，供调度器提前释放资源。"""
        est.suggest_stop = quality_bad or est.progress >= self.early_stop
        return est
