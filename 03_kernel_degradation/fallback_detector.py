"""
fallback_detector.py — 检测是否发生了 kernel 退化（fallback 到慢路径）。

触发信号（简化模型）：
  - attention 单步耗时异常高于基线（>2 倍）
  - 序列长度增长但吞吐未按预期扩展（可能退回 naive）
本模块提供 FallbackDetector，供 profiler 在长输出过程中实时报警。
"""

from dataclasses import dataclass


@dataclass
class FallbackAlert:
    seq_len: int
    observed_ms: float
    baseline_ms: float
    reason: str


class FallbackDetector:
    """
    实测校正（A800 80GB + Llama-3-8B 形状，batch=8/ctx=4096，见 docs/gpu_calibration.md）：
    退回 eager 实现后 decode 单步涨到 **3.09×**（原先按 4× 假设）。
    判据 `observed > baseline * ratio`（ratio 默认 2.0）能稳稳检出 3.09×，
    说明这个阈值是合理的；它的已知盲区是 2× 以内的退化一律漏报。
    """

    def __init__(self, baseline_ms_at_4k: float = 8.0, ratio_threshold: float = 2.0):
        self.baseline = baseline_ms_at_4k
        self.ratio = ratio_threshold

    def check(self, seq_len: int, observed_ms: float) -> FallbackAlert | None:
        # 基线随 seq_len 近似线性增长；若实测远超基线则报警
        expected = self.baseline * (seq_len / 4096.0)
        if observed_ms > expected * self.ratio:
            return FallbackAlert(seq_len, observed_ms, expected,
                                 reason="attention 耗时异常偏高，疑似退回慢 kernel")
        return None
