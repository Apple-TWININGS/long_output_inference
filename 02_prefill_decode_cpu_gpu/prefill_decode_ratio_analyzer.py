"""
prefill_decode_ratio_analyzer.py — 分析一次长输出请求中 prefill 与 decode 的时延占比。

2048 in / 8192 out 场景下，prefill 是一次大计算，decode 是 8192 次小计算。
本模块记录两者耗时，输出占比，帮助判断优化重心（长输出时 decode 必是大头）。
"""

import time
from dataclasses import dataclass, field


@dataclass
class PDStats:
    prefill_ms: float = 0.0
    decode_step_ms: list = field(default_factory=list)

    @property
    def total_decode_ms(self) -> float:
        return sum(self.decode_step_ms)

    @property
    def decode_steps(self) -> int:
        return len(self.decode_step_ms)

    def report(self) -> dict:
        tot = self.prefill_ms + self.total_decode_ms
        return {
            "prefill_ms": round(self.prefill_ms, 1),
            "decode_total_ms": round(self.total_decode_ms, 1),
            "decode_steps": self.decode_steps,
            "prefill_ratio": round(self.prefill_ms / tot, 3) if tot > 0 else 0,
            "decode_ratio": round(self.total_decode_ms / tot, 3) if tot > 0 else 0,
            "avg_decode_step_ms": round(self.total_decode_ms / max(1, self.decode_steps), 2),
        }


class PrefillDecodeRatioAnalyzer:
    def __init__(self):
        self.stats = PDStats()

    def record_prefill(self, ms: float):
        self.stats.prefill_ms += ms

    def record_decode_step(self, ms: float):
        self.stats.decode_step_ms.append(ms)

    def report(self) -> dict:
        return self.stats.report()
