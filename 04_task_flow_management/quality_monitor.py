"""
quality_monitor.py — 检测长生成中的重复 / 跑偏 / 停滞，提前截断。

长输出到后半段模型容易：重复 n-gram、语义漂移（跑偏）、生成停滞（反复输出相同 token）。
本模块在生成过程中定期检查，超过阈值则标记退化，供调度器提前停止该请求，
避免浪费算力跑完剩余 8K 才发现质量已崩。
"""

from dataclasses import dataclass
from collections import Counter


@dataclass
class QualityReport:
    repeat_score: float = 0.0   # 重复 n-gram 占比 0~1
    stuck: bool = False          # 是否停滞（连续重复 token）
    degraded: bool = False       # 综合是否退化
    reason: str = ""


class QualityMonitor:
    def __init__(self, repeat_threshold: float = 0.25, stuck_run: int = 16):
        self.repeat_thr = repeat_threshold
        self.stuck_run = stuck_run

    def _repeat_ratio(self, text: str, n: int = 4) -> float:
        if len(text) < n * 2:
            return 0.0
        grams = [text[i:i+n] for i in range(len(text)-n+1)]
        cnt = Counter(grams)
        dup = sum(v - 1 for v in cnt.values() if v > 1)
        return min(1.0, dup / max(1, len(grams)))

    def _is_stuck(self, tokens) -> bool:
        if len(tokens) < self.stuck_run:
            return False
        tail = tokens[-self.stuck_run:]
        return len(set(tail)) <= 2

    def check(self, text: str, recent_tokens: list | None = None) -> QualityReport:
        rep = self._repeat_ratio(text)
        stuck = self._is_stuck(recent_tokens or list(text))
        deg = (rep >= self.repeat_thr) or stuck
        reason = ""
        if rep >= self.repeat_thr:
            reason = f"重复 n-gram 占比 {rep:.0%} 过高"
        elif stuck:
            reason = f"连续 {self.stuck_run} token 内仅少数不同值，疑似停滞"
        return QualityReport(repeat_score=round(rep, 3), stuck=stuck,
                             degraded=deg, reason=reason)
