"""
quality_monitor.py — 检测长生成中的重复 / 跑偏 / 停滞，提前截断。

长输出到后半段模型容易：重复 n-gram、语义漂移（跑偏）、生成停滞（反复输出相同 token）。
本模块在生成过程中定期检查，超过阈值则标记退化，供调度器提前停止该请求，
避免浪费算力跑完剩余 8K 才发现质量已崩。

**真实标定结果（务必先读，见 docs/gpu_calibration.md 第二部分）**

用 Qwen2.5-1.5B-Instruct 生成 1200-token 段实测（`docs/results/quality_threshold.json`）：

    healthy_temp0.9      repeat_score 0.006 ~ 0.016        <- 真实正常输出的量纲
    low_entropy_temp0.2  0.012 ~ 0.059
    greedy               0.022 ~ 0.167
    loop_bait(诱发的重复循环) 0.600 ~ 0.947
    合成重复文本           0.989

结论：
  1. 默认阈值 0.25 是个**高精度、低召回**的阈值：能 100% 抓住真循环（≥0.6），
     但对"温和退化"（greedy 那档，≤0.167）完全盲。
  2. 真实正常输出只有 ~0.01，比本模块早期依据的伪文本参考值（0.212）低 10~40 倍。
     想抓温和退化，本数据支持 0.05~0.10；但样本量很小，
     **上线前务必用你自己的业务文本重跑 `experiments/calibrate_quality_threshold.py`**。
  3. `stuck` 规则（最近 16 个 token 内不同值 ≤2）实测连诱发的重复循环都没触发过：
     真实重复是**词组级**的，不是单字符级的。它在实践中接近死代码，
     真正起作用的判据是 n-gram 重复率。
  4. 该指标统计的是**字符** 4-gram，语言相关：英文的 4 字符片段重复率天然高于中文，
     换语言必须重新标定。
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
