"""
perf_counters.py — 轻量性能计数器：累计/滑动窗口统计 kernel 耗时与退化次数。
"""

import math
import time
from collections import deque


def _percentile(values: list, q: float) -> float:
    """最近秩百分位（与 01 层 simulator.percentile 同一口径）。

    原实现 `sorted(s)[int(len(s) * 0.99)]`：样本量小时会系统性高估
    （n=100 时取到的是最大值而不是第 99 个），这里统一成最近秩。
    """
    if not values:
        return 0.0
    s = sorted(values)
    k = math.ceil(q / 100.0 * len(s)) - 1
    return s[max(0, min(len(s) - 1, k))]


class PerfCounters:
    def __init__(self, window: int = 200):
        self._attn = deque(maxlen=window)
        self._fallbacks = 0
        self._start = time.time()

    def record_attn(self, ms: float):
        self._attn.append(ms)

    def record_fallback(self):
        self._fallbacks += 1

    def report(self) -> dict:
        if not self._attn:
            return {"samples": 0}
        s = list(self._attn)
        return {
            "samples": len(s),
            "attn_p50_ms": round(_percentile(s, 50), 2),
            "attn_p99_ms": round(_percentile(s, 99), 2),
            "attn_max_ms": round(max(s), 2),
            "fallback_alerts": self._fallbacks,
            "elapsed_s": round(time.time() - self._start, 3),
        }
