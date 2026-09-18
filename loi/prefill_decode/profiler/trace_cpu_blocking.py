"""
profiler/trace_cpu_blocking.py — 追踪主循环中因 CPU 预处理（tokenize/后处理）
导致的 GPU decode 节奏阻塞。记录每次"应步进却因 CPU 忙而延迟"的事件。

修复：
  1. `_last_step_ms` 只在 `step()` 结束时才被赋值，若在第一次 step 之前读
     `_last_step_ms`（或 `summary()` 想统计它）就会 AttributeError；
  2. `summary()` 只统计了手工 `record_block` 的事件，`step()` 采集到的
     迭代间隔根本没被用上，"decode 节奏"其实没有被度量。
"""

import math
import time
from contextlib import contextmanager

from dataclasses import dataclass, field


@dataclass
class CPURhythmTracer:
    events: list = field(default_factory=list)     # (ts, blocker_name, blocked_ms)
    step_ms_list: list = field(default_factory=list)
    _last_step_ms: float = 0.0
    _last_ts: float | None = None

    @contextmanager
    def step(self):
        """包围一次 decode 主循环迭代，自动记录迭代间隔。"""
        t0 = time.perf_counter()
        yield
        dt = (time.perf_counter() - t0) * 1000.0
        self._last_step_ms = dt
        self.step_ms_list.append(dt)

    @property
    def last_step_ms(self) -> float:
        return self._last_step_ms

    def record_block(self, name: str, blocked_ms: float):
        self.events.append((time.time(), name, blocked_ms))

    def _percentile(self, values: list, q: float) -> float:
        """最近秩百分位（与 01 层 simulator.percentile 同一口径）。"""
        if not values:
            return 0.0
        s = sorted(values)
        k = math.ceil(q / 100.0 * len(s)) - 1
        return s[max(0, min(len(s) - 1, k))]

    def summary(self) -> dict:
        out = {"steps_traced": len(self.step_ms_list),
               "block_events": len(self.events)}
        if self.step_ms_list:
            out.update({
                "step_p50_ms": round(self._percentile(self.step_ms_list, 50), 3),
                "step_p99_ms": round(self._percentile(self.step_ms_list, 99), 3),
                "step_max_ms": round(max(self.step_ms_list), 3),
            })
        if self.events:
            total = sum(e[2] for e in self.events)
            out.update({
                "total_blocked_ms": round(total, 3),
                "worst_block": max(self.events, key=lambda e: e[2])[1],
                "blocked_ratio": round(
                    total / (total + sum(self.step_ms_list)), 4)
                if (total + sum(self.step_ms_list)) > 0 else 0.0,
            })
        return out
