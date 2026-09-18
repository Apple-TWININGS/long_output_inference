"""
cpu_idle_monitor.py — 监控 CPU 是否空闲，决定能否把 prefill 的计算 offload 到 CPU。

设计动机：长输出场景 decode 在 GPU 上，prefill 也是 GPU 重负载。
若 GPU 上 prefill/decode 交织导致 decode 抖动，可把 prefill 拆到 CPU 空闲时做。
本模块采样 /proc/stat（Linux）给出 CPU 空闲率，供调度决策参考。
"""

import time


class CPUIdleMonitor:
    def __init__(self, sample_interval: float = 0.5):
        self.sample_interval = sample_interval
        self._last = self._read_cpu()
        self._idle_ratio = 1.0

    def _read_cpu(self):
        try:
            with open("/proc/stat") as f:
                line = f.readline()
            parts = list(map(int, line.split()[1:]))
            # user nice system irq softirq steal guest guest_nice
            total = sum(parts)
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            return total, idle
        except Exception:
            return 0, 0

    def sample(self) -> float:
        cur = self._read_cpu()
        dtotal = cur[0] - self._last[0]
        didle = cur[1] - self._last[1]
        self._last = cur
        self._idle_ratio = (didle / dtotal) if dtotal > 0 else 1.0
        return self._idle_ratio

    @property
    def idle_ratio(self) -> float:
        return self._idle_ratio
