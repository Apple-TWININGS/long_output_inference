"""
scheduler_v1.py — FCFS 基线调度器

最朴素的先来先服务：等待队列头部出队，加入运行 batch。
新请求在运行 batch 有空位时见缝插针加入（Continuous Batching 的默认行为）。

这是对照组的"什么都不做"策略，用于量化后续优化的增益。

时间基准见 `virtual_clock`：所有时间戳都取自虚拟时钟（1 step = step_ms），
因此延迟统计是确定性的、且与真实 decode 步数量级一致。
"""

from dataclasses import dataclass, field
from typing import List, Optional

from .virtual_clock import clock


@dataclass
class Request:
    rid: str
    input_len: int
    max_output_len: int = 8192
    arrived_at: float = field(default_factory=clock.now)
    generated: int = 0          # 已生成 token 数
    started_at: Optional[float] = None
    finished_at: Optional[float] = None

    @property
    def remaining(self) -> int:
        return max(0, self.max_output_len - self.generated)

    @property
    def kv_blocks(self) -> int:
        # 简化：每 16 tokens 占一个 KV block
        return (self.input_len + self.generated + 15) // 16 + 1

    @property
    def is_done(self) -> bool:
        return self.generated >= self.max_output_len

    def latency_s(self) -> Optional[float]:
        """端到端延迟（虚拟秒）；未完成返回 None。"""
        if self.finished_at is None:
            return None
        return self.finished_at - self.arrived_at

    def latency_steps(self) -> Optional[float]:
        """端到端延迟（decode 步数），便于跨配置对比。"""
        lat = self.latency_s()
        return None if lat is None else lat / clock.step_s


class FCFSScheduler:
    """基线：严格按到达顺序调度，运行 batch 满则排队。"""

    def __init__(self, max_batch_size: int = 16, max_kv_blocks: int = 4096):
        self.max_batch_size = max_batch_size
        self.max_kv_blocks = max_kv_blocks
        self.waiting: List[Request] = []
        self.running: List[Request] = []
        # 观测项（原先完全没有，导致"是否丢请求/是否超预算"无法被实验发现）
        self.kv_peak_blocks = 0
        self.skipped_admissions = 0
        self.preemptions = 0

    def submit(self, req: Request):
        # 若调用方自行设置了 arrived_at，尊重它；否则由 dataclass 取虚拟时钟
        self.waiting.append(req)

    def _kv_used(self) -> int:
        return sum(r.kv_blocks for r in self.running)

    def _admit(self, req: Request) -> None:
        req.started_at = clock.now()
        self.running.append(req)

    def _track_peak(self) -> None:
        self.kv_peak_blocks = max(self.kv_peak_blocks, self._kv_used())

    @property
    def has_work(self) -> bool:
        """是否还有未完成的请求（驱动循环据此判断能否收工）。"""
        return bool(self.waiting or self.running)

    @property
    def pending(self) -> int:
        return len(self.waiting)

    def schedule(self) -> List[Request]:
        """每步调度：先把等待队列头部塞进运行 batch，再返回本步要跑的请求。"""
        while (len(self.running) < self.max_batch_size
               and self._kv_used() < self.max_kv_blocks
               and self.waiting):
            nxt = self.waiting.pop(0)
            self._admit(nxt)
        self._track_peak()
        return list(self.running)

    def step(self):
        """模拟一步 decode：每个运行请求生成 1 token。"""
        for r in list(self.running):
            r.generated += 1
            if r.generated >= r.max_output_len:
                r.finished_at = clock.now()
                self.running.remove(r)

    def stats(self) -> dict:
        return {
            "waiting": len(self.waiting),
            "running": len(self.running),
            "kv_used_blocks": self._kv_used(),
            "kv_peak_blocks": self.kv_peak_blocks,
            "skipped_admissions": self.skipped_admissions,
            "preemptions": self.preemptions,
        }
