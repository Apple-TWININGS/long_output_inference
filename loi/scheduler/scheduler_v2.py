"""
scheduler_v2.py — 长输出感知调度（Long-Output-Aware Scheduling）

关键突破：默认 FCFS 不懂"这个请求还要跑多久"。
在长文生成场景下，一个 8K 输出请求会占住 batch 很长时间，
让后面一堆短请求干等 → P99 尾延迟爆炸。

本调度器引入两个信号：
  1. 预估剩余输出长度 (remaining) —— 优先完成快结束的任务
  2. KV 占用成本 (kv_blocks)    —— 避免一个长请求独占显存挤掉其他请求

排序键 = remaining（短剩余优先），辅以 KV 成本约束做准入控制。
这是解决长尾延迟的真正关键。

公式（与 README「公式」小节一一对应）：
    排序键        = (remaining, arrived_at)
    准入条件      = kv_used + req.kv_blocks <= max_kv_blocks - kv_headroom
    req.kv_blocks = (input_len + generated + 15) // 16 + 1
"""

from typing import List, Tuple

from .scheduler_v1 import Request, FCFSScheduler
from .virtual_clock import clock


class LongOutputAwareScheduler(FCFSScheduler):
    """
    准入 + 排序都感知"剩余长度"和"KV 占用"。
    - 等待队列按 remaining 升序排列（快结束的先跑）
    - 准入时检查加入后 KV 是否超预算，超则跳过（让长请求继续等）
    """

    def __init__(self, max_batch_size: int = 16, max_kv_blocks: int = 4096,
                 kv_headroom: int = 256):
        super().__init__(max_batch_size, max_kv_blocks)
        self.kv_headroom = kv_headroom  # 预留 headroom，防止突发 OOM

    # ---------- 可被子类覆盖的排序 / 准入策略 ----------
    def _order_key(self, req: Request) -> Tuple[float, float]:
        """默认排序键：剩余长度升序，同剩余按到达时间（FIFO）。"""
        return (req.remaining, req.arrived_at)

    def _kv_limit(self) -> int:
        """准入水位线：不超过 硬上限 - headroom。"""
        return max(0, self.max_kv_blocks - self.kv_headroom)

    def _admission_ok(self, req: Request) -> bool:
        return (self._kv_used() + req.kv_blocks) <= self._kv_limit()

    def _admit_pass(self) -> None:
        """
        按当前等待队列顺序做一次准入扫描（调用前需已排序）。

        修复：原实现用 `self.waiting.pop(0)` 跳过 KV 不足的候选，
        被弹出的请求直接**从等待队列消失**，再也不会被调度 → 静默丢请求
        （表现为实验"提前收工"、部分请求永远拿不到结果）。
        现在只做扫描式跳过，绝不丢弃。
        """
        admitted: List[Request] = []
        for req in self.waiting:
            if len(self.running) + len(admitted) >= self.max_batch_size:
                break
            if not self._admission_ok(req):
                # KV 不够：跳过它，继续看后面的候选（不丢弃！）
                self.skipped_admissions += 1
                continue
            admitted.append(req)

        for req in admitted:
            self.waiting.remove(req)
            self._admit(req)

    # ---------- 主循环 ----------
    def schedule(self) -> List[Request]:
        self.waiting.sort(key=self._order_key)
        self._admit_pass()
        self._track_peak()
        return list(self.running)

    def stats(self) -> dict:
        s = super().stats()
        s.update({"kv_headroom": self.kv_headroom, "kv_limit": self._kv_limit()})
        return s
