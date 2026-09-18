"""
scheduler_v3.py — 老化 + 优先级混合调度

v2 的问题：纯"短剩余优先"可能让一个超长请求永远得不到服务（饿死）。
生产环境必须同时保证：吞吐不崩 + 任何请求都有界地完成时间。

本调度器在 v2 基础上加入：
  - 老化（aging）：等待越久的请求优先级随时间提升，防止饿死
  - 强制准入：等待超过 force_admit_age 的请求一定被放进来
  - 抢占（preemption）：若显存确实不够，抢占 KV 占用最大的运行中请求，
    把它退回等待队列（保留 generated，等价于断点续写），而不是突破显存上限

公式（与 README「公式」小节一一对应）：
    effective_remaining(r) = max(0, r.remaining - age(r) * aging_tokens_per_s)
    age(r)                 = now - r.arrived_at
    aging_tokens_per_s     = aging_rate * 1000          # 默认 0.05 -> 50 tokens/s
    强制准入条件            = age(r) >= force_admit_age
"""

from typing import List, Tuple

from .scheduler_v1 import Request
from .scheduler_v2 import LongOutputAwareScheduler
from .virtual_clock import clock


class AgingPriorityScheduler(LongOutputAwareScheduler):
    """
    排序键 = (effective_remaining, arrived_at)
    effective_remaining 随等待时间衰减（老化），老请求逐渐被视为"短剩余"。

    强制准入是"硬保证"：老化到阈值的请求不会再被 KV 水位线挡住，
    必要时通过抢占来腾出空间，保证不超硬上限、也不饿死。
    """

    def __init__(self, max_batch_size: int = 16, max_kv_blocks: int = 4096,
                 kv_headroom: int = 256, aging_rate: float = 0.05,
                 force_admit_age: float = 30.0, preempt_cooldown: float = 5.0):
        super().__init__(max_batch_size, max_kv_blocks, kv_headroom)
        self.aging_rate = aging_rate                 # 保留原参数名（每秒等效比例）
        self.aging_tokens_per_s = aging_rate * 1000  # 老化速度：默认 50 tokens/s
        self.force_admit_age = force_admit_age       # 等待超过此秒数强制准入
        self.preempt_cooldown = preempt_cooldown     # 同一请求最短抢占间隔（秒）
        self._preempted_at: dict = {}                # rid -> 上次被抢占的虚拟时刻

    # ---------- 老化 ----------
    def _age(self, req: Request, now: float) -> float:
        return max(0.0, now - req.arrived_at)

    def _effective_remaining(self, req: Request, now: float) -> float:
        # 老化：等待越久，等效剩余越短（优先级越高）
        return max(0.0, req.remaining - self._age(req, now) * self.aging_tokens_per_s)

    def _force_admit(self, req: Request, now: float) -> bool:
        return self._age(req, now) >= self.force_admit_age

    def _order_key(self, req: Request) -> Tuple[float, float]:
        now = clock.now()
        return (self._effective_remaining(req, now), req.arrived_at)

    # ---------- 抢占（保证强制准入不突破显存硬上限） ----------
    def _preempt_one(self, now: float, protect: set) -> bool:
        """
        抢占一个运行中的请求以腾出 KV：选 KV 占用最大者。
        被抢占者退回等待队列，`generated` 保留（等价断点续写）。
        返回是否成功抢占。
        """
        candidates = [
            r for r in self.running
            if r.rid not in protect
            and (now - self._preempted_at.get(r.rid, float("-inf"))) >= self.preempt_cooldown
        ]
        if not candidates:
            return False
        victim = max(candidates, key=lambda r: (r.kv_blocks, r.remaining))
        self.running.remove(victim)
        victim.started_at = None          # 标记未运行，退回等待队列续写
        self.waiting.append(victim)
        self._preempted_at[victim.rid] = now
        self.preemptions += 1
        return True

    def _hard_cap_ok(self, req: Request) -> bool:
        """硬上限：无论多急，都不能突破 max_kv_blocks（否则就是 OOM）。"""
        return (self._kv_used() + req.kv_blocks) <= self.max_kv_blocks

    def _force_admit_one(self, req: Request, now: float, protect: set) -> bool:
        """
        强制准入单个请求：先守水位线；水位线不够就抢占腾空间；
        最多放宽到硬上限（headroom 可被突破，显存硬上限不可突破）。
        """
        if not self._admission_ok(req):
            # 防饿死 与 防 OOM 的冲突点：原实现直接忽略全部 KV 限制强行塞入；
            # 现在改为抢占 KV 占用最大的运行请求来腾空间。
            guard = 0
            while not self._hard_cap_ok(req) and guard < len(self.running):
                if not self._preempt_one(now, protect=protect):
                    break
                guard += 1
            if not self._hard_cap_ok(req):
                return False
        if req in self.waiting:
            self.waiting.remove(req)
        self._admit(req)
        return True

    def _forced_order_key(self, req: Request) -> Tuple[float, int]:
        """
        强制集合内部的顺序：先"等得最久"（arrived_at 升序 = 老化最严重），
        同一时刻到达时优先"剩余更长"的。

        为什么不是简单 FIFO：本场景里一批请求常常同时到达（arrived_at 全相同），
        此时 FIFO 退化成"看谁排在列表前面"。而 waiting 每步都会按剩余长度
        重排，于是同刻到达的**短请求**永远排在长请求前面——长请求即使在
        强制集合里也会被反复插队，饥饿依旧存在（实测 v3 会退化成 v2）。
        剩余更长的请求一旦排不上，就再也排不上，所以同刻到达时长请求优先。
        """
        return (req.arrived_at, -req.remaining)

    def schedule(self) -> List[Request]:
        now = clock.now()

        # 1) 老化到阈值的请求强制准入（等得最久的优先）
        forced = sorted((r for r in self.waiting if self._force_admit(r, now)),
                        key=self._forced_order_key)
        for req in forced:
            if len(self.running) >= self.max_batch_size:
                # 位子被占满：只能等下一步（此时按老化排序，下一步仍会优先）
                break
            if not self._force_admit_one(req, now, protect={req.rid}):
                break

        # 2) 其余按"老化后的剩余长度"排序做常规准入
        self.waiting.sort(key=self._order_key)
        self._admit_pass()

        self._track_peak()
        return list(self.running)

    def stats(self) -> dict:
        s = super().stats()
        s.update({"aging_tokens_per_s": self.aging_tokens_per_s,
                  "force_admit_age": self.force_admit_age})
        return s
