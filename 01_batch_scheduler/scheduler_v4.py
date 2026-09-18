"""
scheduler_v4.py — 动态 Batch 重组（Dynamic Batch Rebalancing）

v3 解决了"谁先跑"，但没解决"跑一半的长请求占着位"。
本调度器在每步做运行时决策：
  - 检测到某请求剩余过长（超过阈值）且 batch 紧张 → 将其拆出/降级
  - 释放出的 GPU 位让给等待中的短请求，降低整体尾延迟
  - 被拆出的长请求进入 low_priority 队列，闲时再续写
    （checkpoint 续写由 04 层提供；本层保留 generated，不丢进度）

这是把"一次 8K 生成本质上是一段长任务流"思想落到调度层的实现。

修复的三个缺陷（详见 git 说明 / README「公式」）：
  1. 原实现 `max(low_priority, key=arrived_at)` 取到的是**最新**到达的请求，
     与注释"老化最严重"（最老）完全相反 → 饥饿的永远是同一个请求；
  2. `_maybe_demote` 在等待队列为空时也会降级，随即又被恢复 → 每步空转
     （抖动/livelock），且不解决任何问题；
  3. 被降级进 low_priority 的请求绕过了 v3 的老化路径，
     若短请求持续到达，长请求会被无限期饿死。
"""

from typing import List

from .scheduler_v1 import Request
from .scheduler_v3 import AgingPriorityScheduler
from .virtual_clock import clock


class DynamicBatchScheduler(AgingPriorityScheduler):
    """
    在 v3 的老化优先级基础上增加：
      - 运行时扫描：剩余过长的请求若阻塞了 batch，则降级到 low_priority
      - low_priority 队列在 running 有空位且 waiting 为空时才续写
      - 老化保护：low_priority 中等待超时的请求会被拉回正常队列参与老化准入
    """

    def __init__(self, max_batch_size: int = 16, max_kv_blocks: int = 4096,
                 kv_headroom: int = 256, aging_rate: float = 0.05,
                 force_admit_age: float = 30.0, preempt_cooldown: float = 5.0,
                 long_req_threshold: int = 4096, demote_cooldown: float = 10.0):
        super().__init__(max_batch_size, max_kv_blocks, kv_headroom,
                         aging_rate, force_admit_age, preempt_cooldown)
        self.long_req_threshold = long_req_threshold  # 剩余超此视为"长请求"
        self.demote_cooldown = demote_cooldown        # 同一请求最短降级间隔（秒）
        self.low_priority: List[Request] = []         # 被降级的长请求
        self._demoted_at: dict = {}                   # rid -> 上次被降级的虚拟时刻

    def _maybe_demote(self, now: float) -> None:
        """
        若 running 已满、且确有等待者在排队，才把剩余最长的请求降级以释放位子。
        没有等待者时降级毫无意义（马上又会被恢复），只会造成抖动。
        """
        if len(self.running) < self.max_batch_size:
            return
        if not self.waiting:
            return  # 修复 2：无人在等 → 不做无意义的降级/恢复循环
        candidates = [
            r for r in self.running
            if r.remaining > self.long_req_threshold
            and (now - self._demoted_at.get(r.rid, float("-inf"))) >= self.demote_cooldown
        ]
        if not candidates:
            return
        victim = max(candidates, key=lambda r: r.remaining)
        self.running.remove(victim)
        victim.started_at = None            # 标记未运行，等待续写（generated 保留）
        self.low_priority.append(victim)
        self._demoted_at[victim.rid] = now

    def _promote_from_low_priority(self, now: float) -> None:
        """
        把 low_priority 里的请求请回来：
          A) 老化到阈值 → 回到 waiting，走 v3 的强制准入（防饿死，修复 3）
          B) running 有空位且 waiting 为空 → 直接续写（闲时续写，见类注释）
        """
        for req in list(self.low_priority):
            if self._force_admit(req, now):
                self.low_priority.remove(req)
                self.waiting.append(req)

        # 闲时续写：没有等待者时，把最久等待的长请求捞回来跑（有 slot 且 KV 允许）
        while (not self.waiting and self.low_priority
               and len(self.running) < self.max_batch_size):
            # 修复 1：取"等待最久"（arrived_at 最小）的那个，而不是最新到达的
            cont = min(self.low_priority, key=lambda r: r.arrived_at)
            if not self._admission_ok(cont):
                break
            self.low_priority.remove(cont)
            self._admit(cont)

    def schedule(self) -> List[Request]:
        now = clock.now()
        self._promote_from_low_priority(now)
        self._maybe_demote(now)
        return super().schedule()

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.low_priority)

    def stats(self) -> dict:
        s = super().stats()
        s.update({"low_priority": len(self.low_priority),
                  "long_req_threshold": self.long_req_threshold})
        return s
