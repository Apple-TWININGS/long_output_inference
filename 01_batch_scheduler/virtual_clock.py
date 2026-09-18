"""
virtual_clock.py — 调度模拟用的虚拟时钟。

**为什么需要它（原实现的致命缺陷）**：
`Request.arrived_at` 与调度器内部原先都用 `time.time()`（真实墙钟）。但模拟器
每一步只做一次纯 Python 的加减运算，跑完 8K decode 总共只花几毫秒墙钟。
后果：
  1. 统计出的 "P99 延迟" 实际是墙钟噪声（0.02~0.07s），与 8192 步 decode
     的真实量级（数十秒~分钟级）完全不符，无法作为优化依据；
  2. v3 的老化阈值 `force_admit_age=30.0`（秒）永远不可能触发 → 老化/防饿死
     逻辑在实验中等于没跑；
  3. 结果不可复现：同一份代码每次跑出的 P50/P99 都不同。

**修复思路**：把"一步 decode"映射为固定的虚拟时长 `step_ms`，调度器与请求
统一读虚拟时钟。于是：
  - 延迟单位 = 模拟毫秒，且与 02 层的 decode 单步时延模型（16~28ms）同量级；
  - 老化阈值、cooldown 等"秒"级参数在模拟中真正生效；
  - 完全确定性：同样的负载必然得到同样的数值。

默认 `step_ms=20.0`：一个 8192 输出的请求 ≈ 8192 × 20ms ≈ 164s，
与真实 7B~70B 在线服务的长文生成量级一致。

**实测标定**（A800 80GB PCIe + Llama-3-8B 形状，fp16，batch=1/ctx=2048）：
单步 21.18ms（P50），与默认的 20ms 只差 5.9%。调度实验的结论都是**相对比较**，
因此该偏差不影响"短请求 P99 −51.2%"这类结论。详见 `docs/gpu_calibration.md`。
"""

from __future__ import annotations

DEFAULT_STEP_MS = 20.0


class VirtualClock:
    """单调递增的虚拟时钟，单位秒；每 advance(1) 前进一个 decode step。"""

    def __init__(self, step_ms: float = DEFAULT_STEP_MS, start: float = 0.0):
        if step_ms <= 0:
            raise ValueError("step_ms 必须为正数")
        self.step_ms = float(step_ms)
        self._t = float(start)

    @property
    def step_s(self) -> float:
        """一个 decode step 对应的虚拟秒数。"""
        return self.step_ms / 1000.0

    def now(self) -> float:
        """当前虚拟时间（秒）。作为 time.time() 的替代品。"""
        return self._t

    def advance(self, steps: int = 1) -> float:
        """推进 steps 个 decode step，返回推进后的虚拟时间。"""
        self._t += steps * self.step_s
        return self._t

    def reset(self, start: float = 0.0) -> None:
        """重置到起点（每次实验前调用，保证可复现）。"""
        self._t = float(start)

    def steps_to_seconds(self, steps: int) -> float:
        return steps * self.step_s

    def seconds_to_steps(self, seconds: float) -> float:
        return seconds / self.step_s


# 全局单例：调度层与请求对象共享同一个时钟
clock = VirtualClock()


def steps_to_ms(steps: int, step_ms: float | None = None) -> float:
    """把 decode 步数换算为毫秒（默认用当前时钟的步长）。"""
    return steps * (clock.step_ms if step_ms is None else step_ms)


__all__ = ["VirtualClock", "clock", "DEFAULT_STEP_MS", "steps_to_ms"]
