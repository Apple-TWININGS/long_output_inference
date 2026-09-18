"""
tests/test_starvation.py — 验证长请求不会被饿死（v3/v4 老化 + 强制准入）。

场景：开头 6 个短请求与长请求同时到达把 batch 占满，之后短请求持续涌入，
等待队列始终非空。纯"短剩余优先"的 v2 会让长请求永远排不上队。

修复记录：原实现用 `deadline = time.time() + 8` 控制投递节奏，但模拟循环
跑完 3 万步只用几毫秒墙钟 → 20 个短请求在第一微秒内全部投完，
`force_admit_age=2.0`（秒）永远不可能触发，老化逻辑实际从未被执行。
现在统一用 virtual_clock，老化阈值在模拟中真正生效。
"""

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_sched = importlib.import_module("loi.scheduler")
_sim = importlib.import_module("loi.scheduler.simulator")
_wl = importlib.import_module("loi.scheduler.workload")
_ru = importlib.import_module("loi.reporting")

BATCH, KV = 6, 8192
N_LONG, N_SHORT, GAP, MAX_STEPS = 2, 200, 60, 20_000


def _run(cls, **kw):
    reqs, arrivals = _wl.make_sustained_short_pressure(
        n_long=N_LONG, n_short=N_SHORT, arrival_gap_steps=GAP, saturate_at_t0=BATCH)
    s = cls(max_batch_size=BATCH, max_kv_blocks=KV, **kw)
    return _sim.run(s, reqs, arrivals, max_steps=MAX_STEPS, name=cls.__name__)


def test_long_request_finishes_under_pressure():
    v2 = _run(_sched.LongOutputAwareScheduler)
    v3 = _run(_sched.AgingPriorityScheduler)

    print(_ru.table(
        ["策略", "长请求完成", "长请求P99(ms)", "完成/总数"],
        [["v2 LongOutputAware", f"{len(v2.long_latencies_ms)}/{N_LONG}",
          f"{_sim.percentile(v2.long_latencies_ms, 99):.0f}" if v2.long_latencies_ms else "未完成",
          f"{v2.completed}/{v2.submitted}"],
         ["v3 AgingPriority", f"{len(v3.long_latencies_ms)}/{N_LONG}",
          f"{_sim.percentile(v3.long_latencies_ms, 99):.0f}",
          f"{v3.completed}/{v3.submitted}"]]))

    # 纯短剩余优先：没有老化机制，长请求在持续短请求压力下永远排不上队
    assert len(v2.long_latencies_ms) < N_LONG, \
        "v2 竟然完成了长请求？请确认压力场景是否真的把 batch 占满了"

    # 老化 + 强制准入：长请求必须在有界时间内完成
    assert len(v3.long_latencies_ms) == N_LONG, \
        f"v3 未能完成长请求（被饿死）: {v3.unfinished[:5]}"

    # 有界性：等待时间不应远超 force_admit_age + 生成长度
    force_age_ms = 30.0 * 1000
    gen_ms = 8192 * 20.0
    bound = force_age_ms + gen_ms * 1.5
    worst = max(v3.long_latencies_ms)
    assert worst <= bound, f"v3 长请求延迟 {worst:.0f}ms 超出上界 {bound:.0f}ms"
    print(f"  长请求最差延迟 {worst:.0f}ms ≤ 上界 {bound:.0f}ms")
    print("[PASS] test_long_request_finishes_under_pressure — v3 保证了长请求有界完成")


def test_force_admit_respects_kv_hard_cap():
    """
    强制准入在"做决定的那一刻"不能突破 KV 硬上限。

    历史缺陷：原实现在水位线不够时直接忽略全部 KV 限制把请求塞进 running。
    这里用子类监视每一次 `_admit`，把"准入瞬间"的账算清楚。
    """
    tight_kv = 700          # 单个请求约 130 blocks → 同时只能容纳 5 个
    reqs, arrivals = _wl.make_sustained_short_pressure(
        n_long=2, n_short=60, arrival_gap_steps=60, saturate_at_t0=BATCH)

    class Monitored(_sched.AgingPriorityScheduler):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.violations = []
            self.admissions = 0

        def _admit(self, req):
            used = self._kv_used()
            if used + req.kv_blocks > self.max_kv_blocks:
                self.violations.append((used, req.kv_blocks, self.max_kv_blocks))
            self.admissions += 1
            super()._admit(req)

    s = Monitored(max_batch_size=BATCH, max_kv_blocks=tight_kv)
    res = _sim.run(s, reqs, arrivals, max_steps=12_000, name="v3-tight")

    assert not s.violations, f"强制准入突破了 KV 硬上限: {s.violations[:3]}"
    assert res.preemptions > 0, "本场景应触发抢占（否则没测到该路径）"

    # 注意：kv_peak > 硬上限并不代表准入违规 —— KV 会随生成增长
    # ((input+generated+15)//16 + 1)，准入时算得再准，运行中仍会膨胀。
    # 这正是 05 层（预算水位线 / 抢占 / 换出）要解决的问题，这里如实量化出来。
    print(f"  准入 {s.admissions} 次，无一突破硬上限 {tight_kv}；抢占 {res.preemptions} 次")
    print(f"  运行期 KV 峰值 {res.kv_peak_blocks}（> 上限，来自生成过程中的 KV 增长），"
          f"超预算步数 {res.kv_over_budget_steps}/{res.steps}")
    print("[PASS] test_force_admit_respects_kv_hard_cap — 准入瞬间不突破显存硬上限")


if __name__ == "__main__":
    test_long_request_finishes_under_pressure()
    test_force_admit_respects_kv_hard_cap()
