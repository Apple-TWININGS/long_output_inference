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


def test_poisson_workload_is_reproducible_and_mixed():
    """
    泊松负载生成器必须可复现、且真的产生"分散到达 + 长短混合"。

    这条同时防止两种退化：种子没生效（不可复现），或到达时刻全为 0
    （悄悄退化成 burst 场景，那就不再是"稳态到达"的检验了）。
    """
    reqs, arrivals = _wl.make_poisson_mixed_workload(
        n_requests=200, long_share=0.05, mean_gap_steps=200.0, seed=11)
    reqs2, arrivals2 = _wl.make_poisson_mixed_workload(
        n_requests=200, long_share=0.05, mean_gap_steps=200.0, seed=11)
    assert arrivals == arrivals2, "同一种子必须给出相同到达时刻"
    assert arrivals == sorted(arrivals), "到达时刻必须单调"
    n_zero = sum(1 for a in arrivals if a == 0)
    assert n_zero <= 2, f"太多请求在 t=0 到达，退化成 burst 了: {n_zero}"
    assert arrivals[-1] > 10_000, f"到达跨度太小，不构成稳态负载: {arrivals[-1]}"
    long_n = sum(1 for r in reqs if r.rid.startswith("long-"))
    assert 2 <= long_n <= 40, f"长请求数量异常: {long_n}"
    print("[PASS] test_poisson_workload_is_reproducible_and_mixed",
          {"long": long_n, "span_steps": arrivals[-1]})


def test_simulator_rejects_reused_request_objects():
    """
    复用跑过一轮的 Request 必须报错，而不是静默给出"所有请求一步完成"的错误结果。

    实测踩到的坑：对比四个策略时若只构造一次 workload，第二次起 `generated` 已是满值、
    `remaining` 为 0，长请求的延迟会变成 20 ms（一步）——数字看着合理，其实全错。
    """
    reqs, arrivals = _wl.make_poisson_mixed_workload(
        n_requests=20, long_share=0.2, mean_gap_steps=50.0, seed=5)
    _sim.run(_sched.FCFSScheduler(max_batch_size=BATCH, max_kv_blocks=KV),
             reqs, arrivals, max_steps=50_000, name="first")
    try:
        _sim.run(_sched.LongOutputAwareScheduler(max_batch_size=BATCH, max_kv_blocks=KV),
                 reqs, arrivals, max_steps=50_000, name="second")
    except ValueError as exc:
        assert "已被上一轮模拟修改" in str(exc), exc
        print("[PASS] test_simulator_rejects_reused_request_objects")
        return
    raise AssertionError("复用被污染的请求对象竟然没有报错")


def test_v2_trades_long_latency_for_short_under_poisson():
    """
    泊松稳态到达下，v2 的失效模式是**长请求尾延迟被放大**，而不是"完不成"。

    这条记录了一个重要的口径修正：有限 trace 结束时队列终会排空，所以长请求最终都能
    完成；真正的饥饿只在队列于整个观察窗口内都不排空时出现（对抗性 trace 的构造）。
    因此可检验的不变量是**取舍方向**：v2 的长 P99 高于 FCFS，而短 P99 低于 FCFS。

    注意每次 run() 都必须**重新构造 workload**（见上一条测试）。
    """
    def run(cls):
        reqs, arrivals = _wl.make_poisson_mixed_workload(
            n_requests=300, long_share=0.05, mean_gap_steps=120.0, seed=11)
        s = cls(max_batch_size=BATCH, max_kv_blocks=KV)
        return _sim.run(s, reqs, arrivals, max_steps=200_000,
                        name=cls.__name__).summary()

    v1 = run(_sched.FCFSScheduler)
    v2 = run(_sched.LongOutputAwareScheduler)

    assert v2["completed"] == v2["submitted"], "有限 trace 下 v2 应当全部完成"
    assert v2["long_P99_ms"] > v1["long_P99_ms"], (v2["long_P99_ms"], v1["long_P99_ms"])
    assert v2["short_P99_ms"] < v1["short_P99_ms"], (
        v2["short_P99_ms"], v1["short_P99_ms"])
    ratio = v2["long_P99_ms"] / v1["long_P99_ms"]
    print(f"  长P99 放大 {ratio:.2f}×（{v2['long_P99_ms']:.0f} vs "
          f"{v1['long_P99_ms']:.0f}），短P99 降至 "
          f"{v2['short_P99_ms'] / v1['short_P99_ms']:.2f}×")
    print("[PASS] test_v2_trades_long_latency_for_short_under_poisson")


if __name__ == "__main__":
    test_long_request_finishes_under_pressure()
    test_force_admit_respects_kv_hard_cap()
    test_poisson_workload_is_reproducible_and_mixed()
    test_simulator_rejects_reused_request_objects()
    test_v2_trades_long_latency_for_short_under_poisson()
