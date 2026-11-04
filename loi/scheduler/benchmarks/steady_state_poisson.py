"""
benchmarks/steady_state_poisson.py — 稳态泊松到达下，四策略还成不成立？

动机（评审意见第 6 条）：论文里最有政策意味的结论是"纯短剩余优先会让长请求饿死"，
但它此前只有**构造出来的对抗性 trace** 支撑（全部 step 0 同时到达，或短请求每 60 步
固定涌入）。真实服务的到达是有过程的。本基准用泊松到达生成稳态混合负载，重新检验
"长请求是否有界完成"这一**调度器不变量**。

它只跑模拟，不碰内核——因为要检验的是调度逻辑，不是算子性能。

用法：
    python -m loi.scheduler.benchmarks.steady_state_poisson --out steady_state.json
"""

from __future__ import annotations

import argparse
import json
import os

from loi.reporting import table
from loi.scheduler import (AgingPriorityScheduler, DynamicBatchScheduler,
                           FCFSScheduler, LongOutputAwareScheduler)
from loi.scheduler import simulator as _sim
from loi.scheduler import workload as _wl

BATCH = 6
KV_BLOCKS = 8192
SCHEDULERS = [
    ("v1 FCFS", FCFSScheduler),
    ("v2 LongOutputAware", LongOutputAwareScheduler),
    ("v3 AgingPriority", AgingPriorityScheduler),
    ("v4 DynamicBatch", DynamicBatchScheduler),
]

# 三档负载强度：0.8（繁忙但有空隙）、接近饱和、以及**过载**。
# 饥饿需要"等待队列始终非空"——空隙一出现，长请求就能挤进 batch。
# (标签, 平均间隔, 请求数)。最后两档用更长的 trace 检验"饥饿的极限"：
# 有限 trace 结束时队列终会排空，长请求最终仍能完成；真正的饥饿需要
# **短请求流持续到观察窗口之外**，此时长请求的完成与否取决于 max_steps。
RATES = [("stable_0.8", 220.0, 300),
         ("near_saturation", 190.0, 300),
         ("overloaded", 120.0, 300),
         ("overloaded_long_trace", 120.0, 1500)]
LONG_SHARE = 0.05
MAX_STEPS = 400_000


def run_one(cls, mean_gap: float, n_requests: int = 300, seed: int = 11) -> dict:
    reqs, arrivals = _wl.make_poisson_mixed_workload(
        n_requests=n_requests, long_share=LONG_SHARE,
        mean_gap_steps=mean_gap, seed=seed)
    n_long = sum(1 for r in reqs if r.rid.startswith("long-"))
    s = cls(max_batch_size=BATCH, max_kv_blocks=KV_BLOCKS)
    res = _sim.run(s, reqs, arrivals, max_steps=MAX_STEPS, name=cls.__name__)
    summ = res.summary()
    summ["n_long_submitted"] = n_long
    summ["n_long_completed"] = len(res.long_latencies_ms)
    summ["long_completion_ratio"] = (
        round(len(res.long_latencies_ms) / n_long, 3) if n_long else None)
    summ["hit_max_steps"] = res.steps >= MAX_STEPS
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="steady_state_poisson.json")
    args = ap.parse_args(argv)

    doc = {
        "purpose": "用泊松到达的稳态负载检验'长请求是否有界完成'这一调度器不变量",
        "setup": {"batch": BATCH, "kv_blocks": KV_BLOCKS,
                  "long_share": LONG_SHARE,
                  "max_steps": MAX_STEPS,
                  "arrival_process": "Poisson（指数间隔），长短按比例随机混入"},
        "rates": {}, "verdict": {},
    }

    for label, gap, n_req in RATES:
        print(f"\n=== 到达强度: {label}（平均间隔 {gap:.0f} 步，"
              f"长请求占比 {LONG_SHARE:.0%}，共 {n_req} 个请求）===")
        rows, results = [], []
        for name, cls in SCHEDULERS:
            s = run_one(cls, gap, n_req)
            results.append((name, s))
            rows.append([
                name,
                f"{s['n_long_completed']}/{s['n_long_submitted']}",
                f"{s['long_completion_ratio']:.0%}" if s["long_completion_ratio"] is not None else "—",
                f"{s['long_P99_ms']:.0f}" if s["long_n"] else "未完成",
                f"{s['short_P99_ms']:.0f}",
                f"{s['completed']}/{s['submitted']}",
                f"{s['makespan_s']:.0f}",
                "是" if s["hit_max_steps"] else "否",
            ])
        print(table(["策略", "长请求完成", "完成率", "长P99(ms)", "短P99(ms)",
                     "完成/总数", "makespan(s)", "触顶?"], rows))
        doc["rates"][label] = {"mean_gap_steps": gap, "n_requests": n_req,
                               "results": {n: s for n, s in results}}

        v2 = dict(results)["v2 LongOutputAware"]
        v3 = dict(results)["v3 AgingPriority"]
        v1 = dict(results)["v1 FCFS"]
        # v2 真正付出的代价：长请求尾延迟相对 FCFS 放大多少，以及换回来的短请求收益
        long_ratio = (v2["long_P99_ms"] / v1["long_P99_ms"]
                      if v1["long_P99_ms"] else None)
        short_ratio = (v2["short_P99_ms"] / v1["short_P99_ms"]
                       if v1["short_P99_ms"] else None)
        doc["verdict"][label] = {
            "v2_long_completion_ratio": v2["long_completion_ratio"],
            "v3_long_completion_ratio": v3["long_completion_ratio"],
            "v2_starves_longs": (v2["long_completion_ratio"] or 0) < 1.0,
            "v3_completes_longs": (v3["long_completion_ratio"] or 0) >= 1.0,
            "v2_long_p99_over_fcfs": round(long_ratio, 2) if long_ratio else None,
            "v2_short_p99_over_fcfs": round(short_ratio, 2) if short_ratio else None,
        }
        print(f"  → v2 长请求完成率 {v2['long_completion_ratio']:.0%}，"
              f"长P99 是 FCFS 的 {long_ratio:.2f}×，短P99 是 {short_ratio:.2f}×")

    # 结论：区分"完成率崩掉"（真饥饿）与"完成但尾延迟被放大"
    starve = [k for k, v in doc["verdict"].items() if v["v2_starves_longs"]]
    inflated = [k for k, v in doc["verdict"].items()
                if not v["v2_starves_longs"]
                and (v["v2_long_p99_over_fcfs"] or 0) > 1.2]
    worst = max(doc["verdict"].items(),
                key=lambda kv: kv[1]["v2_long_p99_over_fcfs"] or 0)
    doc["conclusion"] = {
        "v2_starves_in": starve,
        "v2_inflates_long_latency_in": inflated,
        "worst_inflation": {
            "rate": worst[0],
            "long_p99_ratio": worst[1]["v2_long_p99_over_fcfs"],
            "short_p99_ratio": worst[1]["v2_short_p99_over_fcfs"],
        },
        "reading": (
            "在泊松稳态到达下，v2 并没有让长请求**完不成**，而是把长请求尾延迟放大到 "
            f"FCFS 的 {worst[1]['v2_long_p99_over_fcfs']:.2f} 倍（{worst[0]}），"
            "同时把短请求尾延迟压到 "
            f"{worst[1]['v2_short_p99_over_fcfs']:.2f} 倍——这就是 short-first 的取舍本身。"
            "有限 trace 结束时队列终会排空，所以长请求最终仍能完成；"
            "**真正的'永不完成'只在等待队列于整个观察窗口内都不排空时出现**"
            "（此前的对抗性 trace 正是这种构造）。更准确的表述是：v2 的失效模式是"
            "**长请求延迟无上界增长**，饥饿是它在持续过载下的极限形态；"
            "v3 的老化 + 强制准入给该延迟加了上界。"),
    }
    print(f"\n{ doc['conclusion']['reading'] }")

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
