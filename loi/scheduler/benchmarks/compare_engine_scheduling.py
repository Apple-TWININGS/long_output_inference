"""
benchmarks/compare_engine_scheduling.py — run the repository's burst workload against a
**real serving engine** (any OpenAI-compatible server) and compare scheduling policies
end to end.

Why this exists: sections 3.1–3.2 of the README report tail latency and starvation from a
virtual-clock *simulation*. The simulation is the deliverable, but it cannot tell you what a
real engine does, because a real engine has its own scheduler, kernels and batching policy.
This script closes that gap for the part of the claim that is engine-independent:

    "one 8K-output request monopolises the batch and stalls every short request behind it"

The comparison is between **two configurations of the same real engine** on the **same
burst workload**, which maps onto the simulator's v1 → v2 step:

    simulator v1 (FCFS)            <->  engine default scheduling
    simulator v2 (short-remain-first) <-> engine priority scheduling, priority derived
                                        from expected output length

What it measures per configuration: short-request P50/P99, long-request P50/P99, makespan,
and completion count. Absolute numbers are *not* comparable to the simulator's (different
step time, different batching); the comparison is the *direction and size of the effect
within each system*.

Usage (server already running):

    # baseline
    python -m loi.scheduler.benchmarks.compare_engine_scheduling \\
        --port 8000 --label fcfs --out ../results/engine_fcfs.json

    # same workload, long requests deprioritised
    python -m loi.scheduler.benchmarks.compare_engine_scheduling \\
        --port 8000 --label priority --priority by-length \\
        --out ../results/engine_priority.json

Then compare the two JSON files. The server must be started with a matching scheduling
policy (e.g. vLLM: `--scheduling-policy fcfs` vs `--scheduling-policy priority`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

HOST = "http://127.0.0.1"

# Same shape as the simulator's burst workload (benchmark_tail_latency.SCHEDULERS)
SHORT_OUTPUT_CHOICES = (256, 512, 1024, 2048)
SHORT_OUTPUT_WEIGHTS = (0.35, 0.30, 0.20, 0.15)
SEED = 20240903


def pct(values, q: float) -> float:
    """Nearest-rank percentile — same convention as loi.scheduler.simulator.percentile."""
    if not values:
        return 0.0
    s = sorted(values)
    k = math.ceil(q / 100.0 * len(s)) - 1
    return float(s[max(0, min(len(s) - 1, k))])


def build_workload(n_long: int, n_short: int, long_out: int,
                   seed: int = SEED) -> list:
    """Return [(rid, kind, max_tokens)] — long requests first, as in the simulator."""
    rng = random.Random(seed)
    out = [(f"long-{i:02d}", "long", long_out) for i in range(n_long)]
    for i in range(n_short):
        out.append((f"short-{i:02d}", "short",
                    rng.choices(SHORT_OUTPUT_CHOICES, weights=SHORT_OUTPUT_WEIGHTS, k=1)[0]))
    return out


_TOPICS = (
    "深海潜艇在冰层下缓慢下潜，声呐回波勾勒出未知海沟的轮廓",
    "守塔人把灯芯修剪到合适的长度，风暴正在外海聚集",
    "城市在清晨五点醒来，洒水车的声音先于光线抵达",
    "机器人第一次握笔，关节的力矩反馈让它迟疑了半秒",
    "旧书店的木地板在脚下轻响，书架顶层的灰尘缓慢飘落",
    "货轮穿过海峡时，船长在航海日志上记下风向与吃水",
    "雨林深处的菌丝网络正在交换养分，肉眼看不见却从未停歇",
    "望远镜对准猎户座旋臂，数据在磁盘上安静累积",
    "老式打字机的金属字锤敲击色带，留下一行行不均匀的墨迹",
    "冰川融水汇成溪流，把矿物碎屑带向更远的河口",
    "面包房的酵母在温水中苏醒，气泡一个接一个浮起",
    "档案馆的恒温系统低鸣，纸页的酸化在缓慢进行",
    "风电场叶片调整桨距角，应付午后突然增强的阵风",
    "手术灯下的缝合线走针均匀，监护仪的节律稳定",
    "沙漠里的观测站在夜间降温，金属支架发出细微的爆裂声",
    "图书馆的自动分拣线把书推入正确的格口，传感器逐个确认",
)


def make_prompt(rid: str, kind: str, max_tokens: int) -> str:
    """
    为每个请求生成**互不相同**的 prompt。

    这不是装饰性的细节：如果所有请求共用同一个长前缀，引擎的前缀缓存会让除第一个之外的
    每次 prefill 都变成近乎免费的命中（实测命中率 94.5%），于是这个基准赖以成立的
    "prefill 与 decode 争抢" 现象就消失了，测出来的只是排队。请求之间必须没有共享前缀。
    """
    rng = random.Random(f"{SEED}-{rid}-{kind}")
    n_phrases = 24 if kind == "long" else 6
    picks = [rng.choice(_TOPICS) for _ in range(n_phrases)]
    limit = 1200 if kind == "long" else 300
    body = "，".join(picks)[:limit]
    return f"【任务 {rid}】\n\n{body}。\n\n请续写这一段。"


def priority_for(kind: str, mode: str, max_tokens: int) -> int | None:
    """
    Map "expected remaining length" onto the engine's priority field.

    vLLM defines priority as **lower value = earlier handling** — `vllm serve --help`:
    "requests are handled based on given priority (lower value means earlier handling)".
    The simulator's v2 prefers the *shortest* remaining length, so short requests must get
    the low values. Writing `8192 - max_tokens` here inverts the experiment: it hands the
    long requests the lowest values, making the "priority" run behave like
    "long-request-first" — which is not the comparison this script claims to run.
    """
    if mode == "none":
        return None
    if mode == "by-length":
        return max_tokens          # short 256 -> 256, long 8192 -> 8192
    raise ValueError(f"unknown priority mode: {mode}")


def one_request(port: int, rid: str, kind: str, max_tokens: int,
                model: str, priority: int | None, results: list,
                t0: float, force_length: bool = True) -> None:
    """
    Submit one completion and record its end-to-end latency.

    `force_length` matters: `max_tokens` is an **upper bound**, not a target. Left alone, a
    chat model finishes a continuation after a few hundred tokens with finish_reason=stop, so
    a "8192-output request" is really a ~150-token request and the workload silently collapses
    into 36 short requests. Serving benchmarks therefore pin the length explicitly
    (`ignore_eos` + `min_tokens`), which is a vLLM OpenAI-API extension.
    """
    body = {
        "model": model,
        "prompt": make_prompt(rid, kind, max_tokens),
        "max_tokens": max_tokens,
        "temperature": 0.8,
        "top_p": 0.95,
    }
    if force_length:
        body["ignore_eos"] = True
        body["min_tokens"] = max_tokens
    if priority is not None:
        body["priority"] = priority
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"{HOST}:{port}/v1/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    submitted = time.perf_counter() - t0
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            payload = json.loads(resp.read().decode())
        finished = time.perf_counter() - t0
        text = payload["choices"][0].get("text", "")
        usage = payload.get("usage", {})
        results.append({
            "rid": rid, "kind": kind, "ok": True,
            "max_tokens": max_tokens,
            "priority": priority,
            "submitted_s": round(submitted, 3),
            "latency_s": round(finished - submitted, 3),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "finish_reason": payload["choices"][0].get("finish_reason"),
            "chars": len(text),
        })
    except Exception as exc:                          # noqa: BLE001
        results.append({"rid": rid, "kind": kind, "ok": False,
                        "error": f"{type(exc).__name__}: {exc}"})


def served_model_name(port: int) -> str:
    try:
        with urllib.request.urlopen(f"{HOST}:{port}/v1/models", timeout=10) as r:
            return json.loads(r.read().decode())["data"][0]["id"]
    except Exception:                                 # noqa: BLE001
        return "default"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--label", required=True, help="name for this configuration")
    ap.add_argument("--model", default=None)
    ap.add_argument("--n-long", type=int, default=4)
    ap.add_argument("--n-short", type=int, default=32)
    ap.add_argument("--long-output", type=int, default=8192)
    ap.add_argument("--priority", choices=["none", "by-length"], default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-force-length", action="store_true",
                    help="do not pin generation length (model may stop early)")
    args = ap.parse_args(argv)

    model = args.model or served_model_name(args.port)
    workload = build_workload(args.n_long, args.n_short, args.long_output)
    print(f"engine: {HOST}:{args.port}  model={model}  label={args.label}")
    print(f"workload: {args.n_long} long ({args.long_output} out) + "
          f"{args.n_short} short; priority={args.priority}")

    results: list = []
    t0 = time.perf_counter()
    threads = []
    for rid, kind, mt in workload:
        pri = priority_for(kind, args.priority, mt)
        th = threading.Thread(target=one_request,
                              args=(args.port, rid, kind, mt, model, pri,
                                    results, t0, not args.no_force_length))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    makespan = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    short = [r["latency_s"] for r in ok if r["kind"] == "short"]
    long_ = [r["latency_s"] for r in ok if r["kind"] == "long"]

    summary = {
        "label": args.label,
        "model": model,
        "priority_mode": args.priority,
        "workload": {"n_long": args.n_long, "n_short": args.n_short,
                     "long_output": args.long_output, "seed": SEED,
                     "forced_length": not args.no_force_length},
        "makespan_s": round(makespan, 2),
        "completed": len(ok),
        "failed": len(failed),
        "short_n": len(short),
        "short_p50_s": round(pct(short, 50), 2),
        "short_p99_s": round(pct(short, 99), 2),
        "long_n": len(long_),
        "long_p50_s": round(pct(long_, 50), 2),
        "long_p99_s": round(pct(long_, 99), 2),
        "requests": ok,
        "errors": failed[:10],
    }
    print(f"\n  completed {len(ok)}/{len(workload)}  makespan {makespan:.1f}s")
    print(f"  short  P50 {summary['short_p50_s']:7.2f}s  P99 {summary['short_p99_s']:7.2f}s")
    print(f"  long   P50 {summary['long_p50_s']:7.2f}s  P99 {summary['long_p99_s']:7.2f}s")
    if failed:
        print(f"  {len(failed)} requests failed; first error: {failed[0].get('error')}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
