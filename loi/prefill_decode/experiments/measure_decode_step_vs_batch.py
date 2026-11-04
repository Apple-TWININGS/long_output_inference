"""
experiments/measure_decode_step_vs_batch.py — 在真引擎里测 decode 单步延迟随 batch 的变化。

为什么需要它（这一条是审稿意见指出的方法论漏洞）：
`ChunkedPrefillTuner` 的 chunk 预算公式是

    chunk* = (target_decode_ms − base_decode_ms) / k

其中 `base_decode_ms` 是**纯 decode 单步延迟**，而它随 batch 增长得很快。原来的校准取
batch-1 的值（21.18 ms），但真实服务跑 `--max-num-seqs 6` 甚至更高——用最乐观的单条值
去算，会系统性高估可用的 prefill 预算。

原先那组 batch 数字（21.18 / 23.03 / 42.96 ms）来自 transformers + 随机权重的 profile，
不是引擎内核。本脚本用 **vLLM 自己的内核**、真实权重，测同一件事：并发 N 条序列时，
稳态 decode 的步间间隔是多少。这样 §3.2 的 batch 修正是引擎实测，而不是跨实现的推断。

方法：
  起一个 `--max-num-seqs 32` 的服务，然后并发发 N 条流式请求（N = 1/6/8/16/32），
  从 SSE 流里取每个 token 的到达时刻，算**步间间隔**（= 一个 decode step 的墙钟时间）。
  丢掉每条序列的前几个 token（prefill→decode 切换、首 token 波动），再取 P50/P95。

为什么不用重启服务改成不同 --max-num-seqs：并发的序列数就是 batch，只要 N ≤ max_num_seqs，
引擎就会把它们编进同一批。这样一次启动测完五档，省掉 5 次重启。

用法（服务已在跑）：
    python measure_decode_step_vs_batch.py --port 8100 --batch 1 6 8 16 32 \
        --prompt-tokens 2000 --max-tokens 192 --out decode_vs_batch.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import statistics
import threading
import time

TOPICS = (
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
)


def build_prompt(target_chars: int, salt: int) -> str:
    """造一段约 target_chars 字的唯一 prompt（不同 salt 之间无共享前缀）。"""
    out = []
    i = salt
    while sum(len(x) for x in out) < target_chars:
        out.append(TOPICS[i % len(TOPICS)])
        i += 1
    return "".join(out)[:target_chars]


def one_stream(host: str, port: int, model: str, prompt: str, max_tokens: int,
               out: dict, idx: int) -> None:
    """发一条流式请求，记录每个 token 的到达时刻（秒，同一起点）。"""
    body = json.dumps({
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0.8, "top_p": 0.95, "ignore_eos": True,
        "min_tokens": max_tokens, "stream": True,
        "stream_options": {"include_usage": True},
    })
    stamps = []
    prompt_tokens = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=1800)
        conn.request("POST", "/v1/completions", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            out[idx] = {"error": f"HTTP {resp.status}: {resp.read()[:200]!r}"}
            return
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage") or {}
            if usage.get("prompt_tokens"):
                prompt_tokens = usage["prompt_tokens"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text"):
                stamps.append(time.perf_counter())
        conn.close()
    except Exception as exc:                          # noqa: BLE001
        out[idx] = {"error": f"{type(exc).__name__}: {exc}"}
        return
    out[idx] = {"stamps": stamps, "prompt_tokens": prompt_tokens}


def measure(host: str, port: int, model: str, batch: int, prompt_tokens: int,
            max_tokens: int, warmup_drop: int) -> dict:
    """并发 batch 条序列，返回该档的步间间隔统计。"""
    # 先单独发一条确认服务可用，并拿到真实 prompt token 数
    probe: dict = {}
    one_stream(host, port, model, build_prompt(prompt_tokens, 0), 8, probe, 0)
    if "error" in probe.get(0, {}):
        return {"batch": batch, "error": probe[0]["error"]}

    results: dict = {}
    threads = []
    t0 = time.perf_counter()
    for i in range(batch):
        th = threading.Thread(target=one_stream,
                              args=(host, port, model,
                                    build_prompt(prompt_tokens, 100 + i),
                                    max_tokens, results, i))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    elapsed = time.perf_counter() - t0

    intervals = []
    completion_tokens = 0
    errors = []
    for i in range(batch):
        r = results.get(i, {})
        if "error" in r:
            errors.append(r["error"])
            continue
        st = r.get("stamps") or []
        completion_tokens += len(st)
        for a, b in zip(st[warmup_drop:], st[warmup_drop + 1:]):
            intervals.append(b - a)

    if not intervals:
        return {"batch": batch, "error": f"no intervals; errors={errors[:2]}"}

    ms = [x * 1000 for x in intervals]
    ms.sort()

    def pct(q: float) -> float:
        k = max(0, min(len(ms) - 1, int(round(q / 100 * len(ms))) - 1))
        return ms[k]

    pt = next((results[i].get("prompt_tokens") for i in range(batch)
               if results.get(i, {}).get("prompt_tokens")), None)
    return {
        "batch": batch,
        "prompt_tokens": pt,
        "samples": len(ms),
        "step_p50_ms": round(statistics.median(ms), 2),
        "step_p95_ms": round(pct(95), 2),
        "step_p99_ms": round(pct(99), 2),
        "step_sd_ms": round(statistics.stdev(ms), 2) if len(ms) > 1 else 0.0,
        "wall_s": round(elapsed, 2),
        "tokens_per_s": round(completion_tokens / elapsed, 1) if elapsed else 0.0,
        "errors": errors[:3],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 6, 8, 16, 32])
    ap.add_argument("--prompt-tokens", type=int, default=2000,
                    help="目标 prompt 长度（字），用于贴近 ctx=2048 的标定点")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--warmup-drop", type=int, default=3)
    ap.add_argument("--out", default="decode_vs_batch.json")
    args = ap.parse_args(argv)

    print(f"引擎 {args.host}:{args.port}  每条 {args.max_tokens} token  "
          f"prompt≈{args.prompt_tokens} 字  丢弃前 {args.warmup_drop} 个间隔\n")
    print(f"{'batch':>6} {'prompt_tok':>10} {'样本':>6} {'步长P50':>9} "
          f"{'P95':>8} {'吞吐 tok/s':>11}")
    print("-" * 58)
    rows = []
    for b in args.batch:
        r = measure(args.host, args.port, args.model, b, args.prompt_tokens,
                    args.max_tokens, args.warmup_drop)
        rows.append(r)
        if "error" in r:
            print(f"{b:>6}  ERROR: {r['error'][:70]}")
            continue
        print(f"{b:>6} {str(r['prompt_tokens']):>10} {r['samples']:>6} "
              f"{r['step_p50_ms']:>9.2f} {r['step_p95_ms']:>8.2f} "
              f"{r['tokens_per_s']:>11.1f}")

    # ---- batch 惩罚（只报相对量，**不要**在这里换算成 token 预算）----
    ok = [r for r in rows if "error" not in r]
    if ok:
        base1 = next((r["step_p50_ms"] for r in ok if r["batch"] == 1), None)
        print("\n=== batch 惩罚（相对 batch 1）===")
        print("  注意：这里**只报相对量**。把某个模型的 base 和另一个模型的 k 相乘去算"
              "绝对 chunk，是错的——\n  两者都随模型形状与实现变化（见下方说明）。")
        print(f"{'batch':>6} {'步长P50(ms)':>12} {'相对 batch 1':>14}")
        print("-" * 36)
        for r in ok:
            rel = (r["step_p50_ms"] / base1) if base1 else float("nan")
            print(f"{r['batch']:>6} {r['step_p50_ms']:>12.2f} {rel:>13.2f}×")
        if base1:
            print(f"\n  纯 decode 单步从 {base1:.2f} ms（batch 1）增长到 "
                  f"{ok[-1]['step_p50_ms']:.2f} ms（batch {ok[-1]['batch']}）")
            print("  → 用 batch-1 的 base 去算 chunk 预算，会系统性高估可用的 prefill 余量。")
    doc = {
        "purpose": "在真引擎里测 decode 单步延迟随 batch 的变化，用于说明 chunk 预算的 base 必须按 batch 取",
        "engine": "vLLM 0.10.2",
        "method": "并发 N 条流式请求，取 SSE 每个 token 的到达时刻，算步间间隔",
        "config": {"prompt_tokens_target": args.prompt_tokens,
                   "max_tokens": args.max_tokens, "warmup_drop": args.warmup_drop},
        "rows": rows,
        "batch_penalty_vs_batch1": {
            str(r["batch"]): (round(r["step_p50_ms"] / rows[0]["step_p50_ms"], 3)
                              if rows and "error" not in rows[0] else None)
            for r in rows if "error" not in r},
        "warning": "不要把这个文件的 base 与 docs/results/gpu_profile.json 的 k 相乘去算绝对 "
                   "chunk 大小：base 与 k 都依赖模型形状与实现路径（本文件用的是 "
                   "Qwen2.5-1.5B + vLLM CUDA graph，profile 用的是 Llama-3-8B 形状 + "
                   "transformers）。可迁移的是 batch 惩罚的**相对倍数**，不是绝对值。",
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
