"""
experiments/measure_interleave_vllm.py — 在真实 serving 引擎（vLLM）里测"prefill 打断 decode"的真实代价。

背景：`profile_real_gpu.py` 用 transformers 把 decode 与 chunked prefill **串行**执行，
测到 3.41× —— 那是**上界**。真实引擎会让两者部分重叠，到底是多少必须实测。

做法：不碰 vLLM 的内部引擎 API（版本间变动大），而是起一个 OpenAI 兼容服务，
用流式响应测**每个 token 的到达间隔**（inter-token latency, ITL）——
它就是客户端视角的 decode 单步延迟。

三个相位：
  A. 纯 decode：单请求，测 ITL 基线
  B. 交织：同一个请求 + 期间并发打进来若干"长 prompt、短输出"的请求，
     这些请求会触发 prefill，看 ITL 被抬高多少
  C. 并发 decode：同时跑 N 个长输出请求，看 batch 化对 ITL 的影响

用法（需要先起服务）：
    vllm serve <model> --port 8000 --max-model-len 4096 --max-num-seqs 16 \
        --gpu-memory-utilization 0.4 --disable-log-requests
    python measure_interleave_vllm.py --port 8000 --out interleave.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
import urllib.request

HOST = "http://127.0.0.1"


def pct(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = math.ceil(q / 100.0 * len(s)) - 1
    return s[max(0, min(len(s) - 1, k))]


def wait_ready(port: int, timeout: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"{HOST}:{port}/health", timeout=3) as r:
                if r.status == 200:
                    print(f"服务就绪（等待 {time.time() - t0:.0f}s）")
                    return
        except Exception:                             # noqa: BLE001
            time.sleep(3)
    raise SystemExit("等待 vLLM 服务超时")


def served_model_name(port: int) -> str:
    """从 /v1/models 取服务实际加载的模型名，避免手填错。"""
    try:
        with urllib.request.urlopen(f"{HOST}:{port}/v1/models", timeout=10) as r:
            data = json.loads(r.read().decode())
        return data["data"][0]["id"]
    except Exception as exc:                          # noqa: BLE001
        print(f"（取模型名失败，回退到 'default': {exc!r}）", file=sys.stderr)
        return "default"


def stream_completion(port: int, prompt: str, max_tokens: int,
                      temperature: float = 0.7, model: str | None = None,
                      record: list | None = None) -> dict:
    """
    发起一次流式补全，记录每个 token 的到达时刻。
    返回 {"itl_ms": [...], "ttft_ms": float, "n_tokens": int, "text": str}
    """
    body = {
        "model": model or "default",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        # 打开 usage，才能知道这次 prefill 到底有多少 token
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"{HOST}:{port}/v1/completions", data=data,
                                 headers={"Content-Type": "application/json"})

    times, text = [], []
    usage = {}
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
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
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                piece = ch.get("text", "")
                if piece:
                    times.append(time.perf_counter() - t0)
                    text.append(piece)

    itl = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    out = {"itl_ms": itl, "ttft_ms": (times[0] * 1000.0) if times else None,
           "n_tokens": len(times), "text": "".join(text),
           "prompt_tokens": usage.get("prompt_tokens"),
           "completion_tokens": usage.get("completion_tokens")}
    if record is not None:
        record.append(out)
    return out


def summarize(phase: str, samples: list[list[float]]) -> dict:
    flat = [v for s in samples for v in s]
    return {
        "phase": phase,
        "requests": len(samples),
        "tokens": len(flat),
        "itl_p50_ms": round(pct(flat, 50), 3),
        "itl_p95_ms": round(pct(flat, 95), 3),
        "itl_p99_ms": round(pct(flat, 99), 3),
        "itl_sd_ms": round(statistics.stdev(flat), 3) if len(flat) > 1 else 0.0,
        "itl_max_ms": round(max(flat), 3) if flat else 0.0,
    }


def make_prompt(n_words: int) -> str:
    """造一个长度可控的 prompt（按词重复，保证长度可预期）。"""
    base = ("深海潜艇在冰层下缓慢下潜，声呐回波勾勒出未知海沟的轮廓。"
            "船员们记录着洋流与盐雾的变化，坐标在屏幕上逐渐清晰。")
    return (base * (n_words // 10 + 1))[:n_words * 2] + "\n\n请续写这一段，要求细节丰富、不断重复。"


def make_interferer_prompt(chars: int) -> str:
    """
    干扰请求的 prompt：用**真实文本**重复，而不是一堆 'x'。
    原因：连续相同字符会被 BPE 压成很少的 token，"prompt 很大"是假象——
    实测时必须以服务返回的 usage.prompt_tokens 为准。
    """
    base = ("在一座被风暴围困的灯塔里，守塔人记录着每一次潮汐与灯影的变化。"
            "海面上传来断续的汽笛声，像是有人在雾里寻找归途。")
    return (base * (chars // len(base) + 1))[:chars]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default="interleave_vllm.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--interferers", type=int, default=4)
    ap.add_argument("--interferer-prompt-chars", type=int, default=4000)
    ap.add_argument("--concurrent", type=int, default=8)
    args = ap.parse_args(argv)

    wait_ready(args.port)
    if not args.model:
        args.model = served_model_name(args.port)
    print(f"服务模型: {args.model}")

    # ---------- A. 纯 decode ----------
    print("\n[A] 纯 decode 基线 ...")
    a = stream_completion(args.port, make_prompt(60), args.decode_tokens,
                          model=args.model)
    A = summarize("A_pure_decode", [a["itl_ms"]])
    print(f"    TTFT={a['ttft_ms']:.1f}ms  n={a['n_tokens']}  "
          f"ITL P50={A['itl_p50_ms']:.2f}ms P99={A['itl_p99_ms']:.2f}ms")

    # ---------- B. 交织：期间打进 prefill 请求 ----------
    print(f"\n[B] 交织：decode 期间并发 {args.interferers} 个长 prompt 请求 ...")
    holder: list = []
    th = threading.Thread(
        target=stream_completion,
        args=(args.port, make_prompt(60), args.decode_tokens),
        kwargs={"model": args.model, "record": holder},
    )
    th.start()
    time.sleep(0.6)                                   # 让 decode 先稳定跑一会儿
    iters = []
    interferer_log: list = []
    for _ in range(args.interferers):
        it = threading.Thread(
            target=stream_completion,
            args=(args.port, make_interferer_prompt(args.interferer_prompt_chars), 8),
            kwargs={"model": args.model, "record": interferer_log},
        )
        it.start()
        iters.append(it)
    for it in iters:
        it.join()
    th.join()
    b = holder[0]
    B = summarize("B_interleaved", [b["itl_ms"]])
    B["interferer_prompt_tokens"] = [x.get("prompt_tokens") for x in interferer_log]
    print(f"    TTFT={b['ttft_ms']:.1f}ms  n={b['n_tokens']}  "
          f"ITL P50={B['itl_p50_ms']:.2f}ms P99={B['itl_p99_ms']:.2f}ms")
    print(f"    干扰请求的 prompt token 数: {B['interferer_prompt_tokens']}")

    # ---------- C. 并发 decode ----------
    print(f"\n[C] {args.concurrent} 路并发 decode ...")
    holders: list = []
    ths = []
    for _ in range(args.concurrent):
        t = threading.Thread(
            target=stream_completion,
            args=(args.port, make_prompt(60), args.decode_tokens),
            kwargs={"model": args.model, "record": holders},
        )
        t.start()
        ths.append(t)
    for t in ths:
        t.join()
    C = summarize("C_concurrent_decode", [h["itl_ms"] for h in holders])
    print(f"    ITL P50={C['itl_p50_ms']:.2f}ms P99={C['itl_p99_ms']:.2f}ms")

    base = A["itl_p50_ms"]
    out = {
        "phases": [A, B, C],
        "params": vars(args),
        "ratios": {
            "interleaved_vs_pure_p50": round(B["itl_p50_ms"] / base, 3),
            "interleaved_vs_pure_p99": round(B["itl_p99_ms"] / A["itl_p99_ms"], 3),
            "concurrent8_vs_pure_p50": round(C["itl_p50_ms"] / base, 3),
        },
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n=== 结论（{args.model or 'default'}）===")
    print(f"  交织/纯 decode（P50）= {out['ratios']['interleaved_vs_pure_p50']}×")
    print(f"  交织/纯 decode（P99）= {out['ratios']['interleaved_vs_pure_p99']}×")
    print(f"  {args.concurrent} 路并发/单路（P50）= "
          f"{out['ratios']['concurrent8_vs_pure_p50']}×")
    print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
