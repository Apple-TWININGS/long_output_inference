"""
experiments/measure_overlap_streams.py — 用双 CUDA 流测"prefill 与 decode 重叠"时的 decode 单步延迟。

为什么要这个：`profile_real_gpu.py` 把 decode 与 chunked prefill **串行**放在一步里，
测出 3.41× —— 那是**上界**（最坏情况）。真实 serving 引擎会让两者部分重叠
（prefill 是计算密集、decode 是访存密集，硬件上可以并行）。
本脚本用两条 CUDA 流让它们在 GPU 上**真正并发**，得到**下界**（最好情况）。

于是真实引擎的惩罚就落在 [本脚本的下界, 3.41× 的上界] 之间。
要拿到精确值仍需在目标引擎（vLLM/SGLang）里实测，
但有了上下界就已经能判断"分离部署值不值得做"。

关键实现细节：计时必须用**默认流上的 cuda event**，
不能用 `torch.cuda.synchronize()`——后者会连 prefill 那条流一起等，
测出来的就又是串行时间了。

用法：
    python measure_overlap_streams.py --out ../../../docs/results/overlap_streams.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

# 允许直接按路径运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from loi.prefill_decode.experiments.profile_real_gpu import (  # noqa: E402
    LLAMA3_8B, build_model, pct,
)


@torch.no_grad()
def measure(decoder, batch: int, ctx: int, steps: int,
            chunk: int = 512, concurrent_prefills: int = 1) -> dict:
    """在 prefill 于另一条流上并发执行的同时，测 decode 单步延迟。"""
    ids = torch.randint(0, 1000, (batch, ctx), device="cuda")
    pkv = decoder(input_ids=ids, use_cache=True).past_key_values
    del ids
    torch.cuda.empty_cache()

    tok = torch.randint(0, 1000, (batch, 1), device="cuda")
    pre_ids = torch.randint(0, 1000, (1, chunk), device="cuda")

    # warmup（两条流都走一遍，避免首次分配抖动）
    for _ in range(5):
        pkv = decoder(input_ids=tok, past_key_values=pkv, use_cache=True).past_key_values
    for _ in range(2):
        decoder(input_ids=pre_ids, use_cache=True)
    torch.cuda.synchronize()

    side = torch.cuda.Stream()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # 先把并发 prefill 丢到侧流上（不 sync，让它和 decode 抢 GPU）
    side_prefills = []
    with torch.cuda.stream(side):
        for _ in range(concurrent_prefills):
            side_prefills.append(decoder(input_ids=pre_ids, use_cache=True))
    side_start = time.perf_counter()

    per_step = []
    for _ in range(steps):
        start.record()                      # 默认流上的事件：只计 decode 自己
        out = decoder(input_ids=tok, past_key_values=pkv, use_cache=True)
        end.record()
        end.synchronize()                   # 只等默认流
        per_step.append(start.elapsed_time(end))
        pkv = out.past_key_values
        del out

    torch.cuda.synchronize()                # 最后统一收尾
    overlap_window_ms = (time.perf_counter() - side_start) * 1000.0

    del pkv, tok, pre_ids, side_prefills
    torch.cuda.empty_cache()
    return {
        "batch": batch, "context": ctx, "steps": steps,
        "concurrent_chunk_tokens": chunk,
        "concurrent_prefills": concurrent_prefills,
        "p50_ms": round(pct(per_step, 50), 3),
        "p95_ms": round(pct(per_step, 95), 3),
        "p99_ms": round(pct(per_step, 99), 3),
        "mean_ms": round(statistics.fmean(per_step), 3),
        "max_ms": round(max(per_step), 3),
        "side_stream_wall_ms": round(overlap_window_ms, 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="overlap_streams.json")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("没有 GPU", file=sys.stderr)
        return 2

    props = torch.cuda.get_device_properties(0)
    print(f"设备: {props.name} ({props.total_memory / 1024 ** 3:.1f} GiB)")
    print("构建 Llama-3-8B 形状模型（随机权重，fp16）...")
    t0 = time.time()
    model = build_model("sdpa")
    print(f"  参数量 {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B，"
          f"{time.time() - t0:.0f}s")

    # 基线：纯 decode
    print("\n[A] 纯 decode（ctx=2048, batch=1）...")
    base = measure(model, 1, 2048, args.steps, chunk=args.chunk,
                   concurrent_prefills=0)
    print(f"    P50={base['p50_ms']:.2f}ms P99={base['p99_ms']:.2f}ms")

    # 并发 prefill
    print(f"\n[B] decode 期间在另一条流上跑 {args.chunk}-token prefill ...")
    ov = measure(model, 1, 2048, args.steps, chunk=args.chunk,
                 concurrent_prefills=1)
    print(f"    P50={ov['p50_ms']:.2f}ms P99={ov['p99_ms']:.2f}ms")

    ratio = ov["p50_ms"] / base["p50_ms"]
    out = {
        "env": {"gpu": props.name, "torch": torch.__version__,
                "cuda": torch.version.cuda, "python": sys.version.split()[0]},
        "model_shape": LLAMA3_8B,
        "pure_decode": base,
        "overlapped_streams": ov,
        "ratios": {"overlapped_vs_pure_p50": round(ratio, 3)},
        "note": ("本脚本让 prefill 在独立 CUDA 流上与 decode 真正并发 → 惩罚的**下界**；"
                 "profile_real_gpu.py 的串行测量 3.41× 是**上界**。"),
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n=== 结论 ===")
    print(f"  双流重叠时 decode P50 = 纯 decode 的 {ratio:.2f}×"
          f"（串行上界为 3.41×）")
    print(f"  即：真实引擎的交织惩罚落在 [{ratio:.2f}×, 3.41×] 之间")
    print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
