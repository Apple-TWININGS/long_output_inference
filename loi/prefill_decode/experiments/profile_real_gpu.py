"""
experiments/profile_real_gpu.py — 在真实 GPU 上标定仓库里那几个"假设常数"。

背景：仓库的调度/KV 模拟依赖几个**假设值**（README 里已显式标注）：
  - virtual_clock 的 1 step = 20 ms
  - compare_disaggregated 的交织 28±8ms / 分离 16±2ms
  - chunked_prefill_tuner 的 base_decode_ms=12、k=0.004
  - fallback_detector 的 baseline_ms@4K=8.0、退化倍数 4×

本脚本用**随机权重**的 Llama-3-8B 形状模型在真实 GPU 上测这些量。
为什么随机权重就够：decode 单步是**访存瓶颈**（每步要把全部权重和 KV 读一遍），
耗时由形状（层数/头数/head_dim/dtype）与 batch/上下文长度决定，
与权重数值无关。所以不需要下载几十 GB 的权重。

测量项：
  A. prefill(2048) 耗时
  B. 纯 decode 单步延迟分布（batch 1/8/32）
  C. 长上下文下的 decode 单步延迟（ctx 8192）
  D. decode 与 chunked prefill 交织时的单步延迟（复现"节奏被打断"）
  E. 不同 attention 实现（sdpa vs eager）的差距（校准 kernel 退化检测）

用法（需要 GPU + torch + transformers）：
    cd loi/prefill_decode/experiments
    python profile_real_gpu.py --out ../../../docs/results/gpu_profile.json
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

# 兼容 transformers v4 / v5 的导入路径
try:
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:                                   # pragma: no cover
    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

# Llama-3-8B 的形状（GQA：8 个 KV head）
LLAMA3_8B = dict(
    vocab_size=128256,
    hidden_size=4096,
    intermediate_size=14336,
    num_hidden_layers=32,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    max_position_embeddings=16384,
    rope_theta=500000.0,
    rms_norm_eps=1e-5,
)


def pct(values, q):
    """最近秩百分位（与 loi/scheduler/simulator.py::percentile 同一口径）。"""
    if not values:
        return 0.0
    s = sorted(values)
    k = math.ceil(q / 100.0 * len(s)) - 1
    return s[max(0, min(len(s) - 1, k))]


def build_model(attn_impl: str, dtype=torch.float16):
    cfg = LlamaConfig(**LLAMA3_8B, attn_implementation=attn_impl)
    model = LlamaForCausalLM(cfg).eval().to("cuda", dtype=dtype)
    return model


def timed(fn, warmup=2, repeat=5):
    """返回 fn 的耗时（毫秒）列表。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


@torch.no_grad()
def measure_prefill(model, batch: int, seq: int) -> float:
    ids = torch.randint(0, 1000, (batch, seq), device="cuda")
    times = timed(lambda: model(input_ids=ids, use_cache=True), warmup=2, repeat=5)
    del ids
    torch.cuda.empty_cache()
    return pct(times, 50)


@torch.no_grad()
def measure_decode(model, batch: int, ctx: int, steps: int,
                   chunk_prefill_tokens: int = 0) -> dict:
    """
    先 prefill 到 ctx 长度，再逐步 decode 并记录每步耗时。
    chunk_prefill_tokens>0 时，每步额外插入一次该长度的 prefill（模拟交织）。
    """
    ctx = max(2, ctx)
    ids = torch.randint(0, 1000, (batch, ctx), device="cuda")
    out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    del out, ids
    torch.cuda.empty_cache()

    next_tok = torch.randint(0, 1000, (batch, 1), device="cuda")
    per_step = []

    # 交织用的 prefill 输入（另一条"请求"）
    if chunk_prefill_tokens > 0:
        pre_ids = torch.randint(0, 1000, (1, chunk_prefill_tokens), device="cuda")

    # warmup（也顺便让显存池稳定）
    for _ in range(5):
        o = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
        pkv = o.past_key_values
    torch.cuda.synchronize()

    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
        if chunk_prefill_tokens > 0:
            # 同一 GPU 上插入大块 prefill：decode 的节奏在这里被打断
            _ = model(input_ids=pre_ids, use_cache=True)
        torch.cuda.synchronize()
        per_step.append((time.perf_counter() - t0) * 1000.0)
        pkv = o.past_key_values
        del o

    del pkv, next_tok
    if chunk_prefill_tokens > 0:
        del pre_ids
    torch.cuda.empty_cache()

    return {
        "batch": batch,
        "context": ctx,
        "steps": steps,
        "chunk_prefill_tokens": chunk_prefill_tokens,
        "p50_ms": round(pct(per_step, 50), 3),
        "p95_ms": round(pct(per_step, 95), 3),
        "p99_ms": round(pct(per_step, 99), 3),
        "mean_ms": round(statistics.fmean(per_step), 3),
        "sd_ms": round(statistics.stdev(per_step), 3) if len(per_step) > 1 else 0.0,
        "max_ms": round(max(per_step), 3),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gpu_profile.json")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--skip-eager", action="store_true")
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("没有可用 GPU，退出", file=sys.stderr)
        return 2

    props = torch.cuda.get_device_properties(0)
    env = {
        "gpu": props.name,
        "gpu_mem_gib": round(props.total_memory / 1024 ** 3, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version.split()[0],
    }
    print(f"设备: {env['gpu']} ({env['gpu_mem_gib']} GiB), torch {env['torch']}, "
          f"cuda {env['cuda']}")
    print("构建 Llama-3-8B 形状模型（随机权重，fp16）...")
    t0 = time.time()
    model = build_model("sdpa")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量 {n_params / 1e9:.2f}B，构建耗时 {time.time() - t0:.1f}s，"
          f"显存占用 {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GiB")

    result = {"env": env, "model_shape": LLAMA3_8B, "params": n_params,
              "measurements": {}}

    # A. prefill
    pf = measure_prefill(model, 1, 2048)
    result["measurements"]["prefill_2048_ms"] = round(pf, 3)
    print(f"\n[A] prefill(2048 tokens, batch=1) = {pf:.1f} ms")

    # B. 纯 decode，不同 batch
    pure = {}
    for b in (1, 8, 32):
        r = measure_decode(model, b, 2048, args.steps)
        pure[f"batch{b}"] = r
        print(f"[B] decode ctx=2048 batch={b:2d}: P50={r['p50_ms']:.2f}ms "
              f"P99={r['p99_ms']:.2f}ms sd={r['sd_ms']:.2f}")
    result["measurements"]["decode_pure"] = pure

    # C. 长上下文
    long_ctx = measure_decode(model, 1, 8192, args.steps)
    result["measurements"]["decode_ctx8192_batch1"] = long_ctx
    print(f"[C] decode ctx=8192 batch=1: P50={long_ctx['p50_ms']:.2f}ms "
          f"P99={long_ctx['p99_ms']:.2f}ms（对比 ctx=2048 的 "
          f"{pure['batch1']['p50_ms']:.2f}ms）")

    # D. 交织 chunked prefill
    inter = measure_decode(model, 1, 2048, args.steps,
                           chunk_prefill_tokens=args.chunk)
    result["measurements"]["decode_interleaved"] = inter
    base = pure["batch1"]["p50_ms"]
    print(f"[D] decode ctx=2048 batch=1 + 每步插入 {args.chunk}-token prefill: "
          f"P50={inter['p50_ms']:.2f}ms P99={inter['p99_ms']:.2f}ms "
          f"（纯 decode 的 {inter['p50_ms'] / base:.2f}×）")

    # E. attention 实现的差距（校准 kernel 退化检测）
    if not args.skip_eager:
        del model
        torch.cuda.empty_cache()
        try:
            m_eager = build_model("eager")
            eager = measure_decode(m_eager, 8, 4096, max(40, args.steps // 3))
            result["measurements"]["decode_eager_batch8"] = eager
            sdpa8 = pure["batch8"]["p50_ms"]
            print(f"[E] sdpa vs eager（batch=8, ctx=4096）: "
                  f"eager P50={eager['p50_ms']:.2f}ms "
                  f"（≈ sdpa 的 {eager['p50_ms'] / sdpa8:.2f}×）")
            del m_eager
            torch.cuda.empty_cache()
        except Exception as exc:                      # noqa: BLE001
            print(f"[E] eager 测量失败（不影响其它结果）: {exc!r}")

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
