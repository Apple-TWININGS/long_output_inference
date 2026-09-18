# Typical Load Profile: 2048 in / 8192 out

## Target scenario

| Dimension | Value |
|---|---|
| Average input length | 2048 tokens |
| Output requirement | 8192 tokens (novel / long-form) |
| Concurrent requests | 8–32 (typical online serving) |
| Model | 7B–70B class decoder-only |

## Latency breakdown (single request)

```text
prefill:  ~ 2048 tokens  → one large matmul, comparatively short
decode:   ~ 8192 per-token steps → each step is a small matmul + attention
          cumulative latency = Σ_{i=1..8192} t_decode(i)
```

**Key insight**: the decode steps dominate. Anything that makes decode pacing uneven
(prefill preemption, long requests inside the batch, KV swap-in/swap-out) gets
multiplied by a factor of 8192.

Measured (`loi/prefill_decode/experiments/compare_disaggregated.py`; the per-step latency
distribution is a modeled assumption and can be swapped for a real profile):

| Deployment | decode share | prefill share | total decode time | steps over the 25 ms per-step budget |
|---|---:|---:|---:|---:|
| Co-located, interleaved | 99.9% | 0.1% | 229.6 s | 64.9% |
| Disaggregated | 99.8% | 0.2% | 131.1 s | 0.0% |

Even if prefill were entirely free, total latency would drop by only 0.1%.
**Optimization has to land on the 8192 decode steps.**

## Resource footprint

A single request's KV cache footprint is fixed by model shape:

```text
bytes_per_token = 2 × L × H_kv × d × bytes(dtype)
kv_bytes(seq)   = bytes_per_token × seq
max_concurrency = ⌊GPU_bytes × utilization / kv_bytes(seq)⌋     # utilization defaults to 0.9
```

Here `L` = number of layers, `H_kv` = **KV head count** (substantially smaller than the
attention head count under GQA/MQA), `d` = head_dim, and the factor 2 accounts for one
copy of K and one of V.
The implementation lives in `loi/kv/kv_math.py`, and you can recompute with
`python -m loi.kv.experiments.kv_capacity_scan`.

At an 8K sequence length (single 80 GB GPU, 90% utilization):

| Model | L | H_kv | KV/token | Total at 8K | Concurrency ceiling |
|---|---:|---:|---:|---:|---:|
| llama3-8b (GQA) | 32 | 8 | 128 KiB | 1.0 GiB | 72 |
| llama2-7b (MHA) | 32 | 32 | 512 KiB | 4.0 GiB | 18 |
| llama3-70b (GQA) | 80 | 8 | 320 KiB | 2.5 GiB | 28 |
| llama2-70b (MHA) | 80 | 64 | 2560 KiB | 20.0 GiB | 3 |

Key points:

- **GQA is worth a 4× difference** within the same "7B/8B class": 4.0 GiB for an 8K
  context on MHA versus 1.0 GiB on GQA. The `H_kv` (KV head count) factor is what makes
  GQA matter — an 8B model with 8 KV heads costs 1.0 GiB at 8K context, while the same
  size without GQA costs 4.0 GiB.
- **32 concurrent long requests = 32 GiB of KV** (llama3-8b), which already exceeds the
  usable memory on many single GPUs → paging, offloading, and reuse become mandatory,
  which is why the 05 layer exists.
- Long requests live a long time: at 20 ms/step, a request producing 8192 tokens runs for
  roughly **164 seconds**, holding its scheduling slot the entire time.

## Why the default scheduling policy is a poor fit

Default continuous batching (FCFS + squeezing new requests into gaps) under this load:

- Earlier 8K requests occupy the batch and force short requests to wait → throughput looks
  high while P99 explodes.
  Measured: short-request P99 = **209.9 s** (v1 FCFS); switching to v2 long-output-aware
  brings it down to **102.4 s (−51.2%)**.
- Large prefill computations interleave with decode → per-step decode latency jitters
  (measured: 64.9% of steps exceed the 25 ms budget).
- No notion of a KV budget → long requests crowd each other out and trigger frequent
  evictions (measured: with the budget squeezed to 700 blocks, the runtime KV peak reaches
  788, and 1481/12000 steps run over budget).

All of the numbers above come from `python scripts/run_all_experiments.py`; see
`docs/results/summary.md` for the complete tables.
