# Decision Tree: Which Layer to Check First

Work in the order observe → localize → fix, starting with the layer most likely to drive long-output tail latency.

## Step 0: Fix your measurement convention first

Quantiles such as p99 must use the **nearest-rank** convention (`P_q = sorted(x)[⌈q/100·N⌉ − 1]`, see `loi/scheduler/simulator.py::percentile`). Indexing with `int(N*0.99)` returns the maximum at small sample sizes, which turns P99 into "the single slowest run" and points optimization in the wrong direction.

Reproduce every effect and number locally:

```bash
python scripts/run_all_experiments.py && python scripts/render_results_md.py
```

## Fast Localization Flow

```text
Slow long-output / high tail latency
├─ 1. Is a single request slow, or only under concurrency?
│     ├─ Single-request slow ──→ check 03 kernel degradation (is the long context still on the fast kernel)
│     │                          + 02 prefill/decode split (is decode cadence unstable)
│     └─ Slow under concurrency ──→ check 01 scheduling (do long requests block short ones)
│                                   + 05 KV (frequent swap / OOM eviction)
│
├─ 2. Quality degrades in the second half (repetition / drift)?
│     └─→ check 04 quality monitor (quality_monitor) + whether early truncation is enabled
│
├─ 3. Memory pressure or OOM at a regular cadence?
│     └─→ check 05 KV lifecycle (budget watermarks / three-tier cache / paged reclamation)
│
└─ 4. Decode step latency jitters?
      └─→ check 02 prefill/decode decoupling (chunked prefill / disaggregated deployment)
```

## Primary Fix per Layer

| Symptom | First action | Layer | Measured reference |
|---|---|---|---|
| Short requests slowed by long ones (high P99) | Enable v2/v4 long-output-aware scheduling | `loi/scheduler/` | Short P99 209.9s → 102.4s (−51.2%) |
| Long requests never get served (suspected starvation) | Enable v3 aging + enforced admission | `loi/scheduler/` | v2 long requests 0/2 complete → v3 2/2 |
| Unstable decode cadence | Tune chunked prefill + consider disaggregated deployment | `loi/prefill_decode/` | Over-budget steps 64.9% → 0% |
| Long-sequence throughput collapse | Verify the kernel selection, then force flash_attn_varlen | `loi/kernel/` | Threshold 4096; the detector reports from 2× baseline |
| Repetition / drift late in a long generation | Enable the quality monitor + early truncation | `loi/taskflow/` | repeat_ratio ≥ 0.25 flags degradation |
| KV memory pressure / frequent eviction | Set KV budget watermarks + three-tier cache offload | `loi/kv/` | 32 concurrent 8K = 32 GiB KV |

## Recommended Rollout Order

1. Start with **01 scheduling v2/v4** (the most direct gain, the smallest change)
   — but decide first whether a 53% rise in long-request P99 is acceptable for your workload; if not, start with v3.
2. Then add **02 chunked prefill / disaggregated deployment** (steadier decode cadence)
3. In parallel, add **04 quality monitoring + 05 KV budget** (avoids wasted compute and memory pressure)
4. Finally, add the **03 kernel selector** (keeps long-context kernel selection on the fast path)

## Trade-offs: These Optimizations Pull Against Each Other

| Action | What you gain | What it costs |
|---|---|---|
| Long-output-aware ordering (v2) | Short-request P99 −51.2% | Long-request P99 +53.1%, and long requests can starve |
| Aging + enforced admission (v3) | Bounded long-request completion | Short-request P99 moves from 102.4s back to 189.4s |
| Dynamic rebalancing (v4) | Short-request P99 161.4s | Long-request P99 265.3s |
| Smaller chunk size | Faster decode steps | Higher prefill overhead (×1.8 at chunk=32) |
| Tighter KV budget | Memory safety | More swap-out/recompute (1481/12000 steps over budget at a budget of 700) |

Decide which end of the distribution your workload cares about, then pick the operating point from this table instead of enabling everything.
