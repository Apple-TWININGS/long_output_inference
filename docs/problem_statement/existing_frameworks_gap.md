# Where Existing Frameworks Fall Short

## vLLM

- ✅ PagedAttention, efficient KV memory management, continuous batching
- ⚠️ The default scheduler is FCFS plus short-request-priority variants; it has **no notion of estimated remaining output length**
- ⚠️ Chunked prefill is supported but the chunk size has to be tuned by hand, with no automatic tuning aimed at long-decode workloads
- ⚠️ Prefill and decode interleave in the same process by default, so prefill jitters decode pacing when outputs are long

## SGLang

- ✅ RadixAttention prefix reuse, efficient scheduling
- ⚠️ Also optimized primarily for throughput; dedicated strategies for **tail latency / long-tail blocking** are limited
- ⚠️ Disaggregated prefill/decode has to be deployed by hand, with no out-of-the-box tuning for long outputs

## TensorRT-LLM

- ✅ High-performance kernels, inflight batching support
- ⚠️ Complex configuration: the KV strategy and chunked-prefill parameters for long-output workloads require extensive manual tuning
- ⚠️ No native support at the **task-flow** level (outline → continuation, resumable continuation)

## Shared gaps (what this repo fills)

| Gap | Implementation in this repo | Measured evidence |
|---|---|---|
| 1. **Long-output-aware scheduling**: estimate remaining length, order by KV footprint cost, dynamically regroup batches | `loi/scheduler/` (v2 ordering + v3 aging + v4 dynamic degradation) | short-request P99 **209.9s → 102.4s (−51.2%)**; long-request P99 +53.1% |
| 2. **Prefill/decode decoupling**: run prefill as a background task so it does not disturb steady decode pacing | `loi/prefill_decode/` (automatic chunk tuning + disaggregated deployment comparison) | total decode time **−42.9%**, steps over the per-step budget **64.9% → 0%** |
| 3. **KV lifecycle management**: GPU→CPU→disk three tiers, paged reclamation, per-request budget watermarks | `loi/kv/` (three-tier cache + watermarks + swap/DSA eviction + KV footprint formula) | 97.8% GPU hit rate in the three-tier cache; 32 concurrent 8K = **32 GiB** of KV |
| 4. **Long task-flow management**: split one 8K generation into "outline + segmented continuation + quality monitoring" | `loi/taskflow/` (outline, resumable continuation, length prediction, quality monitoring) | end-to-end 7534 tokens / 5 checkpoints / repeat_score 0.212 on normal text |
| 5. **Long-context kernel fallback**: keep long sequences from dropping back to naive attention | `loi/kernel/` (threshold unified to 4096 + degradation detection) | `seq_len > 4096 → flash_attn_varlen`; detection blind spot: degradation within 2× goes unreported |

These are not algorithmic research contributions but **the engineering adaptations that
long-output workloads require**.

It is worth stressing that **these five concerns pull against one another**. Tightening
short-request tail latency costs long requests (v2); preventing starvation pulls
short-request tail latency back up (v3); saving KV means more swapping in and out.
So what this repo offers is **a set of measurable trade-off points**, not a single
"optimal configuration":

```bash
python scripts/run_all_experiments.py && python scripts/render_results_md.py
# → docs/results/summary.md: the gain and the cost of every policy tier, side by side
```
