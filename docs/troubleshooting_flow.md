# Troubleshooting Flow

Start by running the full experiment suite once to establish the baseline numbers — every
threshold below is relative to it:

```bash
python scripts/run_all_experiments.py && python scripts/render_results_md.py
python -m pytest        # 39 regression tests, confirming the environment matches the baseline
```

## Common Symptoms and Actions

### A. Tail latency (P99) rises sharply
1. Run `python -m loi.scheduler.benchmarks.benchmark_tail_latency` to compare v1–v4
2. If v2/v4 clearly beat v1 (measured: short-request P99 209.9s → 102.4s) → enable
   long-output-aware scheduling
3. Check whether 8K requests are monopolizing a batch → `python -m loi.scheduler.tests.test_long_tail`
4. **Check long-request P99 as well**: v2 raises long-request P99 from 163.8s to 250.9s.
   If long requests carry an SLA, go straight to v3 (aging + forced admission).

### B. Jitter in per-step decode latency
1. Run `python -m loi.prefill_decode.experiments.compare_disaggregated`
   Measured: 64.9% of steps exceed the 25ms budget when interleaved, 0% after disaggregation
2. Tune the chunk size: `python -m loi.prefill_decode.experiments.tune_chunk_size`
   — note that `feasible=False` means even the smallest chunk misses the target. In that case,
   relax the target or change the architecture rather than adopting a chunk size that cannot
   meet it.
3. Consider a disaggregated prefill/decode deployment (`06/run_with_trt_llm.py`)

### C. Throughput collapses on long sequences (suspected kernel degradation)
1. Run `python -m loi.kernel.experiments.kernel_degradation_scan`
2. Check the backend reported by `kernel_inspector.detect()`
3. If needed, `fixes/force_flash_attn_patch.apply(force_varlen=True)`
4. **Known limitation**: degradation detection fires on `observed > baseline × ratio`
   (default ratio=2), so **degradation within 2x is not reported**. Lower `ratio_threshold`
   for more sensitivity, at the cost of alerts triggered by ordinary jitter.

### D. Repetition or drift in the second half of a generation
1. Enable `loi/taskflow/quality_monitor.py`
   (criteria: 4-gram repeat rate ≥ 0.25, or ≤2 distinct values within 16 consecutive tokens)
2. On degradation, truncate the generation early and trigger a regeneration
   (checkpoint continuation)
3. Sanity check: the reference repeat_score for normal text is **0.212** (measured on the
   end-to-end pipeline). If your workload's text normally sits near 0.25, recalibrate the
   threshold against that workload
   (`python -m loi.taskflow.tests.test_task_flow`)

### E. Memory pressure / OOM
1. Size the requirement first: `python -m loi.kv.experiments.kv_capacity_scan`
   (measured: llama3-8b with an 8K request = 1.0 GiB, 32 concurrent requests = 32 GiB)
2. Set the budget watermarks in `loi/kv/budget_enforcer.py` (≥85% triggers swap,
   ≥100% triggers abort)
3. Enable the GPU→CPU→disk three-tier cache in `hierarchical_cache.py`
   (measured: GPU serves 97.8% of hits, 74 blocks swapped out to CPU, 0 misses)
4. Run `block_recycling.defrag()` periodically to reduce fragmentation — it returns an
   `{old bid: new bid}` mapping, and **callers must update their own block tables accordingly**

### F. Requests that "vanish mid-flight" (no result, no error)
A request dropped from the waiting queue on KV admission failure is visible to neither the
result path nor the error path. The scheduler's `has_work` covers waiting/running/low_priority,
so the driver loop does not exit early, and every incomplete request is counted in
`unfinished`. Regression test:

```bash
python -m loi.scheduler.tests.test_no_request_loss
```
