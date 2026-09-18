# Production Launch Checklist

## Before Launch

- [ ] Run `python scripts/run_all_experiments.py` and confirm all 6 experiments pass
- [ ] Run `python -m pytest` (all 39 regression tests green)
- [ ] Confirm the scheduler choice matches your SLA — **this is the most common pitfall**:
      v2 cuts short-request P99 by 51.2%, but raises long-request P99 by 53.1% and can starve
      long requests. If long requests carry an SLA, you must use v3. Verify which request class
      gets sacrificed under your workload with `scripts/simulate_long_tail.sh` or
      `python -m loi.scheduler.tests.test_starvation`
- [ ] Validate P99 against real traffic, and record **both** the long-request and the
      short-request P99
- [ ] Confirm the percentile definition is nearest-rank (`⌈q/100·N⌉−1`), not `int(N*0.99)`
- [ ] Confirm the chunked prefill chunk size is tuned to the target decode latency (layer 02),
      and that the `feasible` flag returned by `tune()` is True
- [ ] Confirm long-context kernel selection is correct (`kernel_inspector` + `test_kernel_path.py`),
      and be aware that degradation within 2x is not detected
- [ ] Recompute KV requirements and the concurrency ceiling with `kv_math`
      (`python -m loi.kv.experiments.kv_capacity_scan`)
- [ ] Confirm KV budget watermarks are set sensibly (layer 05 `BudgetEnforcer`:
      swap ≥0.85 / abort ≥1.0)
- [ ] Confirm quality-monitoring thresholds fit your workload (`QualityMonitor`
      repeat_threshold / stuck_run); reference baseline: normal text repeat_score ≈ 0.212

## At Launch

- [ ] Deploy the monitoring collectors from `scripts/deploy_monitoring.sh`
- [ ] Enable `profiler/trace_cpu_blocking.py` to watch decode pacing
      (`summary()` reports step P50/P99 and blocked_ratio)
- [ ] Roll out the end-to-end pipeline behind small canary traffic first
      (`06/end_to_end_novel_generation.py`)

## After Launch

- [ ] Watch the tail-latency curve and compare P50/P99 before and after launch
      (**long and short requests separately**)
- [ ] Watch KV cache hit rate and swap frequency (layer 05 stats:
      hits/misses/hit_rate/dropped_mb)
- [ ] Watch `kv_over_budget_steps`: admission-time sizing is only a starting point, since KV
      grows as generation proceeds (measured: with a 700-block budget, runtime peak 788,
      1481/12000 steps over budget)
- [ ] Watch long-generation quality alerts (layer 04 QualityMonitor)
- [ ] Watch request completion rate and the `unfinished` count — any request that produces
      neither a result nor an error lands here
- [ ] Periodically rerun the experiments and diff the output of `render_results_md.py`
      against `docs/results/summary.md` to catch configuration regressions
