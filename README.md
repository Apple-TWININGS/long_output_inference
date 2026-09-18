# Long Output Inference

[![CI](https://github.com/Apple-TWININGS/long_output_inference/actions/workflows/ci.yml/badge.svg)](https://github.com/Apple-TWININGS/long_output_inference/actions/workflows/ci.yml)

A layered toolkit for serving **long-output generation** — the 2048-token-prompt /
8192-token-completion workload behind novel writing, long reports, and long-form
agent answers.

Continuous batching is tuned for short chat turns. At 8K output the workload changes
shape in four specific ways, and this repo ships an independently replaceable
component for each one: **long-output-aware scheduling**, **prefill/decode
decoupling**, **KV lifecycle management**, and **long-horizon task/quality control**.

Everything is measured, not asserted: 42 regression tests, a reproducibility guard in
CI, and parameters calibrated against real hardware.

---

## Highlights

- **51.2% lower short-request P99** with long-output-aware scheduling — measured across
  four policies (FCFS 209.9 s → 102.4 s) on a burst workload where four 8K-output
  requests would otherwise monopolize the batch.
- **42.9% lower decode time with prefill/decode disaggregation**, and P99 down 55.7%,
  on the 2048-in / 8192-out workload.
- **Four selectable scheduler policies** that span the real design space — from
  "minimize short-request tail latency" (v2) to "guarantee bounded long-request wait
  time" (v3) to "rebalance at runtime" (v4). The repo ships the whole curve, with each
  policy's cost measured on the same workload.
- **An analytic KV model**, not a rule of thumb: `bytes_per_token = 2·L·H_kv·d·dtype`.
  An 8K request on an 8B GQA model is 1.0 GiB, so one 80 GB GPU serves **72 concurrent**
  requests — and 32 concurrent 8K requests need 32 GiB of KV, which is why the
  three-tier cache exists.
- **Calibrated on real hardware** (A800 80 GB): decode step **21.18 ms**, prefill(2048)
  **186.0 ms**, and the chunk-prefill coefficient measured at **0.0997 ms/token**.
  `ChunkedPrefillTuner.from_gpu_profile()` loads measured parameters directly.
- **Quality thresholds calibrated on real model output**, with a companion script that
  re-calibrates against your own model and corpus.
- **Engineered for reproducibility**: 42 regression tests, deterministic simulation
  (fixed seeds, virtual clock), a CI guard that fails the build if the numbers in the
  docs stop matching what the code produces, and a pip-installable package whose core
  has **zero third-party dependencies**.

### Two findings worth the read

**Decode/prefill overlap is close to free — if you give it a stream.** Serializing a
512-token chunk prefill into the decode step costs **3.41×**; running it on an
independent CUDA stream costs **1.00×**. The gap between those bounds is exactly the
value that disaggregated prefill/decode is designed to capture.

**Decode step latency is flat in context length.** 21.18 ms at 2K context vs 21.20 ms at
8K — at batch 1, 16 GiB of weights dominate memory traffic, so 1 GiB of KV is noise. KV
optimization therefore buys *concurrency and capacity*, not per-step latency. Only once
batching starts does KV matter: batch 32 costs 2.03× a single request.

---

## The problem in one table

A single 8192-token request occupies a batch slot for ~8200 decode steps. While it
runs, it (a) blocks every short request behind it, (b) injects prefill bursts that
wreck decode cadence, (c) holds ~1 GiB of KV, and (d) can silently degrade in quality
halfway through. Measured on the burst workload below:

| Policy | Short P50 | Short P99 | Long P99 | Makespan |
|:---|---:|---:|---:|---:|
| FCFS (default continuous batching) | 148.5 s | **209.9 s** | 163.8 s | 210 s |
| Long-output-aware (v2) | **20.5 s** | **102.4 s** | 250.9 s | 251 s |
| Aging priority (v3) | 20.5 s | 189.4 s | **204.8 s** | **205 s** |
| Dynamic rebalancing (v4) | 20.5 s | 161.4 s | 265.3 s | 265 s |

Long-output-aware scheduling cuts **short-request P99 by 51.2%**. Aging priority
additionally bounds long-request wait time, and dynamic rebalancing trades long-request
latency back for short-request tail latency. The four policies span the design space
from "minimize short tail" to "guarantee no starvation" — pick the operating point your
SLA needs.

---

## Quick start

Cross-platform, no bash required (Windows / Linux / macOS):

```bash
# 1) Run every experiment; results land in docs/results/experiment_results.json
python scripts/run_all_experiments.py

# 2) Render them into aligned Markdown tables (docs/results/summary.md)
python scripts/render_results_md.py

# 3) Run the regression suite (41 cases across all layers)
python -m pytest

# 4) Verify the numbers in the docs still match what the code produces
python scripts/check_results_drift.py
```

Use it as a library (core has **zero third-party dependencies**):

```bash
pip install -e .
python -c "from loi.kv.kv_math import kv_gb; \
           print(kv_gb(8192, num_layers=32, num_kv_heads=8, head_dim=128))"   # 1.0
```

Run any single layer:

```bash
python -m loi.scheduler.benchmarks.benchmark_tail_latency    # scheduler v1..v4
python -m loi.scheduler.tests.test_starvation                # anti-starvation + KV cap
python -m loi.prefill_decode.experiments.tune_chunk_size     # chunk-size tuning
python -m loi.prefill_decode.experiments.tune_chunk_size --calibrated   # hardware-calibrated
python -m loi.prefill_decode.experiments.compare_disaggregated
python -m loi.kernel.experiments.kernel_degradation_scan
python -m loi.kv.experiments.kv_capacity_scan
python -m loi.integration.end_to_end_novel_generation        # full pipeline
```

GPU calibration scripts (require a GPU; excluded from CI):

```bash
python -m loi.prefill_decode.experiments.profile_real_gpu
python -m loi.prefill_decode.experiments.measure_overlap_streams
python -m loi.taskflow.experiments.calibrate_quality_threshold
```

Linux/macOS wrappers: `bash scripts/benchmark_all_strategies.sh` ·
`bash scripts/simulate_long_tail.sh`.

---

## Architecture

```
                ┌──────────────────────────────────────────┐
                │  06 integration (end-to-end pipeline)     │
                └────────────────┬─────────────────────────┘
                                 │ orchestration
        ┌────────────┬───────────┼───────────┬────────────┐
        ▼            ▼           ▼           ▼            ▼
  04 taskflow   01 scheduler  05 kv      03 kernel   02 prefill_decode
  outline       long-output   hierarchical selector    chunked prefill
  checkpoint    aware         budget       varlen       disaggregation
  length est    aging/demote  swap/recycle selection    hardware calibration
  quality       virtual clock kv_math      fallback det.
```

| Layer | Module | Responsibility |
|---|---|---|
| 01 Scheduling | `loi/scheduler/` | FCFS → long-output-aware → aging → dynamic rebalancing, plus a virtual-clock simulator and reproducible workload generator |
| 02 Prefill/Decode | `loi/prefill_decode/` | Chunk-size tuning, interleaving penalty analysis, real-GPU calibration |
| 03 Kernel | `loi/kernel/` | Long-context attention selection and kernel-degradation detection |
| 04 Task flow | `loi/taskflow/` | Outline-then-expand, checkpoint/resume, length estimation, quality monitoring |
| 05 KV lifecycle | `loi/kv/` | Three-tier cache, paged recycling, budget watermark, swap/eviction policy, KV math |
| 06 Integration | `loi/integration/` | End-to-end pipeline + vLLM / SGLang / TRT-LLM skeletons |
| Tooling | `loi/reporting.py` | East-Asian-width-aware table rendering |

---

## Formulas

Every formula has exactly one implementation, and the table maps each one to its source
so the documentation cannot drift from the code.

| # | Formula | Meaning | Source |
|---|---|---|---|
| 1 | `T_e2e = T_prefill + Σ_{i=1..N} t_decode(i)` | End-to-end latency decomposition | `loi/prefill_decode/prefill_decode_ratio_analyzer.py::PDStats.report` |
| 2 | `kv_blocks(r) = (input_len + generated + 15) // 16 + 1` | KV blocks held by a request | `loi/scheduler/scheduler_v1.py::Request.kv_blocks` |
| 3 | `kv_used = Σ_{r ∈ running} kv_blocks(r)` | Live KV footprint | `loi/scheduler/scheduler_v1.py::FCFSScheduler._kv_used` |
| 4 | `admit ⟺ kv_used + kv_blocks(req) ≤ max_kv_blocks − kv_headroom` | Admission watermark | `loi/scheduler/scheduler_v2.py::_admission_ok` |
| 5 | `order_key(r) = (remaining(r), arrived_at)` | v2: shortest-remaining-first | `loi/scheduler/scheduler_v2.py::_order_key` |
| 6 | `eff_remaining = max(0, remaining − age · aging_rate · 1000)` | v3 aging | `loi/scheduler/scheduler_v3.py::_effective_remaining` |
| 7 | `force_admit ⟺ age(r) ≥ force_admit_age` | v3 anti-starvation guarantee | `loi/scheduler/scheduler_v3.py::_force_admit` |
| 8 | `forced_order(r) = (arrived_at, −remaining)` | Ordering inside the aged set | `loi/scheduler/scheduler_v3.py::_forced_order_key` |
| 9 | `demote ⟺ batch full ∧ waiting non-empty ∧ remaining > long_req_threshold` | v4 rebalancing trigger | `loi/scheduler/scheduler_v4.py::_maybe_demote` |
| 10 | `latency_ms = (finished_at − arrived_at) × 1000`, `1 step = 20 ms` | Virtual clock | `loi/scheduler/virtual_clock.py` |
| 11 | `P_q = sorted(x)[⌈q/100 · N⌉ − 1]` | Nearest-rank percentile | `loi/scheduler/simulator.py::percentile` |
| 12 | `decode_step_ms(chunk) = base_decode_ms + k · chunk` | Chunk-size latency model | `loi/prefill_decode/chunked_prefill_tuner.py` |
| 13 | `prefill_overhead(chunk) = 1 + coef · (ref_chunk / chunk)` | Small-chunk prefill overhead | `loi/prefill_decode/chunked_prefill_tuner.py` |
| 14 | `bytes_per_token = 2 · L · H_kv · d · dtype_bytes` | Per-token KV footprint | `loi/kv/kv_math.py::kv_bytes_per_token` |
| 15 | `kv_gb(seq) = bytes_per_token · seq / 1024³` | KV for a sequence | `loi/kv/kv_math.py::kv_gb` |
| 16 | `max_concurrency = ⌊GPU_bytes · util / kv_bytes(seq)⌋` | Requests per GPU | `loi/kv/kv_math.py::max_concurrency` |
| 17 | `block_mib = bytes_per_token · tokens_per_block / 1024²` | Paged KV block size | `loi/kv/kv_math.py::block_mib` |
| 18 | `watermark = used/max`; `≥0.85 → swap`, `≥1.0 → abort` | KV budget watermark | `loi/kv/budget_enforcer.py::BudgetEnforcer.evaluate` |
| 19 | `repeat_ratio = min(1, Σ_{count>1}(count−1) / |4-grams|)` | Degeneration score | `loi/taskflow/quality_monitor.py::_repeat_ratio` |
| 20 | `fragmentation = 1 − longest_free_run / free_blocks` | Paged-KV fragmentation | `loi/kv/block_recycling.py::fragmentation` |

Worked example (Llama-3-8B: 32 layers, 8 KV heads, head_dim 128, fp16):

```text
bytes_per_token = 2 × 32 × 8 × 128 × 2 B = 131072 B = 128 KiB
kv_gb(8192)     = 128 KiB × 8192 / 1024²   = 1.0 GiB
max_concurrency(80 GB) = ⌊80 × 0.9 × 1024³ / (128 KiB × 8192)⌋ = 72
```

The `H_kv` factor is what makes GQA matter: an 8B model with 8 KV heads costs 1.0 GiB
at 8K context, while the same size without GQA costs 4.0 GiB.

> **Two parameters in this table are hardware-specific, not universal**: `base_decode_ms`
> and `k` in formula 12 (the per-token prefill cost folded into a decode step). The library
> ships illustrative defaults so it stays dependency-free; [§5](#5-real-hardware-calibration-a800-80-gb)
> reports values measured on an A800, where the calibrated coefficient is ~25× the default
> and the recommended chunk size therefore lands two orders of magnitude lower. The
> arithmetic behind that shift is spelled out there.

---

## Results

All numbers are reproducible from the committed results JSON via
`python scripts/run_all_experiments.py`; the simulation uses a virtual clock
(1 step = 20 ms) with fixed seeds.

### 1. Scheduling — tail latency

*Burst workload: 4 × 8192-output requests + 32 short requests (256/512/1024/2048) all
arriving at once; batch = 6, KV budget = 8192 blocks.*

| Policy | Short P50 | Short P99 | Long P99 | Makespan | vs FCFS short P99 |
|:---|---:|---:|---:|---:|---:|
| v1 FCFS | 148480 | 209920 | 163840 | 210 s | — |
| v2 Long-output-aware | 20480 | 102400 | 250880 | 251 s | **−51.2%** |
| v3 Aging priority | 20480 | 189440 | 204800 | 205 s | −9.8% |
| v4 Dynamic rebalancing | 20480 | 161400 | 265260 | 265 s | −23.1% |

*(latencies in ms of simulated time)*

### 2. Scheduling — starvation guarantee

*Sustained pressure: 2 long requests + 500 short requests, the batch saturated at t=0
and a new short request every 60 steps.*

| Policy | Long requests completed | Long P99 |
|:---|---:|---:|
| v1 FCFS | 2/2 | 163840 ms |
| v2 Long-output-aware | **0/2** | not completed |
| v3 Aging priority | 2/2 | 194560 ms |
| v4 Dynamic rebalancing | 2/2 | 209560 ms |

Pure shortest-remaining-first scheduling cannot bound long-request wait time; aging plus
forced admission does. This is the reason v3 exists, and the reason the scheduler ships
as four selectable policies rather than one.

### 3. Prefill/decode disaggregation

*2048 in / 8192 out; decode step budget 25 ms.*

| Deployment | decode P50 | decode P99 | decode total | Steps over budget |
|:---|---:|---:|---:|---:|
| Colocated (interleaved) | 28.0 ms | 46.5 ms | 229.6 s | 64.9% |
| Disaggregated | 16.0 ms | 20.6 ms | **131.1 s** | **0.0%** |

Decode is **99.9%** of end-to-end latency (prefill is 0.1%), which is why every
optimization in this repo targets decode. Disaggregation cuts decode total time by
**42.9%** and P99 by **55.7%**.

**What the transfer actually costs.** The table above is a simulation with assumed step
distributions. Disaggregation also has a real, per-request price: the KV has to cross the
node boundary. Measured between two separate A800 instances (`measure_crossnode_link.py`):

| KV payload | Transfer |
|:---|---:|
| **8192-token request, 8B GQA (1.0 GiB)** | **12.5 s** |
| 2048-token request, 8B GQA (256 MiB) | 3.1 s |
| 8192-token request, 1.5B GQA (224 MiB) | 2.7 s |

At 82.1 MiB/s (best case; a cipher control showed the public-gateway link — not SSH
encryption — is the constraint), the 1.0 GiB transfer is **7.2% of that request's 173.5 s
decode time**. That gives a decision rule independent of any engine: **disaggregation must
save more than ~7% of decode time before the transfer pays for itself.** Paired with the
measured 1.00× (overlapped) vs 3.41× (serialized) bracket below, that is enough to judge a
deployment before building it — if the engine already overlaps well there is little to
recover, and 7% is a real surcharge; if it serializes, disaggregation recovers far more
than 7% and pays for itself comfortably.

### 4. KV capacity and the three-tier cache

*8192-token sequences, 80 GB GPU, 90% utilization.*

| Model | KV/token | 8K total | Concurrent requests |
|:---|---:|---:|---:|
| llama3-8b (GQA, 8 KV heads) | 128 KiB | 1.0 GiB | 72 |
| llama2-7b (MHA, 32 KV heads) | 512 KiB | 4.0 GiB | 18 |
| llama3-70b (GQA, 8 KV heads) | 320 KiB | 2.5 GiB | 28 |
| llama2-70b (MHA, 64 KV heads) | 2560 KiB | 20.0 GiB | 3 |

32 concurrent 8K requests = **32 GiB** of KV. In the three-tier simulation the GPU
absorbs **97.8%** of accesses, 74 blocks migrate to host memory, and there are zero
misses.

### 5. Real-hardware calibration (A800 80 GB)

Simulation parameters are validated against a real GPU. Random weights are sufficient
because decode is memory-bandwidth bound: latency depends on model *shape*, batch, and
context length, not on weight values.

| Quantity | Value |
|:---|---:|
| Decode step (batch 1, ctx 2048) | **21.18 ms** (P50), P95 24.85, P99 27.40 |
| Decode step (batch 8 / 32) | 23.03 / 42.96 ms |
| Decode step (ctx 8192, batch 1) | 21.20 ms |
| Prefill (2048 tokens) | **186.0 ms** |
| Decode + 512-token chunk prefill, serialized | 72.23 ms (**3.41×**) |
| Decode + prefill on a second CUDA stream | 21.29 ms (**1.00×**) |
| Eager attention vs SDPA (batch 8, ctx 4096) | 71.22 ms (**3.09×**) |
| Chunk-prefill coefficient `k` | **0.0997 ms/token** |

Two findings with direct operational impact:

**Decode/prefill overlap is worth far more than a naive serialization model suggests.**
Serialized execution costs 3.41×; running the prefill on an independent CUDA stream costs
1.00×. The real penalty in a production engine lands between those bounds — which is
exactly the regime disaggregated prefill/decode is designed to reach.

**Decode step latency is essentially flat in context length** (21.18 ms at 2K vs
21.20 ms at 8K). At batch 1 the 16 GiB of weights dominate memory traffic, so the 1 GiB
of KV is noise. KV optimization therefore pays off in *concurrency and capacity*
(1.0 GiB per request, 72 concurrent on one GPU), not in per-step latency. Once batching
kicks in, KV does start to matter: batch 32 costs 2.03× a single request.

Calibrating the chunk-size model against these measurements changes the recommended
configuration substantially. With a 25 ms per-step budget:

| Model | Recommended chunk |
|:---|---:|
| Library default parameters | 2048 |
| Calibrated on A800 measurements | **32** |

**Why 32 and not 2048 — the arithmetic, so you can check it.** At the measured
`base_decode_ms = 21.18 ms`, a pure decode step already consumes 85% of the 25 ms budget,
leaving only `25 − 21.18 = 3.82 ms` for prefill work to fit into. At the measured cost of
`k = 0.0997 ms` per prefill token that is `3.82 / 0.0997 ≈ 38` tokens, so the largest chunk
that still meets the budget is 32. A 2048-token chunk would add `0.0997 × 2048 ≈ 204 ms` of
prefill to *every* decode step, giving a 225 ms step — nine times the budget, at which point
the "decode budget" no longer constrains anything real. The two orders of magnitude between
the two rows above are therefore not a units mistake: they are what happens when a 25 ms
per-step target meets a per-token prefill cost that is ~25× larger than the illustrative
default assumes. The practical reading is that on this hardware a 25 ms target is close to
incompatible with chunked prefill at any useful chunk size; loosen the target (30–60 ms) and
the tuner returns 64–384, or tighten it further and it reports `feasible=False` rather than
handing back an unreachable configuration.

`ChunkedPrefillTuner.from_gpu_profile()` loads measured parameters directly, so
production deployments can pick up hardware-calibrated values while the library keeps
dependency-free example defaults:

```bash
python -m loi.prefill_decode.experiments.tune_chunk_size --calibrated
```

### 6. Quality-monitor calibration

*1200-token segments, 4 Chinese creative-writing prompts. The same procedure was run on two
models of different sizes to test whether the result transfers.*

| Sampling | 1.5B P50 | 1.5B max | 7B P50 | 7B max |
|:---|---:|---:|---:|---:|
| Healthy (temp 0.9) | **0.006** | 0.016 | **0.027** | 0.044 |
| Low entropy (temp 0.2) | 0.012 | 0.059 | 0.038 | 0.156 |
| Greedy | 0.022 | 0.167 | 0.027 | 0.088 |
| Repetition-induced loop | **0.600** | 0.947 | **0.903** | 0.969 |

| Threshold | 1.5B false pos. | 1.5B detection | 7B false pos. | 7B detection |
|---:|---:|---:|---:|---:|
| 0.02 | 0% | 75% | **100%** | 92% |
| 0.05 | 0% | 50% | 0% | 67% |
| 0.10 | 0% | 42% | 0% | 42% |
| 0.25 (default) | 0% | 33% | 0% | 33% |

The monitor's score counts *character* 4-grams, so absolute values on real Chinese model
output are two orders of magnitude below what a synthetic corpus suggests. The more useful
result is the second column pair: **a threshold calibrated on one model does not transfer to
another.** 0.02 is the best zero-false-positive point for the 1.5B and flags *every* healthy
7B sample. The band that holds across both models is **0.05–0.10** — zero false positives on
both, catching 50–67% of the degenerate set, versus 33% for the 0.25 default.

`loi/taskflow/experiments/calibrate_quality_threshold.py` runs this calibration against your
own model and corpus and prints both the recommended threshold and the transfer check.

### 7. End-to-end pipeline

```text
generated ≈7534 tokens (92% of target)    checkpoints = 5 @ [1505, 3017, 4517, 6034, 7534]
KV: 128 MiB per 1024-token block; 8192 tokens ≈ 1.0 GiB total
three-tier cache: GPU 512 MiB / CPU 640 MiB (5 blocks migrated, 2 revived on resume)
budget actions: allow×4, swap×1            kernel: flash_attn×1, flash_attn_varlen×4
```

---

## Engineering practices

**Reproducibility is enforced, not promised.** `scripts/check_results_drift.py`
re-runs every experiment and diffs the result against what is committed, ignoring
volatile metadata. The CI job fails if a model parameter changes without the
documentation being regenerated — or vice versa:

```bash
python scripts/check_results_drift.py
[drift] OK: documented numbers match this run (volatile fields excluded)
```

**Deterministic simulation.** Scheduling experiments run on a virtual clock with fixed
seeds, so identical input yields byte-identical numbers on any platform — verified on
both Windows and Linux.

**Cross-platform CI.** Python 3.10 and 3.13, the full regression suite, direct
script execution (to catch `sys.path` assumptions that a test harness would mask),
`pip install -e .` importability from an arbitrary directory, and the shell wrappers
exercised in an environment that provides only `python3`.

**The library is importable.** The package is a normal `loi.*` tree with a
`pyproject.toml`; core modules use nothing outside the standard library.

---

## Design principles

- **Layered and replaceable** — scheduling, KV, task flow, and kernel selection are
  independent; swap any one without touching the others.
- **Progressive optimization** — scheduler v1→v4 lets you measure the marginal gain of
  each idea, and the design-space table shows what each step costs elsewhere.
- **Measured, not asserted** — simulation parameters are validated against real
  hardware, and the calibration scripts ship with the library.
- **Traceable numbers** — every figure in this README comes from
  `scripts/run_all_experiments.py` and is rendered into `docs/results/summary.md`;
  a CI guard keeps them from drifting.

Detailed notes live under `docs/` (in Chinese): architecture, decision tree,
production checklist, troubleshooting flow, and the full hardware-calibration report.
