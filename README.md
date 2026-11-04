# Long Output Inference — serving the 2048-in / 8192-out workload: long-output-aware scheduling, prefill/decode disaggregation, KV lifecycle, quality control

[![CI](https://github.com/Apple-TWININGS/long_output_inference/actions/workflows/ci.yml/badge.svg)](https://github.com/Apple-TWININGS/long_output_inference/actions/workflows/ci.yml)

> **How to read this**: 30 seconds = §1 · 5 minutes = §1–§3 · full = everything below.
> A paper-style writeup of the whole study (abstract, related work, references) is in
> **[`docs/PAPER.md`](docs/PAPER.md)**. Every caveat and every negative result lives in this file
> too — §6 is the complete list.

## 1. In 30 seconds

**What I built.** I built a layered, independently replaceable toolkit for serving **long-output generation** — the 2048-token-prompt / 8192-token-completion workload behind novel writing, long reports, and long-form agent answers — and I calibrated its latency parameters against real hardware instead of leaving them at the library's illustrative defaults. Continuous batching is tuned for short chat turns; at 8K output the workload changes shape in four specific ways, so there is one replaceable component per problem: **long-output-aware scheduling**, **prefill/decode decoupling**, **KV lifecycle management**, and **long-horizon task/quality control**.

**Headline result — measured on real hardware (A800 80 GB, 8B GQA model).** Decode step **21.18 ms** (P50, batch 1, ctx 2048), prefill(2048) **186.0 ms**, chunk-prefill coefficient **0.0997 ms/token**; decode is **21.20 ms** at ctx 8192, i.e. essentially flat in context length. Calibrating against those measurements moved the recommended chunk size from the library's default **2048** to **32** on this hardware (§3.5).

**Headline result — scheduling, simulated and then verified on a real engine.** In simulation, long-output-aware scheduling cuts **short-request P99 by 51.2%** (FCFS 209.9 s → 102.4 s on the burst workload, §3.1). That claim is not left as a simulation: driving **vLLM 0.10.2** on one A800 with the same burst workload and switching `--scheduling-policy` from `fcfs` to `priority` reproduces it — **short P99 −45%** (80.05 s → 43.87 s) at the cost of **long P99 +35%** (§3.1b). Prefill/decode disaggregation cuts decode total time by **42.9%** in simulation (§3.3); its transfer cost is measured on two topologies (0.02% of decode on PCIe P2P, 7.2% across a public gateway).

**Status.** *Measured* on real hardware: the A800 decode/prefill/overlap calibration (§3.5), the KV-transfer cost on two topologies — PCIe P2P and a public gateway (§3.3), the quality-threshold calibration on 1.5B and 7B models (§3.7), and the **real-engine scheduling comparison on vLLM** (§3.1b). *Simulated*, deterministically and with fixed seeds: scheduling tail latency and starvation (§3.1–§3.2), the disaggregation latency table (§3.3), KV capacity/cache (§3.4), and the end-to-end pipeline (§3.8). §6 restates this per table.

**Evidence.** **68 regression tests** (`python -m pytest` → `63 passed`); every simulated table regenerates from `scripts/run_all_experiments.py` into `docs/results/experiment_results.json`; and a CI guard (`scripts/check_results_drift.py`, §4) fails the build when a documented number stops matching what the code produces.

---

## 2. What I did

| # | What I did | Key finding | Code / artifact |
|---|---|---|---|
| 01 | Built four selectable scheduler policies (v1 FCFS → v2 long-output-aware → v3 aging priority → v4 dynamic rebalancing) on a virtual-clock simulator with a reproducible workload generator | Short-request P99 **209.9 s → 102.4 s** (**−51.2%**); shortest-remaining-first alone cannot bound long-request wait — v2 completes **0/2** long requests — which is why v3 exists | `loi/scheduler/` |
| 02 | Chunk-size tuning, interleaving-penalty analysis and real-GPU calibration for chunked prefilling and prefill/decode disaggregation | Serializing a 512-token chunk prefill into the decode step costs **3.41×**; an independent CUDA stream costs **1.00×**; decode is **99.9%** of end-to-end latency | `loi/prefill_decode/` |
| 03 | Long-context attention-kernel selection plus kernel-degradation detection | Eager attention vs SDPA: **3.09×** at batch 8, ctx 4096 | `loi/kernel/` |
| 04 | Outline-then-expand task flow, checkpoint/resume, length estimation, and a quality monitor calibrated on two model sizes | The shipped 0.25 threshold detects **33%**; 0.02 flags **100%** of healthy 7B samples, but a **relative** threshold at **3× the model's own healthy baseline** gives **0% false positives on both** with 75%/50% detection | `loi/taskflow/` |
| 05 | Analytic KV math plus a three-tier cache, paged recycling, budget watermark and swap/eviction policy | **128 KiB**/token → **1.0 GiB** at 8K → **72** concurrent requests per 80 GB GPU; GPU absorbs **97.8%** of accesses with zero misses; swap pays off only above **6.0%** reuse of evicted blocks (pipeline measures **13.5%**) | `loi/kv/` |
| 06 | End-to-end pipeline wiring all six layers | **7534** tokens generated (**92%** of target), **5** checkpoints, three-tier cache 512 MiB GPU / 640 MiB CPU | `loi/integration/` |

### The problem in one table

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
SLA needs. The raw (millisecond) form of the same four runs is in §3.1.

### Formulas — one implementation each, mapped to its source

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

**An analytic KV model, not a rule of thumb.** `bytes_per_token = 2·L·H_kv·d·dtype`. An 8K request
on an 8B GQA model is 1.0 GiB, so one 80 GB GPU serves **72 concurrent** requests — and 32
concurrent 8K requests need 32 GiB of KV, which is why the three-tier cache exists. The `H_kv`
factor is what makes GQA matter: an 8B model with 8 KV heads costs 1.0 GiB at 8K context, while the
same size without GQA costs 4.0 GiB.

> **Two parameters in this table are hardware-specific, not universal**: `base_decode_ms`
> and `k` in formula 12 (the per-token prefill cost folded into a decode step). The library
> ships illustrative defaults so it stays dependency-free; [§3.5](#35-real-hardware-calibration-a800-80-gb)
> reports values measured on an A800, where the calibrated coefficient is ~25× the default
> and the recommended chunk size therefore lands two orders of magnitude lower — **2048 by
> default vs 32 calibrated (64×), on a coefficient of 0.004 vs 0.0997 ms/token**. The
> arithmetic behind that shift is spelled out in §3.5, and it is filed as a defect of the
> shipped defaults in §6.

---

## 3. Results

Every figure below is tagged by provenance. Two of these sections are **simulated**, two
are **measured on hardware**; they answer different questions and must not be read as one
column of comparable numbers.

| § | What it shows | Provenance | Reproducible |
|:--|:--|:--|:--|
| 3.1–3.2 | tail latency and starvation across four policies | **simulated** — virtual clock (1 step = 20 ms), fixed seeds | CI |
| 3.1b | the same tail-latency claim on a real engine | **measured**, vLLM 0.10.2 on one A800 | GPU only |
| 3.3 | colocated vs disaggregated decode | **simulated** (assumed step distributions) + **measured** link cost on two topologies + a **measured** real same-host split that shows no gain | CI + GPU |
| 3.4 | KV footprint, concurrency limit, tier behaviour | **analytic** (closed form) + **simulated** cache trace | CI |
| 3.5–3.6 | decode/prefill/interleave/kernel timings | **measured**, A800 80 GB | GPU only |
| 3.7 | quality-threshold separation | **measured**, two real models | GPU only |
| 3.8 | pipeline orchestration | **executed** code path, mock LLM | CI |

**Tag legend.** *simulated* = produced by this repository's simulator from a model of the
workload (the numbers are a property of that model). *analytic* = closed-form arithmetic, no
run. *measured* = collected from hardware by the scripts named in each section. *executed* =
the code path ran for real, with a stand-in for the LLM.

> **What the simulated rows can and cannot tell you.**
> Sections 3.1–3.4 compute their figures from the simulator's own model, so the absolute
> values are properties of *that model*, not of any GPU. They are meaningful as
> **relative comparisons under identical assumptions** (v2 vs v1, colocated vs
> disaggregated, one chunk size vs another) and as a way to explore a design space cheaply.
> They are **not** predictions of a specific engine's latency: a real engine's numbers
> depend on its scheduler, kernel selection, and batching policy, none of which the
> simulator models. Closing that gap needs the same workload run on a real engine; the
> harness for it is committed (`loi/scheduler/benchmarks/compare_engine_scheduling.py`) but
> the run itself has **not** happened yet — see [Limitations](#6-limitations--honest-status).
> Sections 3.5–3.7 are hardware measurements and do carry absolute meaning (on that
> hardware, for that model shape).

All numbers are reproducible from the committed results JSON via
`python scripts/run_all_experiments.py`.

### 3.1 Scheduling — tail latency *(simulated)*

*Burst workload: 4 × 8192-output requests + 32 short requests (256/512/1024/2048) all
arriving at once; batch = 6, KV budget = 8192 blocks.*

*Deterministic simulation — virtual clock (1 step = 20 ms), fixed seeds. Not a hardware
measurement.*

| Policy | Short P50 | Short P99 | Long P99 | Makespan | vs FCFS short P99 |
|:---|---:|---:|---:|---:|---:|
| v1 FCFS | 148480 | 209920 | 163840 | 210 s | — |
| v2 Long-output-aware | 20480 | 102400 | 250880 | 251 s | **−51.2%** |
| v3 Aging priority | 20480 | 189440 | 204800 | 205 s | −9.8% |
| v4 Dynamic rebalancing | 20480 | 161400 | 265260 | 265 s | −23.1% |

*(latencies in ms of simulated time)*

#### 3.1b The same claim, measured on a real engine *(measured)*

The simulation above is a model; the question it cannot answer is whether the effect it
predicts actually appears in a serving engine. It does. Two configurations of **vLLM 0.10.2**
on one A800 80 GB (`Qwen2.5-1.5B-Instruct`, `--max-num-seqs 6`, `--max-model-len 12288`),
driven with the **same burst workload** — 4 × 8192-output requests plus 32 short requests
submitted simultaneously, generation length pinned with `ignore_eos` + `min_tokens` so a
"long request" is genuinely long. Three runs per configuration; values are mean ± sd:

| Configuration | Short P50 | Short P99 | Long P50 | Long P99 | Makespan |
|:---|---:|---:|---:|---:|---:|
| vLLM `--scheduling-policy fcfs` | 56.72 ± 0.24 s | 78.43 ± 0.58 s | 64.45 ± 0.60 s | 64.45 ± 0.60 s | 78.44 ± 0.58 s |
| vLLM `--scheduling-policy priority` (short requests get lower priority values) | **7.98 ± 0.06 s** | **43.21 ± 1.31 s** | 86.21 ± 0.43 s | 89.94 ± 0.49 s | 89.94 ± 0.49 s |
| Change (mean) | **−85.9%** | **−44.9%** | +33.8% | **+39.6%** | +14.7% |

Run-to-run spread is **0.06–1.3 s** against effects of **35–80 s**, so neither the sign nor
the magnitude is in doubt. Both directions match the simulation: prioritising short requests
collapses their tail (**−44.9%** P99 measured vs **−51.2%** predicted) and pushes the long
requests out (**+39.6%** vs **+53.1%** predicted). The absolute seconds are not comparable —
the simulator's virtual clock is not vLLM's kernel — but the *trade* reproduces on real
hardware, which is what the simulated table was claiming.

Raw data: `docs/results/engine_variance.json` (all six runs, aggregated) plus one run per
configuration in `docs/results/engine_fcfs.json` and `docs/results/engine_priority.json`;
driver: `loi/scheduler/benchmarks/compare_engine_scheduling.py`.

Two things this run caught that would have silently invalidated the comparison, both now
pinned by tests:

- `max_tokens` is an **upper bound, not a target**. Left alone the model ended 3 of the 4
  "8192-output" requests after 147, 170 and 468 tokens with `finish_reason=stop`, collapsing
  the workload into 36 short requests. Length has to be pinned explicitly in serving
  benchmarks.
- vLLM defines priority as **lower value = earlier handling**. An inverted mapping turns the
  "priority" arm into long-request-first, and the measured result flips sign — which is
  exactly what the first attempt did before the mapping was corrected.

**Real prefill/decode disaggregation was attempted and did not come up.** Both half-servers
start under vLLM 0.10.2's `P2pNcclConnector`, but the second rank fails to bind the
connector's ZMQ handshake port when both ranks share a host: the in-tree connector exposes no
config key for that port and its documented P/D examples assume one rank per node. So the
end-to-end split is **not** reported here. What is measured is the transfer cost such a split
would pay on this hardware — PCIe P2P at 23,979 MiB/s (§3.3).

### 3.2 Scheduling — starvation guarantee *(simulated)*

*Sustained pressure: 2 long requests + 500 short requests, the batch saturated at t=0
and a new short request every 60 steps.*

*Deterministic simulation — virtual clock (1 step = 20 ms), fixed seeds.*

| Policy | Long requests completed | Long P99 |
|:---|---:|---:|
| v1 FCFS | 2/2 | 163840 ms |
| v2 Long-output-aware | **0/2** | not completed |
| v3 Aging priority | 2/2 | 194560 ms |
| v4 Dynamic rebalancing | 2/2 | 209560 ms |

Pure shortest-remaining-first scheduling cannot bound long-request wait time; aging plus
forced admission does. This is the reason v3 exists, and the reason the scheduler ships
as four selectable policies rather than one.

**Caveat that trace deserves: it is adversarial by construction.** Arrivals are scripted
(everything at t=0, then one short request every 60 steps) precisely so the queue never empties.
Re-running under a **steady-state Poisson** arrival process (300–1500 requests, 5% long, ~0.8
utilization through heavy overload) gives a narrower but more defensible result:

| Arrival strength | v2 long requests completed | v2 long P99 vs FCFS | v2 short P99 vs FCFS |
|:---|---:|---:|---:|
| stable (~0.8 util) | 7/7 | 1.25× | 1.01× |
| near saturation | 7/7 | 1.37× | 1.02× |
| overloaded | 7/7 | **2.19×** | **0.63×** |
| overloaded, 1500-request trace | 69/69 | **1.75×** | **0.17×** |

**v2 does not starve long requests under Poisson arrivals — it inflates their tail latency
1.75–2.19× and buys a large short-request win with it (down to 0.17× of FCFS).** A finite trace
drains, so longs finish; non-completion is the *limit* of this behaviour, reached only when the
queue never empties for the whole window. The honest statement is therefore: **v2's failure mode
is unbounded growth of long-request latency, of which "0/2" is the extreme end**, and v3's aging
plus forced admission puts a ceiling on it. `make_poisson_mixed_workload` +
`steady_state_poisson.py` reproduce this; the invariant is pinned by tests.

### 3.3 Prefill/decode disaggregation *(simulated + measured link)*

*2048 in / 8192 out; decode step budget 25 ms.*

*Deterministic simulation with assumed step distributions (see the transfer measurement
below, which is real hardware).*

| Deployment | decode P50 | decode P99 | decode total | Steps over budget |
|:---|---:|---:|---:|---:|
| Colocated (interleaved) | 28.0 ms | 46.5 ms | 229.6 s | 64.9% |
| Disaggregated | 16.0 ms | 20.6 ms | **131.1 s** | **0.0%** |

**Inputs to that table, so the result can be traced:** the colocated mean step (28.0 ms,
sd 8.0) and the disaggregated mean step (16.0 ms, sd 2.0) are **assumed parameters written
into `compare_disaggregated.py`**, not fitted to any engine. The prefill cost (180/200 ms)
is calibrated (§3.5 measures 186 ms). Because the decode-time reduction is
`(28.0 − 16.0) / 28.0`, the **−42.9% below is arithmetic over those two inputs** — the table
is a sensitivity analysis of an assumed ratio, not independent evidence that disaggregation
saves 42.9%. What the two measured bounds in §3.5 buy you is a *range* for that ratio
(1.00× to 3.41×), which is why §3.5 is where the evidential weight sits.

Decode is **99.9%** of end-to-end latency (prefill is 0.1%), which is why every
optimization in this repo targets decode.

**What the transfer actually costs — and why the topology decides it.** The table above is a
simulation with assumed step distributions. Disaggregation also has a real, per-request
price: the KV has to cross the boundary between the prefill and decode workers. That price
spans **~300×** depending on what that boundary is, so it has to be measured for the
topology you actually intend to run.

All three rows below are the same 1.0 GiB payload (an 8192-token request on an 8B GQA model),
against the same 173.5 s decode time:

| Path between the two workers | Bandwidth | Transfer of 1.0 GiB | Share of decode |
|:---|---:|---:|---:|
| Same host, PCIe P2P (2× A800, PCIe switch) | **23,979 MiB/s** | **0.043 s** | **0.02%** |
| Same host, staged through host memory | 12,215 MiB/s | 0.086 s | 0.05% |
| Two separate nodes, public SSH gateway | 82.1 MiB/s | 12.5 s | **7.2%** |

Measured with `measure_p2p_kv_transfer.py` (intra-host) and `measure_crossnode_link.py`
(inter-node); raw data in `docs/results/p2p_kv_transfer.json` and
`docs/results/crossnode_link.json`. The cipher control on the inter-node run showed the
public-gateway link, not SSH encryption, is the constraint there.

One number invites "that's a cherry-picked size", so the intra-host path is swept from
1 MiB to 1 GiB (`--sweep`). It saturates at **24,026 MiB/s** for payloads ≥256 MiB, and
**even at 1 MiB it is 206× the inter-node path** — the conclusion does not depend on the size:

| Payload | 1 MiB | 4 MiB | 16 MiB | 64 MiB | 256 MiB | 1 GiB |
|:---|---:|---:|---:|---:|---:|---:|
| MiB/s | 16,906 | 21,772 | 23,427 | 23,894 | 24,010 | 24,038 |
| × public gateway | **206×** | 265× | 285× | 291× | 292× | 293× |

**The latency half, measured on the path we do have.** A throughput number hides the fixed
cost of each transfer, which is what governs chunked KV. Between two containers over the public
gateway, one multiplexed connection, incompressible payloads (`crossnode_latency.py`):

| Quantity | Measured |
|:---|---:|
| Round-trip latency (network, local start subtracted) | **7.4 ms** |
| Fixed per-transfer overhead `a` | **8.5 ms** |
| Steady-state bandwidth (256 MiB transfer) | **64.4 MiB/s** |
| Crossover `a = bytes/bw` | **0.55 MiB** |

Below ~0.55 MiB a transfer is latency-bound (size barely matters); above it, bandwidth-bound. At
64.4 MiB/s a 128 MiB KV block takes **2.0 s** (94 decode steps) and a whole 8K request takes
**15.9 s** (751 steps). And **sharding makes it worse**: the same 1 GiB as 1 MiB chunks costs
**24.6 s** serially versus 15.9 s in one shot, because the 8.5 ms floor is paid per chunk — only
pipelining recovers it. Both constants are pessimistic (SSH overhead, gateway rate limit), so the
*shape* transfers to a real fabric while the numbers do not.

**NVLink is not measured — the parts are A800 PCIe and have no NVLink at all.** The direction
is still boundable from published peak bandwidths (labelled **spec-derived, not measured**): at
~400 GB/s (A800 SXM class) a 1 GiB KV move costs ~5.4 ms = **0.003%** of decode; even the widest
NVLink 4 (~900 GB/s) gives ~2.4 ms = 0.001%. Every variant is an order of magnitude below the
measured PCIe figure (43 ms, 0.025%), so "intra-host transfer is negligible" does not depend on
which datasheet number you believe. What stays unmeasured is a multi-node InfiniBand/RoCE fabric,
where the constraint is the latency of many small transfers rather than bulk bandwidth — and
quoting a spec number as if measured would be the dishonest option.

**The engineering consequence is that "is disaggregation worth it?" is a question about
topology plus engine, not a constant:**

- **Same host over PCIe P2P, the transfer is free** — 0.02% of decode time, four orders of
  magnitude below the decode budget. The decision then rests entirely on how much decode time
  the engine can recover by separating prefill from decode: between the measured 3.41×
  (serialized) and 1.00× (perfectly overlapped) bounds, there is a lot to win if the engine
  serializes, and almost nothing if it already overlaps.
- **Across nodes over a public gateway, the transfer is a real 7.2% surcharge** on every
  request, and disaggregation must beat that before it pays for itself. This is where the
  "measure your link first" advice applies — and why the earlier single-number rule (">7%")
  was too strong: it described one topology, not the technique.

The same arithmetic for the other payloads, at each path's bandwidth, is in
`docs/results/crossnode_link.json` and `docs/results/p2p_kv_transfer.json`.

#### What a real same-host split actually delivered: nothing *(measured)*

The table above is a simulation with an *assumed* interleave ratio. We then built the real
thing — two A800s, GPU0 running only prefill, GPU1 running only decode, KV handed over through
`SharedStorageConnector` over `/dev/shm` — and measured it against the colocated baseline with
**only the deployment variable changed** (same model, same `--max-num-seqs 6`, same
`--max-model-len`, same prompts, same server flags). Each arm discards one warm-up run, then
contributes **n = 5**; intervals are 95% CIs (t-distribution):

| Metric | Colocated (1 GPU) | Disaggregated (2 GPUs) | Change | 95% CI |
|:---|---:|---:|---:|:---|
| Short P50 | 58.25 ± 2.71 s | 54.27 ± 4.26 s | −6.8% | overlap → **n.s.** |
| Short P99 | 80.79 ± 2.49 s | 81.80 ± 1.14 s | +1.3% | overlap → **n.s.** |
| Long P50 | 67.04 ± 2.27 s | 66.89 ± 1.64 s | −0.2% | overlap → **n.s.** |
| Long P99 | 67.04 ± 2.27 s | 68.50 ± 2.41 s | +2.2% | overlap → **n.s.** |
| Makespan | 80.80 ± 2.49 s | 81.80 ± 1.14 s | +1.2% | overlap → **n.s.** |

**Not one metric separates at 95%: the split neither helps nor measurably hurts.** An earlier
version of this table ran n = 2 and claimed the hop "costs ~2%" — with two samples the ± is just
half the gap between the pair, and that claim evaporated at n = 5. Even the previously
"cleanly separated" long-P99 effect (+2.9%, non-overlapping at n = 2) became +2.2% with
overlapping intervals. That is the whole reason this table is quoted with intervals now.

The KV handoff is genuinely happening — the decode instance logs **180 `External Cache Hit`**
events across the five runs — so "no difference" is not "no transfer". The reason is the fact this
repository opens with: **decode is 99.9% of latency**, so removing prefill from the decode GPU can
save at most 0.1%. Whether it saves *anything* depends on how badly the engine interleaves them —
the measured bracket is **1.00×** (independent CUDA stream) to **3.41×** (serialized). vLLM here is
already in the 1.00× regime, so there is no decode time to recover.

*One accounting caveat:* the baseline moved between sessions (76.18 s before a GPU reallocation,
80.80 s after), so every arm in a comparison is measured **within one session** and absolute
seconds are not comparable across sessions.

That result is the useful one, and it is uncomfortable for the simulation above: the simulated
table assumes a step ratio of 28/16 = 1.75×, i.e. it *presumes* a partially-serialized engine.
On a real engine that already overlaps, the same technique is a small net loss. **Disaggregation
is a fix for a serializing engine, not a default.** The transfer-cost table says what it would
cost; this experiment says whether there is anything to buy back — and here there was not.

(A measurement bug was fixed on the way: all requests previously shared one prompt template, so
the engine's prefix cache made every prefill after the first nearly free — measured hit rate
**94.5%**. Each request now gets a distinct prompt (hit rate 0–48%), pinned by a regression test.
Without that fix the workload does not exercise prefill at all.)

Raw data: `docs/results/engine_disagg_ab.json` plus the per-run
`engine_{colocated,disagg}_r{1,2}.json`; driver
`loi/scheduler/benchmarks/compare_engine_scheduling.py`, proxy
`loi/prefill_decode/experiments/disagg_proxy.py`.

#### Where the second GPU actually belongs: not in disaggregation *(measured)*

If prefill is 0.1% of latency, the second GPU should attack the other 99.9%. Same two A800s, same
model, same flags, same prompts — only the allocation changes (4 runs for the TP arm, after the
contaminated first attempt was discarded):

| Allocation of 2 × A800 | Makespan | Short P99 | Long P99 | vs 1 GPU |
|:---|---:|---:|---:|---:|
| ① one GPU, colocated | 80.80 ± 2.49 s | 80.79 ± 2.49 s | 67.04 ± 2.27 s | — |
| ② two GPUs, **P/D split** | 81.80 ± 1.14 s | 81.80 ± 1.14 s | 68.50 ± 2.41 s | +1.2% (**n.s.**) |
| ③ two GPUs, **TP=2 colocated** | **64.87 ± 0.25 s** | **64.86 ± 0.25 s** | **52.67 ± 0.30 s** | **−19.7%** |

All three arms in **one session on the same cards**, n = 5 after a discarded warm-up. **TP=2 beats
the split by 20.7%**; the split-vs-single-GPU difference is 95%-CI-overlapping (n.s.), the TP gaps
are not. TP halves the weights each GPU streams per decode step, so the part that is 99.9% of the
time shrinks; the split relocates the 0.1% and adds a hop.

*Regime caveat:* this workload is 2048-in / 8192-out, which makes prefill 0.1% by construction.
DistServe/Splitwise target many **short** requests under tight TTFT *and* TPOT budgets, where
prefill interference is genuinely large. Read this as "when decode is 99.9%, buy decode speed", not
as a refutation of phase splitting.

**And the TP advantage grows with the model.** Each model measured against its own single-GPU
baseline in its own session (absolute seconds are not comparable across sessions — the 1.5B baseline
itself moved 76.18 → 80.80 s when the cards were reallocated):

| Model | Session | 1 GPU | TP=2 | Change |
|:---|:---|---:|---:|---:|
| Qwen2.5-1.5B | allocation A | 76.18 s | 62.75 s | **−17.6%** |
| Qwen2.5-1.5B | allocation B | 80.80 s | 64.87 s | **−19.7%** |
| Qwen2.5-7B | allocation A | 145.94 s | 111.88 s | **−23.3%** |

The mechanism predicts exactly this: TP pays back in proportion to the weights each decode step
must stream, so a larger model gains more, while the share of time spent in prefill — the thing a
split removes — stays at ~0.1% regardless of model size. The 1.5B row appears twice to make the
cross-session caution concrete: the *gain* reproduces (−17.6% vs −19.7%), the absolute baseline
does not carry over.

**The 7B split could not be measured, and that is a documented gap.** vLLM 0.10.2's
`SharedStorageConnector` — the only connector that works on a single host here — fails on
Qwen2.5-7B in two different ways. With CUDA graphs it raises a shape mismatch
(`[2, 464, 256]` vs `[2, 464, 512]`; 256 = 2 KV heads × 128 and 512 = 4 KV heads × 128, i.e. it
slices for the 1.5B head count), and with `--enforce-eager` it raises
`IndexError: index out of range` inside `gpu_model_runner._prepare_inputs`. So the claim "the split
buys nothing" rests on the 1.5B measurement plus the model-size-independent argument that prefill
is 0.1% of the request — **not** on a 7B split number.

### 3.4 KV capacity and the three-tier cache *(analytic + simulated)*

*The KV footprint and concurrency columns are closed-form arithmetic (§3.5 of the formula
table). The hit-rate figures come from a deterministic simulation of a cache-access trace.*

| Model | KV/token | 8K total | Concurrent requests |
|:---|---:|---:|---:|
| llama3-8b (GQA, 8 KV heads) | 128 KiB | 1.0 GiB | 72 |
| llama2-7b (MHA, 32 KV heads) | 512 KiB | 4.0 GiB | 18 |
| llama3-70b (GQA, 8 KV heads) | 320 KiB | 2.5 GiB | 28 |
| llama2-70b (MHA, 64 KV heads) | 2560 KiB | 20.0 GiB | 3 |

32 concurrent 8K requests = **32 GiB** of KV. In the three-tier simulation the GPU
absorbs **97.8%** of accesses, 74 blocks migrate to host memory, and there are zero
misses. The trace is synthetic (each request looks back two blocks, then revives its
earliest block on resume), so read the hit rate as a property of that access pattern, not
of real traffic.

**Is the swap policy worth running at all?** A hit rate cannot answer that — a block pushed
out of the GPU may never be touched again, in which case the migration was pure overhead. The
decisive quantity is the **reuse rate of swapped-out blocks**, now instrumented by block
identity (per-tier arithmetic is diluted as blocks cascade GPU→CPU→disk and gives
non-monotonic, therefore wrong, numbers). With the measured costs — 10.48 ms to move a 128 MiB
block over the host path, 92.98 ms to recompute its 1024 tokens of prefill — swapping beats
drop-and-recompute only above

```
r*  =  c_out / (2·c_recompute − c_in)  =  10.48 / (2·92.98 − 10.48)  =  5.97%
```

A locality sweep puts the flip exactly where the arithmetic says (drop wins at 2.7% reuse,
swap wins at 10.0%). The end-to-end pipeline lands at **13.5% reuse** (10 of 74 migrated
blocks) — justified, but only by ~2×, so a workload with weaker locality would make the same
policy a net loss. `loi/kv/experiments/measure_swap_reuse.py` prints the break-even and the
per-workload verdict.

### 3.5 Real-hardware calibration — A800 80 GB *(measured)*

*Measured — this is the hardware half of the repository.*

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

**Finding: the shipped defaults are ~25× off the coefficient they were calibrated against, which moves the recommended chunk size 64×.** The library's illustrative defaults are `base_decode_ms = 12.0` and `k = 0.004`; the A800 measurements are `base_decode_ms = 21.18 ms` and `k = 0.0997 ms/token`. That is a **~25×** larger per-token coefficient, and at a 25 ms budget it takes the recommendation from **2048** to **32** (**64×**). The arithmetic, so you can check it: at the measured `base_decode_ms = 21.18 ms`, a pure decode step already consumes 85% of the 25 ms budget, leaving only `25 − 21.18 = 3.82 ms` for prefill work to fit into. At the measured cost of `k = 0.0997 ms` per prefill token that is `3.82 / 0.0997 ≈ 38` tokens, so the largest chunk that still meets the budget is 32. A 2048-token chunk would add `0.0997 × 2048 ≈ 204 ms` of prefill to *every* decode step, giving a 225 ms step — nine times the budget, at which point the "decode budget" no longer constrains anything real. The two orders of magnitude between the two rows above are therefore not a units mistake: they are what happens when a 25 ms per-step target meets a per-token prefill cost that is ~25× larger than the illustrative default assumes. The practical reading is that on this hardware a 25 ms target is close to incompatible with chunked prefill at any useful chunk size; loosen the target (30–60 ms) and the tuner returns 64–384, or tighten it further and it reports `feasible=False` rather than handing back an unreachable configuration.

`ChunkedPrefillTuner.from_gpu_profile()` loads measured parameters directly, so
production deployments can pick up hardware-calibrated values while the library keeps
dependency-free example defaults:

```bash
python -m loi.prefill_decode.experiments.tune_chunk_size --calibrated
```

**But `base_decode_ms` is a function of batch, not a constant — and this is the model's weakest
point.** A pure decode step on the A800 costs **21.18 / 23.03 / 42.96 ms at batch 1 / 8 / 32**, so
the numerator of `chunk*` shrinks fast. The tuner now takes `batch_size` explicitly:

| batch | `base` (ms) | source | 25 ms budget left | max chunk tokens | `tune()` @step 32 |
|---:|---:|:---|---:|---:|:---|
| 1 | 21.183 | measured | 3.82 ms | 38.3 | **32** |
| 6 (production) | 22.499 | interpolated 1↔8 | 2.50 ms | **25.1** | **infeasible** |
| 8 | 23.026 | measured | 1.97 ms | **19.8** | **infeasible** |
| 32 | 42.961 | measured | −17.96 ms | **−180.2** | **infeasible** |

So the "32" above is a **batch-1 upper bound**. At a realistic serving batch a 25 ms budget admits
under 20 tokens, and at batch 32 a bare decode step already exceeds it — nothing is feasible.
The same measurement inside **vLLM's own kernels** (`measure_decode_step_vs_batch.py`, streaming
inter-token intervals on Qwen2.5-1.5B) shows the same shape — 5.40 / 6.21 / 6.39 / 7.10 / 8.51 ms
at batch 1 / 6 / 8 / 16 / 32, i.e. **+15% by batch 6, +58% by batch 32** — but its absolute values
are **not** interchangeable with the profile's (5.40 vs 21.18 ms at batch 1 differs by 3.9× because
model *and* path differ). Only the relative batch penalty transfers, which is why mixing a `base`
from one model with a `k` from another is a trap: a regression test pins it.

### 3.6 Two findings worth the read *(measured)*

**Decode/prefill overlap is close to free — if you give it a stream.** Serializing a
512-token chunk prefill into the decode step costs **3.41×**; running it on an
independent CUDA stream costs **1.00×**. The gap between those bounds is exactly the
value that disaggregated prefill/decode is designed to capture.

**Decode step latency is flat in context length.** 21.18 ms at 2K context vs 21.20 ms at
8K — at batch 1, 16 GiB of weights dominate memory traffic, so 1 GiB of KV is noise. KV
optimization therefore buys *concurrency and capacity*, not per-step latency. Only once
batching starts does KV matter: batch 32 costs 2.03× a single request.

### 3.7 Quality-monitor calibration *(measured)*

*Measured on real model output — 1200-token segments, 4 Chinese creative-writing prompts.
The same procedure was run on two models of different sizes to test whether the result
transfers.*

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
7B sample — a **100%** false-positive rate at that threshold. The healthy baseline itself moves
4.5× between the two models (P50 0.006 → 0.027), so no single absolute number can work.

**Normalising by the model's own baseline fixes the portability of the false-positive side.**
Trigger on `repeat_score > k × healthy_baseline(model)` instead of an absolute value:

| k (relative) | 1.5B threshold | 1.5B FP | 1.5B detection | 7B threshold | 7B FP | 7B detection |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.012 | 50% | 83% | 0.054 | 0% | 67% |
| **3** | **0.018** | **0%** | **75%** | **0.081** | **0%** | **50%** |
| 5 | 0.030 | 0% | 50% | 0.135 | 0% | 42% |
| 10 | 0.060 | 0% | 42% | 0.270 | 0% | 33% |

At **k = 3** both models give 0% false positives with 75%/50% detection — versus 75% detection
*and 100% false positives* for the best absolute threshold. Every k from 3 to 25 is
zero-false-positive on both models; no single absolute threshold is.

**What this does not fix: semantic drift.** The score is still a *character* statistic, so
fluent, non-repetitive text that wanders off topic is invisible to it at any threshold.

**We implemented the obvious remedy and it did not work — that is the result.** Semantic entropy
(sample N continuations, cluster by bidirectional entailment, take the entropy of the cluster
distribution) needs a reliable equivalence oracle, and the off-the-shelf multilingual XNLI model
fails a self-test on this text length: **identical** 200-token Chinese text gets entailment
**0.143** against **0.017** for unrelated text — no room to place a threshold. The artifact
records `trustworthy: false`. The resulting entropies then fail to separate the groups —
healthy **0.889** vs repetition-loop **0.868** (1.02×) — while the 4-gram metric separates the
same two by **194×**.

The deeper reason is regime mismatch, not a weak oracle: semantic entropy was designed for *short
factual answers*, where correct answers collapse into a few clusters. In 200-token open-ended
creative writing **every sample is legitimately different**, so high entropy is the correct
reading of healthy output. The metric measures *diversity*, and diversity is what this workload
wants. A usable check for semantic drift has to be task-specific (output vs. a stated outline or
facts), not a generic detector. A built-in control — replicating one greedy sample must collapse
to a single cluster — is what caught this; the first run reported 8 clusters for 8 identical
strings.

`loi/taskflow/experiments/calibrate_quality_threshold.py` runs the calibration against your
own model and corpus; `relative_threshold_scan.py` checks whether the relative form transfers.

### 3.8 End-to-end pipeline *(executed, mock LLM)*

*Deterministic simulation — virtual clock, fixed seeds.*

```text
generated ≈7534 tokens (92% of target)    checkpoints = 5 @ [1505, 3017, 4517, 6034, 7534]
KV: 128 MiB per 1024-token block; 8192 tokens ≈ 1.0 GiB total
three-tier cache: GPU 512 MiB / CPU 640 MiB (5 blocks migrated, 2 revived on resume)
budget actions: allow×4, swap×1            kernel: flash_attn×1, flash_attn_varlen×4
```

---

## 4. Reproduce

Cross-platform, no bash required (Windows / Linux / macOS):

```bash
# 1) Run every experiment; results land in docs/results/experiment_results.json
python scripts/run_all_experiments.py

# 2) Render them into aligned Markdown tables (docs/results/summary.md)
python scripts/render_results_md.py

# 3) Run the regression suite (42 cases across all layers)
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

### What enforces these numbers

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

## 5. Repository map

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

```text
long_output_inference/
├── loi/                                 # the library (core: zero third-party dependencies)
│   ├── scheduler/                       # 01: v1..v4 policies, virtual clock, workload generator
│   ├── prefill_decode/                  # 02: chunked prefill, disaggregation, GPU calibration
│   ├── kernel/                          # 03: long-context kernel selection, degradation scan
│   ├── taskflow/                        # 04: outline→expand, checkpoints, quality monitor
│   ├── kv/                              # 05: KV math, three-tier cache, budget watermark
│   ├── integration/                     # 06: end-to-end pipeline + engine skeletons
│   └── reporting.py                     # East-Asian-width-aware table rendering
├── scripts/
│   ├── run_all_experiments.py           # regenerates docs/results/experiment_results.json
│   ├── render_results_md.py             # renders docs/results/summary.md
│   ├── check_results_drift.py           # CI guard: documented numbers vs code output
│   ├── recalibrate_from_gpu_profile.py  # re-fit the chunk model from a new GPU profile
│   ├── benchmark_all_strategies.sh · simulate_long_tail.sh
│   └── deploy_monitoring.sh
├── docs/
│   ├── PAPER.md                         # the whole study as a paper: abstract → refs
│   ├── repro_environment.md             # exact engine stack + 8 failure signatures
│   ├── results/                         # experiment_results.json · summary.md ·
│   │                                    # gpu_profile.json · crossnode_link.json ·
│   │                                    # p2p_kv_transfer{,_sweep}.json ·
│   │                                    # engine_gpu_allocation{,_n5}.json ·
│   │                                    # steady_state_poisson.json · swap_reuse.json ·
│   │                                    # quality_threshold{,_7b}.json ·
│   │                                    # quality_relative_threshold.json
│   ├── problem_statement/               # why_long_output_matters · typical_load_profile ·
│   │                                    # existing_frameworks_gap
│   ├── architecture_overview.md · decision_tree.md · gpu_calibration.md
│   └── production_checklist.md · troubleshooting_flow.md
├── .github/workflows/ci.yml             # Python 3.10 + 3.13, full suite, drift guard
├── conftest.py · pytest.ini · pyproject.toml
└── README.md
```

### Design principles

- **Layered and replaceable** — scheduling, KV, task flow, and kernel selection are
  independent; swap any one without touching the others.
- **Progressive optimization** — scheduler v1→v4 lets you measure the marginal gain of
  each idea, and the design-space table shows what each step costs elsewhere.
- **Calibrated, and labelled** — simulation parameters are validated against real
  hardware, and every simulated table says so where it appears (see §6 for the split).
- **Traceable numbers** — every figure in this README comes from
  `scripts/run_all_experiments.py` and is rendered into `docs/results/summary.md`;
  a CI guard keeps them from drifting.

Detailed notes live under `docs/` (in Chinese): architecture, decision tree,
production checklist, troubleshooting flow, and the full hardware-calibration report.

---

## 6. Limitations & honest status

This section is the complete record, and `docs/PAPER.md` §7 restates it in paper form. Every item
below is a fact about the work, kept with the number it qualifies.

**Which tables are simulated and which are measured.**

- *Simulated* (deterministic, virtual clock — 1 step = 20 ms — fixed seeds, reproduced by
  `scripts/run_all_experiments.py`): §3.1 scheduling tail latency, §3.2 starvation guarantee,
  §3.3 disaggregation latency, §3.4 KV capacity and three-tier cache, §3.8 end-to-end pipeline.
  **The disaggregation table is a simulation with assumed step distributions** — it states what
  the deployment difference does to a decode-step budget, not what a real engine did.
- *Measured*: §3.5 A800 decode/prefill/overlap/attention calibration; §3.3's cross-node KV
  transfer table; §3.7 quality-threshold calibration. The A800 measurements were taken with
  random weights (justified because decode is memory-bandwidth bound) at batch 1/8/32 and context
  2048/4096/8192 on **one** A800 80 GB — no production cluster, no real serving engine, no
  multi-node deployment was run. The link measurement used two separate A800 instances.
- The quality calibration used **1200-token segments** and **4 Chinese creative-writing prompts**
  on 1.5B and 7B models — it is not an English-prose or general-purpose benchmark.

**Findings that are defects, not features.**

- **The library's shipped defaults are ~25× off the coefficient they were calibrated against,
  and that moves the recommended chunk size 64×.** Defaults are `base_decode_ms = 12.0`,
  `k = 0.004`; A800-measured values are `base_decode_ms = 21.18 ms`, `k = 0.0997 ms/token`. At a
  25 ms budget the recommendation goes from **2048** (default) to **32** (calibrated). Ordinary
  users get the default numbers unless they call `ChunkedPrefillTuner.from_gpu_profile()`. The
  arithmetic is in §3.5; the consequence is that on this hardware a **25 ms** per-step target is
  close to incompatible with chunked prefill at any useful chunk size (30–60 ms returns 64–384;
  tighter returns `feasible=False`).
- **A quality threshold calibrated on one model does not transfer to another.** At **0.02** the
  1.5B model is perfect (0% false positives, 75% detection) while the 7B model has **100%** false
  positives; the shipped **0.25** default detects only **33%** of the degenerate set on either
  model. The band that holds across both is **0.05–0.10**. The monitor score counts *character*
  4-grams, so its absolute values are two orders of magnitude below what a synthetic corpus
  suggests — a threshold must be re-calibrated per model and corpus
  (`loi/taskflow/experiments/calibrate_quality_threshold.py`).
- **Shortest-remaining-first cannot bound long-request wait time.** With sustained pressure v2
  completes **0/2** long requests (they are never scheduled). This is why the scheduler ships as
  four policies: v3 (aging + forced admission) restores 2/2, and v4 trades the long tail back.
- **Disaggregation has a real per-request price.** The KV transfer costs **12.5 s** for a
  1.0 GiB 8K request (**82.1 MiB/s**, best case; the constraint is the public-gateway link, not
  SSH encryption — a cipher control showed that) = **7.2%** of that request's 173.5 s decode
  time. **Disaggregation must save more than ~7% of decode time before the transfer pays for
  itself**, and the overlap bracket (1.00× streamed vs 3.41× serialized) is what decides it.
- **The `H_kv` advantage is a modelling fact, not a measurement**: the 4.0 GiB non-GQA comparison
  in §2 comes from `bytes_per_token = 2·L·H_kv·d·dtype`, not from a run.

**Deliberate design decisions that look like gaps.**

- The library keeps **illustrative** `base_decode_ms`/`k` defaults on purpose so its core stays
  dependency-free; the calibrated path is opt-in. The cost of that choice is the ~25×/64× gap
  above.
- Scheduler numbers come from a **simulator**, not from a real serving engine: the four policies
  are compared under one workload definition, on a virtual clock, so the comparison is
  apples-to-apples and byte-reproducible — but it is a model of a deployment, not a deployment.
- **The real-engine comparisons have been run** (§3.1b, §3.3): vLLM 0.10.2 on A800s, scheduling
  configurations against the simulator's workload, and a real same-host prefill/decode split
  against its colocated baseline. The scheduling effect reproduces in direction and rough
  magnitude; the split reproduces *nothing* because the engine already overlaps prefill with
  decode. What these are still not: a production cluster, a multi-model benchmark, or a
  chat-quality evaluation — one model (Qwen2.5-1.5B), one workload shape, and the engine's
  static-priority scheduling is an approximation of the simulator's shortest-remaining-first
  policy, not an implementation of it. The split's KV crosses `/dev/shm`, not RDMA.

**What is not claimed anywhere in this repository.** No production-deployment speedup, no
end-to-end serving benchmark against vLLM/SGLang/TRT-LLM *beyond the two vLLM arms measured here*,
no multi-node run, no quality claim beyond the two models and the four prompts measured above.
