# Serving Long-Output Generation: Scheduling and Prefill/Decode Decoupling

**A measurement-driven systems study of the 2048-in / 8192-out workload**

> *Scope note.* The accompanying toolkit also contains KV lifecycle machinery (paged recycling,
> a three-tier cache, a budget watermark). That component is evaluated **analytically and on a
> synthetic trace only** — it is not in this paper's title because it has no real-engine
> measurement, unlike scheduling and prefill/decode decoupling. See §5.5.

---

## Abstract

Long-output generation — the 2048-token-prompt / 8192-token-completion workload behind
novel writing, long reports, and long-horizon agent answers — breaks the assumptions that
continuous-batching serving systems were tuned for. We quantify four ways the workload changes
shape and show that the standard mitigation (add capacity) is the wrong one. Our measurements
on an NVIDIA A800 80 GB establish three facts. First, **decode is 99.9% of end-to-end latency**:
prefill of a 2048-token prompt costs 186.0 ms while its 8192-step decode costs ~173.5 s, so
every optimization must target decode. Second, **decode step latency is nearly flat in context
length** — 21.18 ms at 2K context versus 21.20 ms at 8K — because at batch 1 the 16 GiB of
weights dominate memory traffic and the 1 GiB of KV is noise; KV optimization therefore buys
concurrency and capacity, not per-step latency. Third, **the cost of moving 1 GiB of KV across a
deployment boundary spans ~300×** — 0.043 s over same-host PCIe peer-to-peer (23,979 MiB/s) versus
12.5 s across a public network gateway (82.1 MiB/s) — so "is disaggregation worth it?" is a
topology question, not a constant.

We report a deterministic simulator, in which four scheduler policies are compared under one
workload definition on a virtual clock, and then validate two of its claims on a real engine
(**vLLM 0.10.2**). Prioritising short requests over long ones collapses short-request P99 by
**44.9%** (78.43 s → 43.21 s, n=3) at a cost of **39.6%** on long-request P99 — the direction and
rough magnitude the simulation predicted (−51.2% / +53.1%).

The second validation is the paper's sharpest result. We built a **real same-host prefill/decode
split** over shared memory, gave it five runs per arm against a colocated baseline, and it is
**statistically indistinguishable from colocated on every metric** (makespan +1.2%, 95% intervals
overlapping) — a split only removes the 0.1% of latency that prefill occupies. Spending the same two
GPUs on **tensor parallelism instead beat the split by 20.7%** (64.87 s vs 81.80 s, and −23.3%
versus a single GPU at 7B), because TP shrinks the decode step that is 99.9% of the time. **On a
decode-dominated workload the second GPU belongs in the decode path, not in a separate prefill
stage.** All numbers, scripts, and raw JSON are in the repository, every figure is tagged by
provenance (simulated / analytic / measured / executed), and a CI guard fails the build when a
documented number stops matching what the code produces.

---

## 1. Introduction

Autoregressive serving systems are tuned for interactive chat: prompts of a few hundred tokens,
completions of a few hundred more, and a latency budget of seconds. Long-output workloads violate
each of those. A prompt is a bounded, one-shot cost; a completion is an unbounded, per-token cost.
When the completion is 8192 tokens and the prompt is 2048, the token ratio is 4:1 but the
wall-clock ratio is closer to **900:1**, because one of them runs 2048 parallel token positions
once and the other runs a serial dependency chain 8192 times.

This asymmetry has a specific structural consequence: **the scheduler, not the kernel, decides
the tail.** A decode-only batch is latency-flat and easy to serve. The difficulty appears when
prefill work must be interleaved into that steady decode cadence, and when requests of wildly
different durations share one batch. A batch of short chat turns can be drained in arrival order
with little harm. A batch containing one 8192-token request cannot: that request occupies a slot
for thousands of iterations while everything behind it waits.

We make four contributions:

1. **A quantified problem statement** (§2) with the four structural changes long output imposes on
   continuous batching, each measured rather than asserted.
2. **Four selectable scheduling policies** (§3.1) compared under one workload definition and one
   virtual clock, with the trade-off between short-request tail and long-request starvation made
   explicit — including the finding that pure shortest-remaining-first *cannot* bound long-request
   wait, which is why an aging policy exists.
3. **A disaggregation cost model with measured link costs on two topologies** (§5.3), which
   converts the usual "disaggregation is faster" claim into a decision rule that depends on where
   the boundary actually is.
4. **A real-engine validation** (§5.2) of the simulator's central scheduling claim on vLLM 0.10.2,
   and an honest negative result on same-host disaggregation (§5.3.3).

The design principle throughout is that a simulation is worth publishing only if (a) its
parameters are calibrated against hardware and (b) its central claim is checked against a real
system. We do both, and we label every figure in the accompanying README by provenance —
*simulated*, *analytic*, *measured*, or *executed* — so a reader can tell which numbers are
properties of a model and which are properties of a machine.

---

## 2. Problem statement

We fix the workload: 2048-token prompt, 8192-token completion. Four properties change the shape
of the serving problem. Each is stated with the measurement that establishes it.

**P1 — Decode dominates: 99.9% of latency is decode.** Prefill of a 2048-token prompt processes
all positions in parallel and completes in **186.0 ms**. The 8192-step decode serializes: at
**21.18 ms** per step (batch 1, context 2048, P50), decode takes **~173.5 s**. The prompt is
0.1% of the request's latency. Consequence: optimizations aimed at prefill — chunk size, kernel
selection for long prompts — cannot move end-to-end time, and every credible lever acts on the
decode loop's *cadence*.

**P2 — Decode step latency is flat in context length.** Measured **21.18 ms** at context 2048 and
**21.20 ms** at context 8192, a 0.1% difference. At batch 1 the model's weights (16 GiB for an 8B
model in fp16) dominate memory traffic; the extra 1 GiB of KV for the longer context is noise.
Consequence: KV-cache work does not improve per-step latency at low batch. It buys *concurrency
and capacity*: a 8B-GQA model needs **128 KiB per token**, i.e. **1.0 GiB** for an 8192-token
request, allowing **72 concurrent requests** in 80 GB at 90% utilization. Deploying for long
output is therefore a capacity-planning problem before it is a latency problem.

**P3 — Batching degrades decode non-linearly.** Batch 8 costs 23.03 ms per step (1.09× batch 1);
batch 32 costs **42.96 ms** (2.03× batch 1). Consequence: increasing batch to hide prefill work
costs decode latency that the long-output user immediately feels, so the usual throughput lever
(raise concurrency) trades directly against the metric that matters.

**P4 — Prefill/decode interleaving is the dominant interference.** Serializing a 512-token chunked
prefill into the decode step grows that step from 21.18 ms to **72.23 ms — 3.41×**. Running the
same prefill on an independent CUDA stream costs **21.29 ms — 1.00×**. Consequence: the penalty is
a property of *how the engine schedules*, not of the hardware, and it spans a factor of 3.4×
depending on implementation. This is the single largest controllable effect we found, and it is
the reason prefill/decode disaggregation is worth discussing at all.

Four problems, four replaceable components: a scheduler (§3.1), a prefill/decode decoupling layer
(§3.2), a KV lifecycle manager (§3.3), and a long-horizon task/quality controller (§3.4).

---

## 3. Design

Each component is independently replaceable; none requires the others. The repository keeps the
analytical core dependency-free (no torch, no vLLM import) so that the models can be used and
tested on any machine, with hardware-calibrated parameters as an opt-in path.

### 3.1 Scheduling

Four policies over one workload abstraction, all driven by a **virtual clock** (1 decode step =
20 ms of simulated time) with fixed seeds, so results are byte-reproducible:

- **v1 FCFS** — arrival order. Baseline.
- **v2 Long-output-aware** — shortest-remaining-processing-time first. Minimizes average
  completion time and crushes the short-request tail, but cannot bound long-request wait.
- **v3 Aging priority** — v2 plus a per-request aging credit, forced admission when a wait exceeds
  a threshold, and preemption (of the largest-KV request) when forced admission would breach the
  KV hard cap.
- **v4 Dynamic rebalancing** — demotes long requests out of the active set and rebalances the batch
  as short requests drain.

Two correctness properties are enforced and regression-tested: no request is ever silently dropped
when KV admission fails (the queue is scanned and skipped, not popped), and forced admission never
exceeds the KV hard cap.

### 3.2 Prefill/decode decoupling

The chunked-prefill cost model is affine in chunk size:

```
decode_step_ms(chunk) = base_decode_ms + k · chunk
```

with `base_decode_ms` and `k` calibrated per model shape and per GPU (§5.4). Given a per-step
latency budget, the feasible chunk size is

```
chunk* = ⌊(budget − base_decode_ms) / k⌋
```

and the tuner reports `feasible=False` rather than returning an unreachable configuration.

**`base_decode_ms` is not a constant — it is a function of batch.** This is the model's weakest
point and the tuner now takes the batch explicitly. A pure decode step on the A800 costs
**21.18 / 23.03 / 42.96 ms at batch 1 / 8 / 32**, so the numerator of `chunk*` shrinks fast:

| batch | `base` (ms) | source | budget left of 25 ms | max chunk tokens | `tune()` @step 32 |
|---:|---:|:---|---:|---:|:---|
| 1 | 21.183 | measured | 3.82 ms | 38.3 | **32** |
| 6 (production) | 22.499 | interpolated 1↔8 | 2.50 ms | **25.1** | **infeasible** |
| 8 | 23.026 | measured | 1.97 ms | **19.8** | **infeasible** |
| 32 | 42.961 | measured | −17.96 ms | **−180.2** | **infeasible** |

At a realistic serving batch the 25 ms budget admits **under 20 tokens**, and at batch 32 a bare
decode step already exceeds the budget — no chunk is feasible at all. Reporting "chunk* = 32" without
that qualifier invites exactly the wrong reading.

The same measurement in **vLLM's own kernels** (streaming inter-token intervals, Qwen2.5-1.5B,
`measure_decode_step_vs_batch.py`) shows the same shape — 5.40 / 6.21 / 6.39 / 7.10 / 8.51 ms at
batch 1 / 6 / 8 / 16 / 32, i.e. **+15% by batch 6 and +58% by batch 32**. The absolute values are
*not* interchangeable with the profile's: 5.40 ms against 21.18 ms at batch 1 differs by 3.9× because
both the model (1.5B vs 8B-shaped) and the path (CUDA graphs vs transformers) differ. Only the
**relative batch penalty** transfers, which is why the tuner takes a `batch_size` and a profile for
the *same* model — mixing a `base` from one model with a `k` from another produces numbers with no
operational meaning (it would suggest a 196-token chunk for the 1.5B model; a regression test pins
this trap).

Two further consequences follow. With the shipped illustrative defaults (`base = 12.0 ms`,
`k = 0.004`) a 25 ms budget admits a 2048-token chunk; with the calibrated 8B values
(`base = 21.18 ms`, `k = 0.0997 ms/token`) the same budget admits **32 tokens** at batch 1 and
nothing at batch 8. The mechanism is simple arithmetic — a pure decode step already consumes 85% of
a 25 ms budget — but the consequence is that on this hardware a 25 ms target is close to
incompatible with chunked prefill at any useful chunk size. Loosening the target to 30–60 ms
returns 64–384.

### 3.3 KV lifecycle

Closed-form footprint (`bytes_per_token = 2 · L · H_kv · d · dtype_bytes`), paged block allocation
with recycling, and a three-tier cache (GPU → host → disk) governed by a budget watermark: swap at
≥0.85 occupancy, abort at ≥1.0. Placement is deliberately simple and inspectable: recency-based
eviction that promotes on fetch and accounts for each key once, plus a swap policy that respects
pressure rather than ignoring it.

### 3.4 Task and quality control

Outline-then-expand decomposition with checkpoint/resume, length estimation, and a degeneration
monitor whose score is the rate of repeated **character** 4-grams over a sliding window plus a
character-level "stuck" rule. The monitor is calibrated, not guessed (§5.6).

---

## 4. Implementation

`loi/` is organized one package per component (`scheduler`, `prefill_decode`, `kernel`, `taskflow`,
`kv`, `integration`), with experiments and benchmarks beside the code they exercise. Every
documented number is produced by a committed script and stored as JSON in `docs/results/`.

Reproducibility is enforced mechanically rather than promised:

- **68 regression tests** cover the scheduler invariants, the KV math, the tier behavior, the
  kernel/attention-selection agreement, the batch-aware chunk arithmetic, the pipeline, and the
  engine-benchmark harness. The count itself is asserted by the test suite
  (`test_documented_test_count_is_current`), so a stale "N tests" claim in the docs fails the build
  rather than drifting — which is exactly how an earlier 45-vs-60 inconsistency survived review.
- `scripts/run_all_experiments.py` regenerates every simulated table.
- `scripts/check_results_drift.py` fails CI when a documented number stops matching what the code
  produces. (It compares only the rendered summary, because raw JSON contains timestamps.)
- CI runs on Python 3.10 and 3.13, executes every shell script by path, and installs the package
  to prove the layout is importable — a check added after a package rename silently broke three
  `sys.path` computations that pytest's `conftest` had been masking.

---

## 5. Evaluation

### 5.1 Setup

One NVIDIA **A800 80 GB PCIe** (SM80, driver 590.48.01) unless stated. Hardware calibration uses
randomly initialized weights shaped like Llama-3-8B / Qwen2.5-1.5B / Qwen2.5-7B, justified because
decode is memory-bandwidth bound: latency depends on model *shape*, batch, and context length, not
on weight values. That justification is checked in §5.4. Engine experiments use
**vLLM 0.10.2** with torch 2.8.0+cu128 and real **Qwen2.5-1.5B-Instruct** weights.

### 5.2 Scheduling: short-request tail versus long-request starvation

**Simulation (4 × 8192-output + 32 short requests, all arriving at once; batch = 6, KV budget
8192 blocks; latencies in ms of simulated time):**

| Policy | Short P50 | Short P99 | Long P99 | Makespan |
|:---|---:|---:|---:|---:|
| v1 FCFS | 148480 | 209920 | 163840 | 210 s |
| v2 Long-output-aware | 20480 | **102400** | 250880 | 251 s |
| v3 Aging priority | 20480 | 189440 | 204800 | 205 s |
| v4 Dynamic rebalancing | 20480 | 161400 | 265260 | 265 s |

v2 cuts short-request P99 by **51.2%** and pays **53.1%** on long-request P99. Under *sustained*
pressure (2 long requests against a saturated 500-request short stream) v2 completes **0 of 2**
long requests — starvation — while v1, v3 and v4 complete both. This is why v3 exists: shortest-
remaining-first is not a scheduling policy for mixed-duration traffic, it is a policy for
short-duration traffic.

**But that trace is adversarial by construction, so we re-ran it under Poisson arrivals.** Both the
burst scenario and the starvation scenario pin arrivals to a script (everything at t=0; or one short
request every 60 steps for 30k steps) precisely so that the queue never empties. A reviewer is
entitled to ask whether the conclusion survives a real arrival process. It half does, and the half
that does not is the more interesting part. Using a steady-state Poisson mixed load (300–1500
requests, 5% long, three load levels from ~0.8 utilization to heavy overload):

| Arrival strength | v2 long requests completed | v2 long P99 vs FCFS | v2 short P99 vs FCFS |
|:---|---:|---:|---:|
| stable (~0.8 util) | 7/7 | 1.25× | 1.01× |
| near saturation | 7/7 | 1.37× | 1.02× |
| overloaded | 7/7 | **2.19×** | **0.63×** |
| overloaded, 1500-request trace | 69/69 | **1.75×** | **0.17×** |

**v2 does not starve long requests under Poisson arrivals — it inflates their tail latency, by 1.75–2.19×
under load, and buys a large short-request improvement with it (short P99 down to 0.17× of FCFS).**
A finite trace eventually drains, so the long requests do finish. Non-completion is the *limit* of
this behaviour, reached only when the waiting queue does not empty for the whole observation window —
which is what the adversarial trace constructs and what a persistently overloaded service looks like
in steady state.

So the honest statement is narrower than "v2 starves longs": **v2's failure mode is unbounded growth
of long-request latency, of which starvation is the limiting case**, and v3's aging plus forced
admission puts a ceiling on that latency. The trade-off direction is real and reproducible; the
"0 of 2" figure is the extreme end of it, not the typical case. Raw data:
`docs/results/steady_state_poisson.json`; workload generator `make_poisson_mixed_workload`;
invariant tests in `loi/scheduler/tests/test_starvation.py`.

While wiring this up we also found and fixed a silent-corruption bug: `simulator.run()` mutates the
`Request` objects it is given, so reusing one workload for a second policy makes every request
"complete" in a single step (20 ms) — plausible-looking numbers that are entirely wrong. The driver
now rejects already-consumed requests instead of returning them.

**Real engine (vLLM 0.10.2, one A800, Qwen2.5-1.5B-Instruct, `--max-num-seqs 6`,
`--max-model-len 12288`).** The same burst workload, with generation length pinned
(`ignore_eos` + `min_tokens`) so a long request is genuinely 8192 tokens. Two configurations of
the same engine, three runs each:

| Configuration | Short P50 | Short P99 | Long P50 | Long P99 | Makespan |
|:---|---:|---:|---:|---:|---:|
| `--scheduling-policy fcfs` | 56.72 ± 0.24 s | 78.43 ± 0.58 s | 64.45 ± 0.60 s | 64.45 ± 0.60 s | 78.44 ± 0.58 s |
| `--scheduling-policy priority`, short requests given lower priority values | **7.98 ± 0.06 s** | **43.21 ± 1.31 s** | 86.21 ± 0.43 s | 89.94 ± 0.49 s | 89.94 ± 0.49 s |
| Change (mean) | **−85.9%** | **−44.9%** | +33.8% | **+39.6%** | +14.7% |

Run-to-run spread is **0.06–1.3 s** against effects of **35–80 s**. The measured trade
(−44.9% short P99, +39.6% long P99) reproduces the simulated one (−51.2%, +53.1%) in direction and
magnitude on real hardware with real kernels, real batching, and a real scheduler. The engine's
static priority ordering is an *approximation* of the simulator's shortest-remaining-first policy,
not an implementation of it; absolute seconds are not comparable because the simulator's virtual
clock is not a kernel.

Two measurement pitfalls were caught here and are now regression-tested: `max_tokens` is an upper
bound, not a target (unpinned, three of four "8192-output" requests ended at 147/170/468 tokens and
the workload collapsed into 36 short requests), and vLLM's priority is *lower-value-first* (an
inverted mapping flips the sign of the result).

### 5.3 The cost of crossing a deployment boundary

Disaggregating prefill from decode charges a per-request price that does not amortize: the KV must
move. For an 8192-token request on an 8B GQA model that is **1.0 GiB**. We measured the transfer on
two topologies, against the same 173.5 s of decode:

| Path between prefill and decode workers | Bandwidth | Transfer of 1.0 GiB | Share of decode |
|:---|---:|---:|---:|
| Same host, PCIe peer-to-peer (2× A800, PCIe switch) | **23,979 MiB/s** | **0.043 s** | **0.02%** |
| Same host, staged through host memory | 12,215 MiB/s | 0.086 s | 0.05% |
| Two separate instances, public network gateway | 82.1 MiB/s | 12.5 s | **7.2%** |

The span is **~292×**. A cipher control on the inter-node path showed the gateway link, not SSH
encryption, is the constraint there (switching ciphers moved throughput by ~20%).

A single number invites the objection that it is a cherry-picked point, so the intra-host path was
swept across payload sizes (1 MiB → 1 GiB):

| Payload | 1 MiB | 4 MiB | 16 MiB | 64 MiB | 128 MiB | 256 MiB | 512 MiB | 1 GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiB/s | 16,906 | 21,772 | 23,427 | 23,894 | 23,970 | 24,010 | 24,030 | 24,038 |
| × public gateway | **206×** | 265× | 285× | 291× | 292× | 292× | 293× | 293× |

The curve saturates at **24,026 MiB/s (23.5 GB/s)** for payloads ≥256 MiB; the 1 MiB point is
latency-limited but costs 0.059 ms in absolute terms, which is irrelevant. **Even at the smallest
payload measured the intra-host path is 206× the inter-node one**, so the conclusion does not
depend on the size chosen. Raw data: `docs/results/p2p_kv_transfer_sweep.json`.

**On NVLink — measured? No, and the omission has a known sign.** The two accelerators on the
measurement host are attached through a PCIe switch (`nvidia-smi topo -m` reports `PXB`;
`nvidia-smi nvlink -s` reports *all links inactive* — these are **A800 PCIe** parts, which have no
NVLink at all). A NVLink figure therefore **could not be produced here and is not claimed**.

The direction can still be bounded from vendors' published peak bandwidths — labelled as
**spec-derived arithmetic, not measurement**:

| Interconnect (published peak, bidirectional) | 1 GiB KV | Share of 173.5 s decode |
|:---|---:|---:|
| PCIe P2P, **measured** here (A800 PCIe, PCIe switch) | 43 ms | 0.025% |
| NVLink, A800 SXM class (reduced-bandwidth variant, ~400 GB/s) | ~5.4 ms | ~0.003% |
| NVLink 3, A100 SXM class (~600 GB/s) | ~3.6 ms | ~0.002% |
| NVLink 4, H100 SXM class (~900 GB/s) | ~2.4 ms | ~0.001% |

Every published NVLink variant lands **an order of magnitude below** the measured PCIe figure, so
the qualitative conclusion — intra-host transfer is negligible against a 173-second decode — does
not depend on which datasheet number one believes. That is why the missing measurement does not
threaten the result: NVLink can only push the number further into "negligible". It remains true
that these rows are arithmetic on datasheet peaks rather than achieved bandwidth, on hardware we
could not test. Quoting a single NVLink number as if it were measured would be the dishonest
option; this table is the honest one.

What stays genuinely unmeasured — and where the conclusion does *not* follow — is a multi-node
fabric (InfiniBand/RoCE), where the binding constraint is the **latency of many small transfers**
rather than bulk bandwidth. The 1 MiB point (0.059 ms) bounds that cost *within* a host and must
not be read as a fabric number; a fabric measurement needs an RDMA-capable deployment, which the
public-gateway topology used here does not provide.

**So we measured the latency half on the path we do have.** A throughput number alone hides what
matters for chunked KV: the fixed cost of *each* transfer. Between two containers on the provider's
public gateway, over one multiplexed connection and with incompressible payloads
(`crossnode_latency.py`):

| Quantity | Measured |
|:---|---:|
| Round-trip latency per command (network, local process start subtracted) | **7.4 ms** |
| Fixed per-transfer overhead `a` (small-payload plateau) | **8.5 ms** |
| Steady-state bandwidth `bw` (from a 256 MiB transfer) | **64.4 MiB/s** |
| Crossover `a = bytes/bw` | **0.55 MiB** |

Below ~0.55 MiB a transfer is latency-bound and costs essentially the same regardless of size; above
it, bandwidth-bound. Converted to KV on an 8B GQA model:

| Chunk | Volume | Transfer | vs 21.18 ms decode step |
|:---|---:|---:|---:|
| 128 tokens | 16 MiB | 0.26 s | 12× |
| 1024 tokens (one block) | 128 MiB | 2.0 s | 94× |
| 8192 tokens (whole request) | 1.0 GiB | **15.9 s** | **751×** |

**Sharding the transfer makes it worse, not better**, because `a` is paid per chunk: the same 1 GiB
sent as 1 MiB chunks costs **24.6 s serially** versus 15.9 s in one shot, and only pipelining about
two chunks at a time recovers the difference. Any design that fragments KV across a high-latency link
must overlap transfers, not merely shrink them.

The honest boundary: this is a public SSH gateway, not RDMA. `a` includes SSH protocol overhead and
`bw` is gateway-limited, so both constants are pessimistic relative to a real fabric. That is the
right direction for a warning, but it means the *shape* of the model (a latency floor plus a
bandwidth term) transfers while the constants do not. The measurement also required incompressible
payloads: an all-zero stream let a 16 MiB transfer appear to run at 264 MiB/s and flattened the fit
to a zero intercept.

The engineering consequence is that a single published "transfer overhead" number would be
misleading in either direction:

- On a **same-host or RDMA-class fabric** the transfer is free (0.02% of decode). The
  disaggregation decision reduces entirely to how much decode time the engine recovers by removing
  prefill interference — i.e. to where the engine sits between the measured **3.41×** (serialized)
  and **1.00×** (perfectly overlapped) bounds of §5.1/P4.
- **Across a public gateway** the transfer is a real 7.2% surcharge on every request, and
  disaggregation must beat that before it pays for itself.

**A real same-host split, measured: it buys nothing on this workload.** The `P2pNcclConnector` path
first failed — both half-servers bind `kv_port + rank_offset`, and with two co-located ranks and no
proxy configured they collide on the same handshake port (`zmq.error.ZMQError: Address already in
use`); the connector exposes no extra-config key to move that port and its examples assume one rank
per node. Rather than stand up the proxy coordination service, we built the split on
`SharedStorageConnector` with the KV exchanged through `/dev/shm` (tmpfs), which needs no sockets and
no discovery — and it runs.

Two A800s, GPU0 prefill-only, GPU1 decode-only, compared against the colocated baseline with **only
the deployment variable changed** (same model, `--max-num-seqs 6`, `--max-model-len 12288`, same
prompts, same flags). Each arm discards one warm-up run and then contributes **n = 5**; the table
reports mean ± sd and a 95% confidence interval (t-distribution, n = 5, t = 2.776).

An earlier draft of this paper ran **n = 2** and claimed the split "costs ~2%". That claim did not
survive: with two samples the ± is just half the gap between the pair, and the disaggregated arm's two
runs straddled the colocated pair outright. The n = 5 re-run below is the one to believe, and it
changes the conclusion from "no gain but a small cost" to **"no measurable difference at all"**:

| Metric | Colocated (1 GPU) | Disaggregated (2 GPUs) | Change | 95% CI overlap |
|:---|---:|---:|---:|:---|
| Short P50 | 58.25 ± 2.71 s | 54.27 ± 4.26 s | −6.8% | **yes → n.s.** |
| Short P99 | 80.79 ± 2.49 s | 81.80 ± 1.14 s | +1.3% | **yes → n.s.** |
| Long P50 | 67.04 ± 2.27 s | 66.89 ± 1.64 s | −0.2% | **yes → n.s.** |
| Long P99 | 67.04 ± 2.27 s | 68.50 ± 2.41 s | +2.2% | **yes → n.s.** |
| Makespan | 80.80 ± 2.49 s | 81.80 ± 1.14 s | +1.2% | **yes → n.s.** |

**Not one metric separates at 95%.** The split neither helps nor measurably hurts: it moves nothing,
because there was nothing to move. Note also that even the previously "cleanly separated" long-P99
effect (+2.9%, non-overlapping at n = 2) collapses to +2.2% with overlapping intervals once the sample
is large enough — a compact lesson in why the n = 2 version should never have been published as a
magnitude.

Two accounting notes. First, the baseline itself moved between measurement sessions (76.18 s before a
GPU reallocation, 80.80 s after), so **all three arms in this paper are compared within a single
session** and absolute seconds are not comparable across sessions. Second, the KV handoff is genuinely
happening — the decode instance logs **180 `External Cache Hit`** events across the five runs — so "no
difference" is not "no transfer".

The handoff is genuinely happening — the decode instance logs **60 `External Cache Hit`** events and
its prefix-cache hit rate comes from the imported blocks — so "no gain" is not "no transfer". The
explanation is the repository's opening fact: **decode is 99.9% of latency**, so removing prefill
from the decode GPU can recover at most 0.1%, and only to the extent the engine was serializing
prefill against decode. vLLM at these settings is already in the measured **1.00×** (fully
overlapped) regime, so there is nothing left to recover.

**This is the sharpest result in the paper, and it cuts against our own simulation.** §5.2's
disaggregation table assumes a step ratio of 28/16 = 1.75×, i.e. it *presumes* a partially
serialized engine. On an engine that already overlaps, the same technique is a small net loss.
Disaggregation is a remedy for a serializing engine, not a default — which is exactly the decision
rule the 1.00×/3.41× bracket predicted, now confirmed end to end.

**Then where should a second GPU go? Not into disaggregation.** The same two cards are better spent
on tensor parallelism, which attacks the 99.9% instead of the 0.1%. All three arms measured in **one
session on the same physical cards**, each with a discarded warm-up and n = 5
(`engine_gpu_allocation_n5.json`):

| Allocation of 2 × A800 | Makespan | Short P99 | Long P99 | vs 1 GPU |
|:---|---:|---:|---:|---:|
| ① one GPU, colocated | 80.80 ± 2.49 s | 80.79 ± 2.49 s | 67.04 ± 2.27 s | — |
| ② two GPUs, **P/D split** | 81.80 ± 1.14 s | 81.80 ± 1.14 s | 68.50 ± 2.41 s | +1.2% (**n.s.**) |
| ③ two GPUs, **TP=2 colocated** | **64.87 ± 0.25 s** | **64.86 ± 0.25 s** | **52.67 ± 0.30 s** | **−19.7%** |

| Comparison (makespan) | Change | 95% CI |
|:---|---:|:---|
| P/D split vs one GPU | +1.2% | overlap → not significant |
| **TP=2 vs one GPU** | **−19.7%** | separated → significant |
| **TP=2 vs P/D split** | **−20.7%** | separated → significant |

**TP=2 beats the split by 20.7%**, and the mechanism is the opening fact of this paper: TP halves the
weights each GPU streams per decode step, so the 99.9% of latency shrinks; disaggregation only
relocates the 0.1% and adds a hop. The TP-versus-everything gaps (16 s against ±0.25–2.5 s intervals)
are far outside the noise, while the split-versus-single-GPU difference is not — which is exactly the
asymmetry that makes the case: the split has nothing to buy, and TP has a lot.

The regime caveat matters. This workload has 2048-token prompts against 8192-token outputs, which
puts prefill at 0.1% of the request by construction. Systems such as DistServe and Splitwise target
many *short* requests under simultaneously tight TTFT and TPOT budgets, where prefill interference is
genuinely large. So this is a measured statement about a regime — "when decode is 99.9%, the second
GPU belongs in the decode path" — not a general refutation of phase splitting.

**The TP advantage grows with the model.** Repeating the comparison on Qwen2.5-7B, each model against
its own single-GPU baseline in its own session (absolute seconds are not comparable across sessions —
the 1.5B baseline itself moved 76.18 → 80.80 s when the cards were reallocated):

| Model | Session | 1 GPU | TP=2 | Change |
|:---|:---|---:|---:|---:|
| Qwen2.5-1.5B | allocation A | 76.18 s | 62.75 s | **−17.6%** |
| Qwen2.5-1.5B | allocation B | 80.80 s | 64.87 s | **−19.7%** |
| Qwen2.5-7B | allocation A | 145.94 s | 111.88 s | **−23.3%** |

This is what the mechanism predicts: TP pays back in proportion to the weights a decode step must
stream, so a larger model gains more, whereas the fraction of time in prefill — all a split removes —
is ~0.1% at any size. The 1.5B row appears twice precisely to make the cross-session caution concrete:
the *gain* reproduces (−17.6% vs −19.7%) while the absolute baseline does not move with it. Raw data:
`engine_scale_tp_vs_split.json`, `engine_gpu_allocation_n5.json`,
`engine7b_{colocated,tp2}_r*.json`.

**The 7B split could not be measured.** vLLM 0.10.2's `SharedStorageConnector`, the only connector
that works for two co-located ranks here, fails on Qwen2.5-7B in two distinct ways: with CUDA graphs
it raises a shape mismatch (`[2, 464, 256]` against `[2, 464, 512]` — 256 = 2 KV heads × 128,
512 = 4 KV heads × 128, so it slices for the 1.5B head count), and with `--enforce-eager` it raises
`IndexError: index out of range` in `gpu_model_runner._prepare_inputs`. Two different failures in two
modes is a tooling defect, not a configuration error, and we report the gap rather than a number: the
"split buys nothing" conclusion rests on the 1.5B measurement plus the size-independent argument that
prefill is 0.1% of the request. A second attempt also had to isolate `VLLM_CACHE_ROOT` per instance —
sharing one torch-compile cache between the two half-servers made them race on artifact renames
(`FileNotFoundError ... .tmp -> ...`), which is worth knowing for anyone reproducing two engines from
one container.

A measurement-hygiene note: the first TP=2 attempt produced 99.1 s and 70.0 s (a 41% spread) because
another job on the same machine was releasing GPU memory during vLLM's memory profiling. Those runs
were discarded and repeated on an exclusively held pair of GPUs, which gave 62.2–63.2 s (±0.5 s).
Publishing the contaminated pair would have inverted the conclusion.

A measurement bug was fixed while building this: every request had previously shared one prompt
template, so the engine's prefix cache made all prefills after the first nearly free (measured hit
rate **94.5%**); each request now receives a distinct prompt (hit rate 0–48%), pinned by a
regression test. Without that fix the workload never exercises prefill.

Raw data: `docs/results/engine_disagg_ab.json`, `engine_gpu_allocation.json`,
`engine_{colocated,disagg,tp2}_r*.json`; proxy:
`loi/prefill_decode/experiments/disagg_proxy.py`.

### 5.4 Hardware calibration

| Quantity | Configuration | Measured |
|:---|:---|---:|
| prefill(2048) | batch 1 | **186.0 ms** |
| decode step | batch 1, ctx 2048 | **21.18 ms** (P95 24.85 / P99 27.40 / sd 1.25) |
| decode step | batch 8, ctx 2048 | 23.03 ms |
| decode step | batch 32, ctx 2048 | 42.96 ms |
| decode step | batch 1, ctx 8192 | 21.20 ms |
| decode + 512-token chunk prefill, serialized | batch 1 | **72.23 ms = 3.41×** |
| decode + prefill on a second CUDA stream | batch 1 | 21.29 ms = **1.00×** |
| eager attention vs SDPA | batch 8, ctx 4096 | 71.22 ms = **3.09×** |
| chunk-prefill coefficient `k` | — | **0.0997 ms/token** |

Two checks on the methodology itself. First, `k` estimated from chunk sizes (0.0997) and estimated
independently (0.0908) agree within 10%, so the affine model is not an artifact of one fit. Second,
the random-weight justification is validated: the same decode measurement with **real**
Qwen2.5-7B-Instruct weights on a second A800 gives **19.27 ms/step** (batch 1, ctx 2048), consistent
with the 21.18 ms figure for the slightly larger 8B shape — model shape, not weight values, sets
decode timing.

The eager-versus-SDPA factor of 3.09× also calibrates the kernel-degradation detector, which fires
at `observed > baseline × 2`: a real fallback clears the threshold with margin, and degradation
below 2× is invisible to it by construction.

### 5.5 KV capacity and tiering

| Model | KV/token | 8K total | Concurrent in 80 GB @ 90% |
|:---|---:|---:|---:|
| llama3-8b (GQA, 8 KV heads) | 128 KiB | 1.0 GiB | 72 |
| llama2-7b (MHA, 32 KV heads) | 512 KiB | 4.0 GiB | 18 |
| llama3-70b (GQA, 8 KV heads) | 320 KiB | 2.5 GiB | 28 |
| llama2-70b (MHA, 64 KV heads) | 2560 KiB | 20.0 GiB | 3 |

The MHA/GQA ratio is the whole table: a comparable parameter count with **4× the KV heads**
(32 vs 8) costs **4× the KV per token** (512 vs 128 KiB) and therefore 4× less concurrency.

**Is the swap policy actually worth running?** A hit rate cannot answer that: a block evicted to
host memory may never be touched again, in which case the migration was pure overhead. The
decisive quantity is the **reuse rate of swapped-out blocks** — of the blocks pushed out of the
GPU tier, what fraction is later read back. We now instrument it (by block identity, not by
per-tier events; per-tier arithmetic is diluted as blocks cascade GPU→CPU→disk and gives
non-monotonic, therefore wrong, numbers).

Given the measured costs (128 MiB block; 10.48 ms to move it over the host path at 12,215 MiB/s;
92.98 ms to recompute 1024 tokens of prefill at 0.0908 ms/token), the two options when the GPU is
full are *swap* and *drop-and-recompute*. Their expected costs cross at

```
r*  =  c_out / (2·c_recompute − c_in)  =  10.48 / (2·92.98 − 10.48)  =  5.97%
```

so **below ~6% reuse, swapping is a net loss** and recomputation is cheaper. Sweeping the workload's
locality puts the crossover where the arithmetic predicts:

| Workload locality | Blocks evicted | Read back | Reuse | Net cost, swap | Net cost, drop | Better |
|---:|---:|---:|---:|---:|---:|:---|
| 0.00 | 216 | 0 | 0.0% | 2.26 s | 0.00 s | drop |
| 0.05 | 222 | 6 | 2.7% | 1.83 s | 0.56 s | drop |
| 0.10 | 240 | 24 | 10.0% | 0.53 s | 2.23 s | **swap** |
| 0.25 | 240 | 48 | 20.0% | −1.59 s | 4.91 s | swap |
| 0.50 | 240 | 120 | 50.0% | −10.34 s | 15.62 s | swap |
| 0.90 | 240 | 222 | 92.5% | −28.84 s | 37.67 s | swap |

(Net cost is negative where swapping *saves* time relative to always recomputing.) The flip happens
between 2.7% and 10.0% reuse — consistent with the derived 6.0%. The end-to-end pipeline run lands
at **13.5% reuse** (10 of 74 migrated blocks), i.e. on the justified side, but only by ~2×; a
workload with weaker locality would make the same policy a net loss. That is the honest reading:
the policy is worth running *for this trace*, and the instrument to check it now ships.

In a simulated three-tier trace the GPU absorbs 97.8% of accesses with zero misses, but the trace is
synthetic (each request looks back two blocks, then revives its earliest block on resume), so that
hit rate characterizes the access pattern, not production traffic.

### 5.6 Quality monitoring

The degeneration score counts *character* 4-grams, so absolute values on real Chinese model output
are far below what a synthetic corpus suggests. Calibrating on real output at 1200-token segments,
4 creative-writing prompts, and running the identical procedure on two model sizes:

| Group | 1.5B P50 | 1.5B max | 7B P50 | 7B max |
|:---|---:|---:|---:|---:|
| Healthy (temp 0.9) | 0.006 | 0.016 | 0.027 | 0.044 |
| Low entropy (temp 0.2) | 0.012 | 0.059 | 0.038 | 0.156 |
| Greedy | 0.022 | 0.167 | 0.027 | 0.088 |
| Repetition-induced loop | 0.600 | 0.947 | 0.903 | 0.969 |

| Threshold | 1.5B false pos. | 1.5B detection | 7B false pos. | 7B detection |
|---:|---:|---:|---:|---:|
| 0.02 | 0% | 75% | **100%** | 92% |
| 0.05 | 0% | 50% | 0% | 67% |
| 0.10 | 0% | 42% | 0% | 42% |
| 0.25 (shipped default) | 0% | 33% | 0% | 33% |

**A threshold calibrated on one model does not transfer to another.** 0.02 is the best
zero-false-positive point for the 1.5B and flags every healthy 7B sample. The healthy baseline
itself moves with the model (P50 0.006 → 0.027, a factor of **4.5×**), so the metric's absolute
scale is a property of the model and prompt distribution rather than a constant. The band that
holds across both models is **0.05–0.10**; the shipped 0.25 behaves identically on both, at 33%
recall.

**Normalising by the model's own baseline fixes the portability of the false-positive side.**
Rather than an absolute threshold, trigger when

```
repeat_score  >  k × healthy_baseline(model)      (baseline = that model's healthy-group P50)
```

Sweeping `k` over the same two calibration sets: at **k = 3** both models give **0% false
positives**, with detection **75% (1.5B) / 50% (7B)** — against 75% / *100% false positives* for the
best absolute threshold. Every `k` from 3 to 25 is zero-false-positive on both models, whereas no
single absolute threshold is. So the specific complaint ("0.02 becomes 100% false positives on the
7B") is addressed by a one-line change plus one calibration run:

| k (relative) | 1.5B threshold | 1.5B FP | 1.5B detection | 7B threshold | 7B FP | 7B detection |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.012 | 50% | 83% | 0.054 | 0% | 67% |
| **3** | **0.018** | **0%** | **75%** | **0.081** | **0%** | **50%** |
| 5 | 0.030 | 0% | 50% | 0.135 | 0% | 42% |
| 10 | 0.060 | 0% | 42% | 0.270 | 0% | 33% |

What this does **not** fix, and what the reviewer is right about: the score is still a *character
4-gram* statistic. It detects **literal** repetition; semantic drift — text that stays fluent and
non-repetitive but wanders off the topic, or contradicts itself — is invisible to it at any
threshold. §5.7 reports what happened when we implemented the obvious remedy.

Raw data: `docs/results/quality_relative_threshold.json`; scan:
`loi/taskflow/experiments/relative_threshold_scan.py`.

### 5.7 Semantic entropy: implemented, and why it does not substitute here

The obvious remedy for that gap is semantic entropy: sample N continuations, cluster them by
**bidirectional entailment** (equivalent iff each entails the other), and take the entropy of the
cluster distribution. We implemented it (`measure_semantic_entropy.py`) and report the outcome
including where it fails.

**A built-in control is what makes the result trustworthy.** Greedy decoding is deterministic, so
replicating one greedy sample N times must collapse to **one** cluster with **H = 0**. The first run
did not: identical strings were scattered into 8 clusters, because the equivalence oracle refused to
call identical text equivalent. That control is the reason we did not publish a saturated metric as a
finding.

**The oracle self-test, and its verdict.** Before use, three probes run — identical text, a
near-paraphrase, and unrelated text. A usable equivalence oracle must satisfy
`identical ≫ unrelated`:

| Probe, 200-token Chinese, off-the-shelf multilingual XNLI | entailment probability |
|:---|---:|
| identical text vs itself | **0.143** |
| near-paraphrase | 0.019 |
| unrelated text | 0.017 |
| gap (identical − unrelated) | **0.127** |

Identical text scoring 0.14 against unrelated at 0.02 leaves no room to place a threshold, so the run
is recorded with `trustworthy: false` and **we do not report the resulting entropies as a table**.
A table would confer on them a standing they have not earned: those numbers are readings from a
broken ruler, and a reader skimming figures would take them for measurements. The only number worth
quoting from that run is the control — healthy 0.889 against degenerate 0.868, a **1.02×**
difference, where the character 4-gram metric separates the *same two groups* by **194×**. One line,
not a table.

**The deeper reason is regime mismatch, not a weak oracle.** Semantic entropy was designed for *short
factual answers*, where correct responses collapse into a few semantic clusters. For 200-token
open-ended creative continuations at temperature 0.9, **every sample is legitimately different** —
high semantic entropy is the correct reading of healthy output, not a symptom of degeneration. Even a
perfect entailment oracle would give H ≈ 1 for the healthy group here, so the metric cannot serve as
an alarm in this regime: it measures *diversity*, and diversity is exactly what this workload wants.

The honest conclusion: the reviewer's diagnosis stands — character 4-grams cannot see semantics — but
the proposed remedy does not transfer to long-form generation. It needs either the short-answer regime
it was designed for, or a different construct entirely (checking output against a stated outline or
facts is a task-specific criterion, not a generic detector). This section is a negative result about
the remedy, not a defense of the existing metric. Raw data:
`docs/results/semantic_entropy.json`; tests: `loi/taskflow/tests/test_semantic_entropy.py`.

---

## 6. Related work

Continuous batching and iteration-level scheduling were established by **Orca** [1] and are
implemented in **vLLM** [2] via PagedAttention, which solves KV fragmentation and is the substrate
our KV planning assumes. **Sarathi-Serve** [3] shows that chunked prefills smooth the
prefill/decode interference we measure as a 3.41× serialized cost; our contribution is to measure
that cost on a specific workload and to show that the *overlapped* implementation removes it
entirely (1.00×), which bounds the achievable benefit of any decoupling scheme.

Prefill/decode disaggregation is pursued by **DistServe** [4] and **Splitwise** [5], and at
datacenter scale by **Mooncake** [6]. Those systems optimize goodput and pool utilization across a
cluster; our result complements them by measuring the transfer cost that any such design pays, on
two very different fabrics, and showing that the answer changes by ~300× — a factor large enough
that cluster-level conclusions cannot be transferred to a single-node deployment or vice versa.

Attention kernels follow **FlashAttention** [7]; our kernel-selection and degradation-detection
work is a small operational layer over that family, and its 3.09× eager/SDPA factor is the
practical reason the layer exists.

What we do *not* claim to advance is the theory of scheduling or of KV management. The contribution
is measurement discipline: every parameter calibrated, every claim labeled by provenance, and the
central scheduling claim verified against a real engine rather than left as a simulation.

---

## 7. Limitations

- **Single GPU, single model, single workload shape** for the engine experiments: one A800,
  Qwen2.5-1.5B-Instruct, 4×8192 + 32-short burst. n=3 per configuration; spread (0.06–1.3 s) is far
  below the effects (35–80 s), but these magnitudes are solid *for this hardware and workload*,
  not universal constants.
- **The same-host split ran, but only over tmpfs.** The disaggregated arm exchanges KV through
  `/dev/shm` rather than RDMA, so it measures the *scheduling structure* (dedicated prefill GPU) and
  not the interconnect. The ~2% loss is therefore attributable to the extra hop and the storage
  handled transfer; an RDMA-connected split would pay less. What the experiment does establish is
  the more important half: on an engine already in the 1.00× overlap regime there is no decode time
  to win back, whatever the interconnect.
- **No NVLink measurement.** The measurement host exposes two A800s over a PCIe switch with all
  NVLink links inactive, so NVLink could not be exercised. The PCIe number is a conservative stand-in
  (NVLink would be faster), but "not measured here" is not "measured to be smaller". A multi-node
  InfiniBand/RoCE fabric is likewise unmeasured, and that is where small-transfer latency — not bulk
  bandwidth — is the binding constraint.
- **The inter-node link was measured over a public SSH gateway**, one provider, one day. It bounds
  transfer cost from above for that topology; it is not a property of KV transfer in general.
- **Swap economics rest on one trace family.** The reuse-rate instrument and the 6.0% break-even are
  derived from measured transfer and prefill costs, but the reuse rates themselves come from a
  synthetic locality sweep; the end-to-end pipeline's 13.5% is a single workload. Real traffic has
  temporal structure (session resumption, tool-call round trips) that this sweep does not model, so
  the *instrument* is the deliverable and the *number* is a starting point.
- **Quality calibration** used 1200-token segments, 4 Chinese creative-writing prompts, and
  induced rather than organic degeneration. **Semantic degeneration — drift that stays fluent and
  non-repetitive — is invisible to a character 4-gram statistic at any threshold.** We implemented
  the natural remedy (§5.7) and it did not work here: the off-the-shelf NLI oracle fails an
  identical-text self-test (entailment 0.14 vs 0.02 for unrelated), and more fundamentally the
  metric measures *diversity*, which is healthy in open-ended creative generation. So
  "semantic drift is uncovered" remains true, and now has a recorded negative result behind it
  rather than a suggestion. The relative-threshold result in §5.6 fixes *portability across
  models*, not *coverage of failure modes*.
- **The simulator models scheduling, not kernels.** Its absolute latencies are properties of its
  model; only relative comparisons under identical assumptions carry over, which is precisely what
  §5.2 tests.
- **The library ships illustrative defaults** (`base_decode_ms = 12.0`, `k = 0.004`) to keep the
  analytical core dependency-free. The cost of that decision is the 25× coefficient gap and the
  64× chunk-size shift documented in §3.2; users must opt in to calibration via
  `ChunkedPrefillTuner.from_gpu_profile()`.

---

## 8. Reproducibility

Everything in this paper is regenerable from the repository:

| Claim | Artifact |
|:---|:---|
| Simulated tables (§5.2, §5.5) | `scripts/run_all_experiments.py` → `docs/results/experiment_results.json` |
| Rendered summary | `scripts/render_results_md.py` → `docs/results/summary.md` |
| Drift guard | `scripts/check_results_drift.py` (fails CI on mismatch) |
| Hardware calibration (§5.4) | `loi/prefill_decode/experiments/profile_real_gpu.py` → `docs/results/gpu_profile.json` |
| Interleave bounds | `loi/prefill_decode/experiments/measure_overlap_streams.py` → `docs/results/overlap_streams.json` |
| Link costs (§5.3) | `measure_p2p_kv_transfer.py` (`--sweep`), `measure_crossnode_link.py` → `p2p_kv_transfer.json`, `p2p_kv_transfer_sweep.json`, `crossnode_link.json` |
| Engine comparison (§5.2) | `loi/scheduler/benchmarks/compare_engine_scheduling.py` → `docs/results/engine_variance.json` |
| Same-host P/D split (§5.3) | `disagg_proxy.py` + `SharedStorageConnector` over `/dev/shm` → `engine_disagg_ab.json`, `engine_{colocated,disagg}_r{1,2}.json` |
| Quality calibration (§5.6) | `calibrate_quality_threshold.py` → `quality_threshold{,_7b}.json`; `relative_threshold_scan.py` → `quality_relative_threshold.json` |
| Swap economics (§5.5) | `loi/kv/experiments/measure_swap_reuse.py` → `swap_reuse.json` |
| Semantic entropy (§5.7) | `loi/taskflow/experiments/measure_semantic_entropy.py` → `semantic_entropy.json` |
| Engine environment itself | `docs/repro_environment.md` — exact stack, install recipe, and the eight failure signatures (transformers pin, compile-cache race, connector port collision, memory-profiling assertions) |

Test suite: `python -m pytest` → **68 passed**. Every table in the README is tagged *simulated*,
*analytic*, *measured*, or *executed*, and the repository ships no number whose provenance is
unstated.

---

## References

Bibliographic details below were checked against arXiv abstract pages and the publishers'
records. Where a paper exists both as a venue publication and as a preprint, both are given.

[1] G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, B.-G. Chun. *Orca: A Distributed Serving System
for Transformer-Based Generative Models.* **OSDI 2022**, pp. **521–538**, USENIX Association,
ISBN 978-1-939133-28-1.
&nbsp;· [USENIX page](https://www.usenix.org/conference/osdi22/presentation/yu) ·
[PDF](https://www.usenix.org/system/files/osdi22-yu.pdf) — no arXiv version.

[2] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica.
*Efficient Memory Management for Large Language Model Serving with PagedAttention.*
**SOSP 2023**; **arXiv:2309.06180**.
&nbsp;· [arXiv](https://arxiv.org/abs/2309.06180) ·
[DOI](https://doi.org/10.48550/arXiv.2309.06180)

[3] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, R. Ramjee.
*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* **OSDI 2024**;
**arXiv:2403.02310**.
&nbsp;· [arXiv](https://arxiv.org/abs/2403.02310) ·
[DOI](https://doi.org/10.48550/arXiv.2403.02310)

[4] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, H. Zhang. *DistServe:
Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.*
**OSDI 2024**; **arXiv:2401.09670**.
&nbsp;· [arXiv](https://arxiv.org/abs/2401.09670) ·
[USENIX PDF](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf)

[5] P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, R. Bianchini. *Splitwise:
Efficient Generative LLM Inference Using Phase Splitting.* **ISCA 2024**;
**arXiv:2311.18677** (preprint title: "…using phase splitting").
&nbsp;· [arXiv](https://arxiv.org/abs/2311.18677) ·
[DOI 10.1109/ISCA59077.2024.00019](https://doi.org/10.1109/ISCA59077.2024.00019)

[6] R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, W. Zheng, X. Xu. *Mooncake: A KVCache-centric
Disaggregated Architecture for LLM Serving.* **arXiv:2407.00079**.
&nbsp;· [arXiv](https://arxiv.org/abs/2407.00079) ·
[DOI](https://doi.org/10.48550/arXiv.2407.00079)

[7] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient
Exact Attention with IO-Awareness.* **NeurIPS 2022**; **arXiv:2205.14135**.
&nbsp;· [arXiv](https://arxiv.org/abs/2205.14135) ·
[NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html)
