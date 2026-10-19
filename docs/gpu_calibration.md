# Real-GPU calibration: replacing assumed constants with measured values

The repository's scheduling and KV simulations rest on a handful of **assumed constants**.
This document measures them on real hardware and records which conclusions hold and which
the measurements revise.

- Hardware: **NVIDIA A800 80GB PCIe**, torch 2.8.0+cu128, CUDA 12.8, Python 3.12.3
- Model: Llama-3-8B shape (32 layers / 32 heads / 8 KV heads / head_dim 128, fp16, 8.03B parameters)
- Raw measurements: `docs/results/gpu_profile.json`
- Profiling script: `loi/prefill_decode/experiments/profile_real_gpu.py`

## Method: why random weights are sufficient

A decode step is **memory-bandwidth bound** — every step streams the full 16 GiB of weights
plus the KV cache out of HBM, and the arithmetic units stay far from saturated. Step latency
is therefore determined by model **shape** (layers / heads / head_dim / dtype), batch size,
and context length, not by weight values. A same-shape model with random initialization
calibrates timing, with no need to download tens of GB of real weights.

> Boundary: this holds while memory traffic scales with shape. A different dtype (fp8/int4),
> a different attention implementation, or a GPU with different memory bandwidth requires
> re-running the calibration.

## Measurements

The table summarizes the headline entries; the full record, including percentiles and step
counts, is in `docs/results/gpu_profile.json` (for example
`measurements.decode_pure.batch1.p50_ms`).

| Quantity | Configuration | Measured |
|---|---|---|
| prefill(2048) | batch=1 | **186.0 ms** |
| decode step | batch=1, ctx=2048 | P50 **21.18 ms** (P95 24.85 / P99 27.40 / sd 1.25) |
| decode step | batch=8, ctx=2048 | 23.03 ms |
| decode step | batch=32, ctx=2048 | 42.96 ms |
| decode step | batch=1, **ctx=8192** | 21.20 ms |
| decode + 512-token chunked prefill (serialized) | batch=1, ctx=2048 | **72.23 ms = 3.41× pure decode** |
| decode + prefill on a second CUDA stream | batch=1, ctx=2048 | 21.29 ms = **1.00×** |
| eager instead of sdpa | batch=8, ctx=4096 | 71.22 ms = **3.09× sdpa** |

**Cross-check on a real model, different machine.** The table above uses randomly
initialized weights. To confirm that is a valid method, the same decode measurement was run
with **real Qwen2.5-7B-Instruct weights on the second A800**: **19.27 ms/step** (P50, batch 1,
ctx 2048; raw data `docs/results/decode_step_7b.json`). That is consistent with the 8B-shape
figure of 21.18 ms — the 7B has ~5% fewer parameters and decodes ~9% faster — confirming that
decode timing is set by model shape and can be calibrated without downloading real weights.

## Comparison with the simulation's assumed parameters

| Parameter | Simulation value | Measured | Delta | Reading |
|---|---:|---:|---:|---|
| decode step (`virtual_clock.step_ms`) | 20 ms | 21.18 ms | +5.9% | Confirmed |
| prefill(2048) | 180 ms | 186.0 ms | +3.3% | Confirmed |
| interleaved / pure-decode ratio | 1.75× | 3.41× | **+94.8%** | Raised to 3.41× (serialized upper bound) |
| chunked-prefill coefficient `k` | 0.004 | **0.0997** | **24.9×** | Revised by 24.9× |
| chunked-prefill `base_decode_ms` | 12 ms | 21.18 ms | +76.5% | Revised upward |
| kernel-degradation factor (`FallbackDetector`) | 4× | 3.09× | −23% | Right order of magnitude; 3.09× measured |

Reproduce (requires a GPU plus torch and transformers; not available in CI):

```bash
cd loi/prefill_decode/experiments
python profile_real_gpu.py --out ../../../docs/results/gpu_profile.json
cd ../../.. && python scripts/recalibrate_from_gpu_profile.py
```

## Findings

### 1. The scheduling simulation's time scale is accurate

`step_ms = 20ms` sits 5.9% from the measured 21.18 ms, and every scheduling result is a
**relative comparison** (v1 vs v2 vs v3 vs v4), so headline numbers such as
"short-request P99 −51.2%" are unaffected.

### 2. Calibrating against real hardware moves the recommended chunk size from 2048 to 32

The library model `decode_step_ms(chunk) = 12 + 0.004 × chunk` predicts that raising chunk
from 32 to 2048 moves a step from 12.13 ms to 20.19 ms. The measured coefficient is far
larger: each additional prefill token costs a step about **0.0997 ms** (the prefill total
spread across its tokens; an independent estimate gives 0.0908 ms). At chunk=2048 the
measured step is roughly **225 ms**, not 20 ms.

Re-running the tuner with measured parameters
(`scripts/recalibrate_from_gpu_profile.py`):

| Decode step target | Optimal chunk | Predicted step | Feasible |
|---:|---:|---:|:--|
| 25 ms | **32** | 24.37 ms | yes |
| 30 ms | 64 | 27.56 ms | yes |
| 40 ms | 160 | 37.13 ms | yes |
| 60 ms | 384 | 59.47 ms | yes |

**The same 25 ms budget lands on chunk=32 under hardware calibration and chunk=2048 under the
simulation defaults — a 64× difference.** A deployment configured from the defaults would run
about an order of magnitude slower per decode step than planned.
`ChunkedPrefillTuner.from_gpu_profile()` loads the measured parameters directly, so production
deployments adopt hardware-calibrated values while the library keeps dependency-free example
defaults.

**Why the answer is 32, spelled out** (so the 64× gap reads as arithmetic rather than a units
slip). The budget is spent in two parts:

```text
target                        25.0 ms
- pure decode step           -21.18 ms      # already 85% of the budget
= left for prefill              3.82 ms
÷ cost per prefill token        0.0997 ms/token
= largest chunk that fits         38 tokens  ->  scanned in steps of 32  ->  chunk = 32

check at chunk = 2048:   21.18 + 0.0997 × 2048 = 225.4 ms   (9.0× the 25 ms budget)
```

Two consequences follow directly:

- The result is dominated by `base_decode_ms`, not by the choice of `k`. With a pure decode
  step of 21.18 ms, only ~15% of a 25 ms budget is available for prefill at all, so *no*
  chunking coefficient would make chunk=2048 fit. The library defaults land on 2048 only
  because their `base_decode_ms = 12 ms` leaves 13 ms — more than half the budget.
- Because the model is a line anchored at the measured chunk=512 point, chunk=32 is a
  short extrapolation: real small chunks carry fixed per-kernel launch overhead that a linear
  model does not capture, so the true step at chunk=32 is likely a little above 24.4 ms. The
  engineering reading is therefore not "use chunk=32" but "a 25 ms per-step target is close to
  incompatible with chunked prefill on this hardware" — loosen it and the tuner returns
  64/160/384, or tighten it and it reports `feasible=False`.

> This is what the `feasible` flag on `tune()` reports: tighten the target further (24 ms, for
> instance) and it states that no chunk meets the budget instead of returning an
> unreachable one.

### 3. Disaggregation is worth more than the simulation assumes

`compare_disaggregated.py` assumes 28 ms interleaved vs 16 ms disaggregated (1.75×). The
measured serialized interleave is **3.41×** pure decode. Mind the measurement boundary:

- This measurement runs decode and chunked prefill **serially** within one step, which is an
  **upper bound**;
- A production serving engine overlaps the two (prefill is compute-dense, decode is
  memory-dense): with the prefill on a second CUDA stream the cost is **1.00×**, so the real
  penalty falls between 1.0× and 3.41×.

"Disaggregated deployment holds the decode cadence steady" therefore holds, and is worth more
than the original 1.75× implied — but measure the multiplier on your own engine rather than
quoting 3.41× directly.

### 4. At batch=1, decode step latency is flat in context length

21.18 ms at ctx=2048, 21.20 ms at ctx=8192 — essentially unchanged.

Reason: of the per-step memory traffic, weights account for 16 GiB while an 8K context's KV
cache is 1 GiB (8 KV heads under GQA); KV growth is absorbed by the fixed weight cost.

This directs optimization effort:

- **"Longer context means slower steps" does not hold at batch=1**, so long-context
  performance is not attributable to per-step compute. Real degradation comes from KV traffic
  and memory-bandwidth contention once batch grows (batch=32 measures 42.96 ms, 2.03× batch=1).
- KV optimization pays off in **memory capacity and concurrency limits** (see the KV capacity
  table in `docs/results/summary.md`: 1.0 GiB per 8K request, 72 concurrent requests on one
  GPU), not in per-step latency.

### 5. The kernel-degradation threshold is well placed

Falling back to the eager implementation grows a step to **3.09×** (assumed 4×).
`FallbackDetector` triggers on `observed > baseline × 2`, so 3.09× clears the threshold with
margin → **detected**. The same arithmetic defines its blind spot: degradation under 2× stays
under the threshold, and real kernel degradation of this kind lands in the 3× range.

---

# Part 2: Calibrating the quality monitor's threshold on real model output

`QualityMonitor`'s default `repeat_threshold=0.25` previously had a single reference point,
**0.212**, measured on a **synthetic** corpus that is repetitive by construction. Real model
output is the sound basis for calibration.

The threshold is therefore recalibrated on a **real model**: Qwen2.5-1.5B-Instruct, 1200
tokens per segment, 4 Chinese creative-writing prompts, 4 sampling configurations. Raw data:
`docs/results/quality_threshold.json`; script:
`loi/taskflow/experiments/calibrate_quality_threshold.py`.

| Group | Configuration | repeat_score P50 | max | Flagged at 0.25 |
|---|---|---:|---:|---:|
| `healthy_temp0.9` | normal sampling | **0.006** | 0.016 | 0/4 |
| `low_entropy_temp0.2` | low-temperature sampling | 0.012 | 0.059 | 0/4 |
| `greedy` | greedy decoding | 0.022 | 0.167 | 0/4 |
| `loop_bait` | `repetition_penalty=0.85` (**rewards** repetition; reliably induces repeat loops) | **0.600** | 0.947 | **4/4** |
| `syn_repeat_sentence` | synthetic control: one sentence repeated 90 times | 0.989 | — | 1/1 |

Threshold scan (healthy group N=4, degenerate group N=12):

| Threshold | Healthy-group false positives | Degenerate-group detection rate |
|---:|---:|---:|
| 0.02 | 0% | 75% |
| 0.05 | 0% | 50% |
| 0.10 | 0% | 42% |
| 0.25 (current default) | 0% | 33% |

## Second model: does the result transfer?

The identical procedure was then re-run on **Qwen2.5-7B-Instruct** on a second machine, to
test whether a threshold calibrated on one model transfers to another. Raw data:
`docs/results/quality_threshold_7b.json`.

| Group | 1.5B P50 | 1.5B max | 7B P50 | 7B max |
|---|---:|---:|---:|---:|
| `healthy_temp0.9` | **0.006** | 0.016 | **0.027** | 0.044 |
| `low_entropy_temp0.2` | 0.012 | 0.059 | 0.038 | 0.156 |
| `greedy` | 0.022 | 0.167 | 0.027 | 0.088 |
| `loop_bait` | **0.600** | 0.947 | **0.903** | 0.969 |

| Threshold | 1.5B false pos. | 1.5B detection | 7B false pos. | 7B detection |
|---:|---:|---:|---:|---:|
| 0.02 | 0% | 75% | **100%** | 92% |
| 0.05 | 0% | 50% | 0% | 67% |
| 0.10 | 0% | 42% | 0% | 42% |
| 0.25 (default) | 0% | 33% | 0% | 33% |

**A threshold tuned on one model does not transfer to another.** 0.02 is the best
zero-false-positive point for the 1.5B, and applying it to the 7B flags *every* healthy
sample — a 100% false-positive rate. The healthy baseline itself moves with the model
(0.016 → 0.044), so this metric's absolute scale is a property of the model and prompt
distribution rather than a constant. The band that holds across both models is
**0.05–0.10**: zero false positives on both, catching 50–67% of the degenerate set. The
default 0.25 behaves identically on both (33% detection, no false positives).

The larger model also degenerates *harder* when repetition is rewarded (0.903 vs 0.600
median), and the `stuck` rule again never fired (0/16 on both).

## Findings

**1. The 0.25 default is a high-precision operating point: it catches unambiguous loops and
leaves milder degeneration to a lower threshold**

0.25 catches 100% of `loop_bait`-style true loops (0.60–0.95). `greedy` (max 0.167) and
`low_entropy` (max 0.059) — the more common degeneration modes — sit below it, with 0 of 8 of
those samples flagged. The default is precisely tuned for clear loops and pairs naturally with
0.05–0.10 when milder degeneration must also be caught.

**2. Real output operates on a different scale from the synthetic reference point**

On 1200-token segments of real model output the repeat rate is **0.006–0.016**, 10–40× below
the repository's 0.212 reference point, which came from synthetic text. That gap is why 0.25
reads as safe: it sits in the wide **empty band** between healthy output (≤0.016) and true
loops (≥0.60).

**3. 0.05–0.10 is the range this data supports for catching milder degeneration**

The healthy group's maximum is 0.016, so 0.05 leaves roughly 3× headroom with false positives
still at 0%, while covering about half the `greedy` samples up to 0.167. The calibration set
is small (4 healthy samples), so treat 0.05 as a starting point and re-run the script on your
own production text before adopting it.

**4. The `stuck` rule tests character-level repetition**

`_is_stuck` fires when the last 16 tokens hold ≤2 distinct values. `check()` receives a
**character** sequence, so the rule requires ≤2 distinct characters across 16 consecutive
characters (the "aaaa…" pathology). Even `loop_bait` never triggered it (stuck rate 0/16),
because real degeneration here is **phrase-level** rather than character-level. The n-gram
repeat rate carries the detection; `stuck` covers the character-level case specifically.

**5. The metric is language-dependent**

The score counts **character** 4-grams. Four-character combinations are highly specific in
Chinese, so repeat rates are naturally low; in English, fragments such as `"the "` and
`"tion"` recur constantly, and the same text scores noticeably higher. **Re-calibrate per
language** rather than reusing Chinese thresholds.

---

# Part 3: the cross-node link that disaggregation has to move KV over

`compare_disaggregated.py` models the disaggregated case with an assumed prefill cost of
200 ms and the note *"slightly slower: KV crosses nodes"*. That was never quantified, and
it matters more than the other assumptions here, because a disaggregated deployment pays it
**per request, on every request** — it does not amortize the way decode does.

A single 8192-token request on an 8B GQA model carries **1.0 GiB** of KV. Moving that
between two hosts is a property of the link, so we measured the link directly.

Method: the two hosts are separate A800 instances; container IPs are not routable across
hosts, so the path goes through the provider's public SSH gateway. The script drives a
stream both directions between the instances and reports connection round-trip time,
throughput, and a cipher control.

| Quantity | Measured |
|---|---:|
| Connect round-trip (SSH handshake included, median of 5) | **178 ms** |
| Throughput prefill-node → decode-node | 73.4 MiB/s |
| Throughput decode-node → prefill-node | 72.5 MiB/s |
| Best case with `aes128-gcm` | **82.1 MiB/s** |
| Spread across ciphers | 19.9% |

The cipher control settles what is being measured: switching between `aes128-gcm` (82.1
MiB/s) and `chacha20-poly1305` (65.8 MiB/s) moves throughput by ~20%, so SSH crypto
accounts for a minority of the cost and the **gateway link is the dominant constraint**
(roughly 0.6 Gbps effective). A production deployment on RDMA or a direct data path would
be substantially faster, so treat these figures as an upper bound on transfer time for
this topology.

Converting to the decision that actually matters:

| KV payload | Transfer at 82.1 MiB/s |
|---|---:|
| 2048-token request, 8B GQA (256 MiB) | 3.1 s |
| **8192-token request, 8B GQA (1.0 GiB)** | **12.5 s** |
| 2048-token request, 1.5B GQA (56 MiB) | 0.7 s |
| 8192-token request, 1.5B GQA (224 MiB) | 2.7 s |

An 8192-step decode of that same request takes ~173.5 s, so the transfer is **7.2% of the
decode time** — equivalent to running ~590 extra decode steps.

**But that number is a property of the gateway, not of disaggregation.** Repeating the same
measurement inside a single host, between two A800s connected through a PCIe switch
(`loi/prefill_decode/experiments/measure_p2p_kv_transfer.py`), changes the answer by nearly
three orders of magnitude:

| Path between the prefill and decode workers | Bandwidth | Transfer of 1.0 GiB | Share of 173.5 s decode |
|---|---:|---:|---:|
| Same host, PCIe P2P (`cudaDeviceCanAccessPeer` = true both ways) | **23,979 MiB/s** | **0.043 s** | **0.02%** |
| Same host, staged through pinned host memory | 12,215 MiB/s | 0.086 s | 0.05% |
| Two separate instances, public SSH gateway | 82.1 MiB/s | 12.5 s | 7.2% |

Raw output: `docs/results/p2p_kv_transfer.json`. The same-host path is **~292×** faster, so
the earlier single-number decision rule (">7.2%") described one topology and was too strong
to generalize. The corrected form:

- **Same host / RDMA-class fabric**: the transfer is effectively free (0.02% of decode). The
  question reduces entirely to how much decode time the engine recovers by separating
  prefill — i.e. to where the engine sits between the measured **1.00×** and **3.41×** bounds.
- **Across nodes over a public gateway**: the transfer is a real **7.2%** surcharge on every
  request, and disaggregation has to beat that.

So the practical ordering is: measure *your* link, then decide. Both measurements are
committed and re-runnable; the ratio between them (≈300×) is the reason a single published
number would have been misleading in either direction.

Reproduce with `loi/prefill_decode/experiments/measure_crossnode_link.py` (inter-node) and
`loi/prefill_decode/experiments/measure_p2p_kv_transfer.py` (intra-host); raw output in
`docs/results/crossnode_link.json` and `docs/results/p2p_kv_transfer.json`.

---

# Part 4: end-to-end scheduling comparison on a real engine

Parts 1–3 calibrate the simulator's *parameters*. They do not show that the effect the
simulator predicts survives contact with a real serving engine, whose scheduler, kernels and
batching policy the simulator does not model. This part does that.

Setup: **vLLM 0.10.2**, torch 2.8.0+cu128, one A800 80 GB, `Qwen2.5-1.5B-Instruct`,
`--max-num-seqs 6`, `--max-model-len 12288`, chunked prefill on by default. The workload is
the simulator's burst workload — 4 requests pinned to 8192 output tokens plus 32 requests of
256/512/1024/2048, all submitted simultaneously. Two configurations of the same engine:

| Configuration | Short P50 | Short P99 | Long P50 | Long P99 | Makespan |
|---|---:|---:|---:|---:|---:|
| `--scheduling-policy fcfs` | 56.72 ± 0.24 s | 78.43 ± 0.58 s | 64.45 ± 0.60 s | 64.45 ± 0.60 s | 78.44 ± 0.58 s |
| `--scheduling-policy priority` (short requests → lower priority values) | **7.98 ± 0.06 s** | **43.21 ± 1.31 s** | 86.21 ± 0.43 s | 89.94 ± 0.49 s | 89.94 ± 0.49 s |
| Change (mean) | −85.9% | **−44.9%** | +33.8% | **+39.6%** | +14.7% |

Three runs per configuration. Run-to-run spread is 0.06–1.3 s against effects of 35–80 s, so
the direction and magnitude are well outside the noise.

Against the simulator's prediction for the same step (v1 → v2: short P99 −51.2%, long P99
+53.1%), the real engine reproduces **both the direction and the rough magnitude** of the
trade. The absolute seconds are not comparable — the simulator's virtual clock is not vLLM's
kernel — and the engine's static-priority policy is an *approximation* of the simulator's
shortest-remaining-first ordering, not an implementation of it.

Raw data: `docs/results/engine_fcfs.json`, `docs/results/engine_priority.json`. Driver:
`loi/scheduler/benchmarks/compare_engine_scheduling.py` (drives any OpenAI-compatible
server; three regression tests pin the workload shape and priority mapping to the
simulator's conventions).

Two failure modes this run surfaced, both now regression-tested:

1. **`max_tokens` is an upper bound, not a target.** Without pinning the length
   (`ignore_eos` + `min_tokens`), the model ended three of the four "8192-output" requests
   after 147, 170 and 468 tokens with `finish_reason=stop`. The workload silently collapsed
   into 36 short requests and the comparison became meaningless. Every serving benchmark
   needs explicit length control.
2. **vLLM's priority is lower-value-first.** An inverted mapping turns the priority arm into
   long-request-first; the first attempt produced short P50 69.25 s vs 57.93 s — i.e. the
   *opposite* sign — and would have been reported as "priority scheduling makes tail latency
   worse" if the direction had not been checked against `vllm serve --help`.

Caveats: one model, one GPU, one workload shape. n=3 per configuration with a spread of
0.06–1.3 s against effects of 35–80 s; treat the magnitudes as solid for *this* hardware and
workload, not as universal constants.

**Real prefill/decode disaggregation: attempted, did not come up.** Both half-servers start
under vLLM 0.10.2's `P2pNcclConnector` with a matching `kv_connector_extra_config.http_port`,
but the second rank fails at `zmq.error.ZMQError: Address already in use` on the connector's
handshake port when both ranks share a host. The in-tree connector exposes no config key for
that port (`get_from_extra_config` accepts only `proxy_ip`, `proxy_port`, `mem_pool_size_gb`,
`send_type`, `nccl_num_channels`), and vLLM's documented P/D examples assume one rank per
node. So no end-to-end split number is reported. The transfer cost such a split would pay on
this hardware is measured directly in Part 3 (23,979 MiB/s over PCIe P2P).

## Scope and limitations

- **Production serving engine**: Part 4 now covers scheduling behaviour inside vLLM. Part 1's
  interleaving penalty is still measured on transformers' `sdpa` path (serialized, and
  overlapped across two CUDA streams) rather than inside the engine's own scheduler;
  `loi/prefill_decode/experiments/measure_interleave_vllm.py` reads per-token arrival
  intervals from the streaming API and will produce an in-engine figure on any working stack.
- **Single GPU model point**: one A800 per node; no cross-generation data.
- **Cross-node link**: measured through a public SSH gateway rather than RDMA/direct, and over
  one provider's network on one day. It bounds the transfer cost from above; it is not a
  property of KV transfer in general.
- **Calibration sample size**: 4 healthy samples. A production threshold needs dozens of
  samples plus your own traffic. Coverage is also limited to 1200-token segments; longer
  generations (8K) can degenerate differently.
- **Real degeneration data**: `loop_bait` is induced repetition. Semantic drift without
  literal repetition is invisible to this metric and needs a semantic criterion.
