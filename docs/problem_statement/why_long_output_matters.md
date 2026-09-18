# Why Long-Output Inference Deserves Its Own Optimization Effort

## Business value

Long-form generation is becoming a core differentiator for LLM products:

- **Creative writing**: novels, screenplays, long-form chapters (4K–32K tokens)
- **Professional documents**: research reports, legal opinions, technical whitepapers
- **Long-horizon agents**: multi-step reasoning + tool calls + a long final answer

These workloads rarely have short inputs (2K context) and they ask for much longer
outputs (8K+), so their load profile looks nothing like the early "short chat Q&A" case.

## The technical challenge: why "just raise max_tokens" doesn't work

1. **The latency structure changes.** With short outputs, prefill dominates. With long
   outputs, decode runs for hundreds or thousands of steps, so accumulated decode
   latency is what matters, and every step is affected by the other requests in the batch.

   Measured (`docs/results/summary.md`): at 2048 in / 8192 out,
   **decode accounts for 99.9% of total latency** while prefill accounts for just 0.1%.
   Driving prefill to zero would cut total latency by 0.1%.

2. **KV cache becomes the primary resource.** A single 8K-output request can hold 16×
   the KV footprint of a 512-output request, and it pins that memory for a long time,
   crowding out cache for other requests.

   Measured (`loi/kv/experiments/kv_capacity_scan.py`, single 80 GB GPU):
   an 8K request on llama3-8b occupies **1.0 GiB** with a concurrency ceiling of 72;
   llama2-7b (no GQA) occupies **4.0 GiB** with a ceiling of only 18; 32 concurrent
   8K requests total **32 GiB**, which only a three-tier cache with offloading can absorb.

3. **Tail latency degrades.** One slow request stretches the completion time of the whole
   batch, and P99 latency rises non-linearly.

   Measured (long-tail blocking scenario: 4 long 8K requests plus 32 short requests
   arriving together, batch = 6):

   | Scheduling policy | Short P50 | Short P99 | Long P99 |
   |---|---:|---:|---:|
   | v1 FCFS (default policy) | 148.5 s | **209.9 s** | 163.8 s |
   | v2 long-output-aware | 20.5 s | **102.4 s** | 250.9 s |

   Under the default policy, short-request P99 is **1.41×** its P50, while
   long-output-aware scheduling cuts P99 by 51.2% — and raises long-request P99 by 53.1%
   in exchange. That trade-off is exactly why v3/v4 keep searching for a balance between
   "short-request tail latency" and "long requests must not starve".

4. **Quality degrades with length.** Over a long generation, models tend to repeat
   themselves, drift off topic, or reach a premature sense of "ending" — and by the time
   the problem is visible, the compute has already been spent.

   This repo's criterion is the repeated n-gram ratio (`04_.../quality_monitor.py`):
   a generation is flagged as degenerate when `repeat_ratio ≥ 0.25`, or when any 16
   consecutive tokens contain ≤2 distinct values. In the end-to-end pipeline, normal text
   measures `repeat_score = 0.212` (no false positive), while repetitive text is flagged
   immediately.

## Conclusion

Long-output inference is not "inference with the length turned up" — it is **a long stream
of tasks that has to be scheduled**. It needs its own scheduling policy, its own KV
resource management, and its own generation-quality monitoring, which is precisely what
the layers of this repo address.

These four concerns also **pull against one another**: tightening short-request tail
latency costs long requests, preventing starvation costs short-request tail latency, and
saving KV means more swapping in and out. The value of this repo is that it quantifies
every one of those trade-offs (`docs/results/summary.md`), so you can pick the operating
point that matches your business goal instead of memorizing a single "optimal configuration".
