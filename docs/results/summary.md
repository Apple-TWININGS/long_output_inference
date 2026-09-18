# Experiment Results (auto-generated — do not edit by hand)

- Simulation clock: 1 decode step = 20 ms (virtual time — deterministic and platform-independent)
- Raw data: `docs/results/experiment_results.json` (includes timestamp and host metadata)

Regenerate with: `python scripts/run_all_experiments.py && python scripts/render_results_md.py`

## 01 Scheduling — burst long-tail scenario

Workload: 4 long requests (8192-block KV budget) plus 32 short requests arriving at once; batch = 6, KV = 8192 blocks. Latencies in ms.

| Policy | Short P50 | Short P99 | Long P50 | Long P99 | Done | Makespan (s) | KV peak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 FCFS | 148480 | 209920 | 163840 | 163840 | 36/36 | 210 | 2694 |
| v2 LongOutputAware | 20480 | 102400 | 245760 | 250880 | 36/36 | 251 | 2548 |
| v3 AgingPriority | 20480 | 189440 | 204800 | 204800 | 36/36 | 205 | 2518 |
| v4 DynamicBatch | 20480 | 161400 | 204760 | 265260 | 36/36 | 265 | 2284 |

Change relative to v1 (FCFS):

| Policy | Short P99 change | Long P99 change |
| :--- | ---: | ---: |
| v2 LongOutputAware | -51.2% | +53.1% |
| v3 AgingPriority | -9.8% | +25.0% |
| v4 DynamicBatch | -23.1% | +61.9% |

## 01 Scheduling — sustained pressure (starvation guarantee)

Workload: 2 long requests plus 500 short requests (batch saturated at t=0, then one arrival every 60 steps); limit 30000 steps.

| Policy | Completed / total | Long requests done | Long P99 (ms) | Preemptions |
| :--- | ---: | ---: | ---: | ---: |
| v1 FCFS | 222/502 | 2/2 | 163840 | 0 |
| v2 LongOutputAware | 389/502 | 0/2 | **not completed** | 0 |
| v3 AgingPriority | 222/502 | 2/2 | 194560 | 0 |
| v4 DynamicBatch | 222/502 | 2/2 | 209560 | 0 |

## 02 Chunked prefill — chunk-size tuning

Model: `decode_step_ms(chunk) = 12.0 + 0.004 * chunk`, target ≤ 25.0 ms.

| chunk | decode_step_ms | prefill overhead | prefill total (ms) | meets target |
| :--- | ---: | ---: | ---: | ---: |
| 32 | 12.13 | 1.800 | 324.0 | yes |
| 64 | 12.26 | 1.400 | 252.0 | yes |
| 128 | 12.51 | 1.200 | 216.0 | yes |
| 256 | 13.02 | 1.100 | 198.0 | yes |
| 512 | 14.05 | 1.050 | 189.0 | yes |
| 1024 | 16.10 | 1.025 | 184.5 | yes |
| 2048 | 20.19 | 1.012 | 182.2 | yes |

Best: `chunk_size=2048`, expected decode step 20.19 ms, prefill overhead ×1.012.

## 02 Prefill/decode — disaggregated vs colocated

Workload 2048 in / 8192 out, decode step budget 25.0 ms. Step-latency distributions are model assumptions; substitute a real profile.

| Deployment | decode P50 | decode P95 | decode P99 | stdev | decode total (s) | end-to-end (s) | steps over budget |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| interleaved | 28.0 | 41.2 | 46.5 | 8.0 | 229.6 | 229.8 | 64.9% |
| disaggregated | 16.0 | 19.3 | 20.6 | 2.0 | 131.1 | 131.3 | 0.0% |

- decode total time: **-42.9%**
- decode P99: **-55.7%**
- steps over budget: 64.9% → 0.0%

## 03 Kernel selection and degradation detection

varlen threshold: `seq_len > 4096` (shared constant between the inspector and the selector).

| seq_len | recommended kernel | varlen capable |
| :--- | ---: | ---: |
| 512 | flash_attn | no |
| 2048 | flash_attn | no |
| 4096 | flash_attn | no |
| 8192 | flash_attn_varlen | yes |
| 16384 | flash_attn_varlen | yes |
| 32768 | flash_attn_varlen | yes |

Degradation-detection sensitivity (baseline 8.0 ms at 4K, alert ratio ×2):

| seq_len | baseline (ms) | alert threshold (ms) | degradation ×1.5 | ×2.0 | ×4.0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 512 | 1.0 | 2.0 | missed | missed | detected |
| 2048 | 4.0 | 8.0 | missed | missed | detected |
| 4096 | 8.0 | 16.0 | missed | missed | detected |
| 8192 | 16.0 | 32.0 | missed | missed | detected |
| 16384 | 32.0 | 64.0 | missed | missed | detected |
| 32768 | 64.0 | 128.0 | missed | missed | detected |

## 05 KV capacity and the three-tier cache

Sequence length 8192 tokens, single 80 GB GPU at 90% utilization.

| Model | KV/token (KiB) | 8K total (GiB) | per 1K-token block (MiB) | max concurrency |
| :--- | ---: | ---: | ---: | ---: |
| llama3-8b (GQA, 8 kv heads) | 128.0 | 1.0 | 128.0 | 72 |
| llama2-7b (MHA, 32 kv heads) | 512.0 | 4.0 | 512.0 | 18 |
| llama3-70b (GQA, 8 kv heads) | 320.0 | 2.5 | 320.0 | 28 |
| llama2-70b (MHA, 64 kv heads) | 2560.0 | 20.0 | 2560.0 | 3 |

Three-tier cache simulation: 32 x 8192-token requests = 256 blocks x 128 MiB = **32.0 GiB** of KV.

| Tier | Capacity (MiB) | Used (MiB) | Blocks | Hits | Hit share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GPU | 24576 | 24576 | 192 | 438 | 97.8% |
| CPU | 131072 | 9472 | 74 | 10 | 2.2% |
| Disk | 524288 | 0 | 0 | 0 | 0.0% |

- 448 accesses, hit rate 100.0%, misses 0
- Blocks migrated off GPU: 74
- Earliest blocks revived on checkpoint resume: 32 succeeded

## 06 End-to-end novel-generation pipeline

| Metric | Value |
| :--- | ---: |
| Generated tokens | 7534 |
| Progress | 92% |
| Checkpoints | 5 |
| Checkpoint positions | 1505, 3017, 4517, 6034, 7534 |
| KV per block | 128.0 MiB |
| KV total at 8192 tokens | 1.0 GiB |
| GPU used | 512 MiB |
| CPU used | 640 MiB |
| Blocks migrated off GPU | 5 |
| Blocks revived on resume | 2 |
| KV budget actions | allow×4, swap×1 |
| Kernel selection | flash_attn×1, flash_attn_varlen×4 |
| Quality repeat_score | 0.212 |

> Note: the pipeline's continuations are deterministic pseudo-text (swap in a real LLM call for production). These figures validate the cross-layer orchestration, not model quality.
