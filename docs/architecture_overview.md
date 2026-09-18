# 架构总览

## 核心观点

> 超长生成不是一次推理，而是一段需要被管理的"长任务流"。

本仓库把一次 8K 长输出拆成若干可独立优化、可单独替换的层次，
每一层解决长输出场景下的一个具体痛点。**每层的收益都有实测数字**
（`docs/results/summary.md`，由 `python scripts/run_all_experiments.py` 生成）。

## 分层架构与数据流

```text
                ┌──────────────────────────────────────────┐
                │  06 integration_examples (端到端 pipeline) │
                └────────────────┬─────────────────────────┘
                                 │ 编排
        ┌────────────┬───────────┼───────────┬────────────┐
        ▼            ▼           ▼           ▼            ▼
  04 任务流管理  01 调度    05 KV 生命周期  03 kernel   02 P/D 解耦
  outline        long-output   hierarchical  selector    chunked prefill
  checkpoint     aware sched  budget        flash_varlen disagg prefill/decode
  length est     aging/demote swap/recycle
  quality monitor             kv_math（占用公式）
        │            │           │           │            │
        └────────────┴───────────┼───────────┴────────────┘
                                 ▼
                   00 problem_statement (问题定义 / 负载画像)
```

## 各层实测收益一览

| 层 | 做了什么 | 实测数字 | 复现命令 |
|---|---|---|---|
| 01 调度 | 长输出感知排序（v2） | 短请求 P99 **209.9s → 102.4s（−51.2%）**，长请求 P99 +53.1% | `python -m 01_batch_scheduler.benchmarks.benchmark_tail_latency` |
| 01 调度 | 老化 + 强制准入（v3） | v2 在持续压力下长请求 **0/2 饿死**；v3 恢复为 2/2 完成（P99 194.6s） | `python -m 01_batch_scheduler.tests.test_starvation` |
| 01 调度 | 动态重组（v4） | 短请求 P99 再降（161.4s vs v3 189.4s），长请求 P99 265.3s | 同上 benchmark |
| 02 P/D | chunked prefill 调优 | 目标 25ms 下最优 `chunk_size=2048`（20.19ms，prefill 开销 ×1.012） | `python -m 02_prefill_decode_cpu_gpu.experiments.tune_chunk_size` |
| 02 P/D | 分离部署 | decode 总耗时 **−42.9%**、P99 **−55.7%**、超预算步 64.9% → 0% | `python -m 02_prefill_decode_cpu_gpu.experiments.compare_disaggregated` |
| 03 kernel | varlen 阈值统一 | `seq_len > 4096` → `flash_attn_varlen`（两组件共用同一常量） | `python -m 03_kernel_degradation.experiments.kernel_degradation_scan` |
| 03 kernel | 退化检测灵敏度 | 检测窗口 = (2× 基线, ∞)；×2 以内退化一律漏报 | 同上 |
| 05 KV | 占用公式 + 容量规划 | llama3-8b 8K 请求 = **1.0 GiB**、单卡并发上限 72；32 并发 = **32 GiB** | `python -m 05_kv_lifecycle.experiments.kv_capacity_scan` |
| 05 KV | 三级缓存 | GPU 命中 97.8%，74 个 block 换出到 CPU，0 miss | 同上 |
| 06 集成 | 端到端 pipeline | 7534 tokens / 5 个 checkpoint / KV 预算 allow×4+swap×1 | `python -m 06_integration_examples.end_to_end_novel_generation` |

## 数据流（一次 8K 小说生成）

1. **任务流层（04）**：先把 prompt 交给 `OutlineGenerator` 生成大纲（短推理），
   得到可分段续写的章节计划。
2. **调度层（01）**：每个章节续写作为一个请求进入 `DynamicBatchScheduler`，
   按"剩余长度 + KV 成本"排序，长请求可被降级到 low_priority 续写。
3. **KV 层（05）**：请求分配 KV 预算水位线；超出触发 swap/offload 到 CPU/磁盘，
   请求结束回收 block 并定期 defrag。占用按 `kv_math` 的公式计算，不是拍脑袋。
4. **Kernel 层（03）**：随累计长度增长，自动从 flash_attn 切换到 flash_attn_varlen
   （阈值 4096，见 `VARLEN_THRESHOLD`），避免长上下文退回慢 kernel。
5. **P/D 层（02）**：prefill 作为后台/分离任务完成，decode 保持稳定的逐 token 节奏；
   chunked prefill 的 chunk size 按目标 decode 延迟自动调优。
6. **质量层（04）**：每步生成后 `QualityMonitor` 检测重复/停滞，退化则提前截断，
   节省算力并释放 KV 资源。

端到端实测（`06_integration_examples/end_to_end_novel_generation.py`）：

```text
生成 tokens≈7534（进度 92%）   checkpoints=5 @ [1505, 3017, 4517, 6034, 7534]
KV: 每 block 128 MiB（1024 tokens）；8192 tokens 全程约 1.0 GiB
三级缓存: GPU 512 MiB / CPU 640 MiB（离开 GPU 的 block 5 个，断点续写回取 2 个）
KV 预算动作: allow×4, swap×1       kernel: flash_attn×1, flash_attn_varlen×4
```

## 设计原则

- **分层解耦**：每层可单独替换（如换调度器、换 KV 后端），互不影响
- **渐进式优化**：调度器 v1→v4 可逐档对比增益，且每档的代价都被记录
- **可观测优先**：每层带 tests/ 与 profiler/，覆盖长尾与退化场景
- **数值可追溯**：文档中的数字由实验产出（JSON）→ 渲染（Markdown），不手抄
- **工程导向**：不追求论文贡献，追求在生产环境可落地的真实收益与真实取舍
