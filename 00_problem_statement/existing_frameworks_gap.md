# 现有框架的缺口

## vLLM

- ✅ PagedAttention、高效的 KV 显存管理、Continuous Batching
- ⚠️ 默认调度是 FCFS + 短请求优先的变体，**没有"预估剩余输出长度"的概念**
- ⚠️ chunked prefill 支持但 chunk size 需手动调，缺乏针对长 decode 场景的自动调优
- ⚠️ prefill/decode 默认在同一进程内交织，长输出时 prefill 会抖动 decode 节奏

## SGLang

- ✅ RadixAttention 前缀复用、高效调度
- ⚠️ 同样以吞吐为主要优化目标，对**尾延迟 / 长尾阻塞**的专门策略有限
- ⚠️ disaggregated prefill/decode 需自行部署分离，缺少开箱即用的长输出调优

## TensorRT-LLM

- ✅ 高性能 kernel、支持 inflight batching
- ⚠️ 配置复杂，长输出场景的 KV 策略、chunked prefill 参数需要大量手工调优
- ⚠️ 对"任务流"层面（大纲-续写、断点续写）无原生支持

## 共同缺口（本仓库要补的）

| 缺口 | 本仓库的实现 | 实测证据 |
|---|---|---|
| 1. **长输出感知调度**：预估剩余长度、按 KV 占用成本排序、动态重组 batch | `01_batch_scheduler/`（v2 排序 + v3 老化 + v4 动态降级） | 短请求 P99 **209.9s → 102.4s（−51.2%）**；但长请求 P99 +53.1% |
| 2. **Prefill/Decode 解耦**：让 prefill 作为后台任务，不破坏 decode 的稳定节奏 | `02_prefill_decode_cpu_gpu/`（chunk 自动调优 + 分离部署对比） | decode 总耗时 **−42.9%**，超单步预算的步 **64.9% → 0%** |
| 3. **KV 生命周期管理**：GPU→CPU→磁盘三级、分页回收、按请求预算水位线 | `05_kv_lifecycle/`（三级缓存 + 水位线 + swap/DSA 驱逐 + KV 占用公式） | 三级缓存 GPU 命中 97.8%；32 并发 8K = **32 GiB** KV |
| 4. **长任务流管理**：把一次 8K 生成拆成"大纲 + 分段续写 + 质量监控" | `04_task_flow_management/`（大纲、断点续写、长度预测、质量监控） | 端到端 7534 tokens / 5 个 checkpoint / 正常文本 repeat_score 0.212 |
| 5. **长上下文 kernel 兜底**：避免长序列退回 naive attention | `03_kernel_degradation/`（阈值统一为 4096 + 退化检测） | `seq_len > 4096 → flash_attn_varlen`；检测盲区：2× 以内退化漏报 |

这些不是算法论文贡献，而是**工程层面对长输出场景的必要适配**。

需要强调的是：**这五件事互相冲突**。压短请求尾延迟就牺牲长请求（v2），
防饿死又把短请求尾延迟拉回来（v3），省 KV 就增加换入换出。
所以本仓库给出的是**一组可测量的取舍点**，而不是一个"最优配置"：

```bash
python scripts/run_all_experiments.py && python scripts/render_results_md.py
# → docs/results/summary.md：每一档策略的收益与代价都在一起
```
