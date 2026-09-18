# 真实 GPU 标定：把"假设常数"换成实测值

仓库里的调度/KV 模拟依赖几个**假设值**。本文用一台真实 GPU 把它们测出来，
并说明哪些结论站得住、哪些必须修正。

- 硬件：**NVIDIA A800 80GB PCIe**，torch 2.8.0+cu128，CUDA 12.8，Python 3.12.3
- 模型：Llama-3-8B 形状（32 层 / 32 heads / 8 KV heads / head_dim 128，fp16，8.03B 参数）
- 实测原始数据：`docs/results/gpu_profile.json`
- 采集脚本：`02_prefill_decode_cpu_gpu/experiments/profile_real_gpu.py`

## 方法：为什么随机权重就够

decode 单步是**访存瓶颈**——每一步都要把全部权重（16 GiB）和 KV cache 从显存读一遍，
算力远未打满。因此单步耗时由**形状**（层数/头数/head_dim/dtype）与 batch/上下文长度决定，
与权重数值无关。所以用随机权重初始化一个同形状模型就能标定时间，
不需要下载几十 GB 的真实权重。

> 边界：这只对"访存量与形状成比例"的结论成立；如果模型换 dtype（fp8/int4）、
> 换 attention 实现、或显存带宽不同的卡，需要重跑标定。

## 实测结果

| 项目 | 配置 | 实测 |
|---|---|---|
| prefill(2048) | batch=1 | **186.0 ms** |
| decode 单步 | batch=1, ctx=2048 | P50 **21.18 ms**（P95 24.85 / P99 27.40 / sd 1.25） |
| decode 单步 | batch=8, ctx=2048 | 23.03 ms |
| decode 单步 | batch=32, ctx=2048 | 42.96 ms |
| decode 单步 | batch=1, **ctx=8192** | 21.20 ms |
| decode + 512-token chunked prefill（串行） | batch=1, ctx=2048 | **72.23 ms = 纯 decode 的 3.41×** |
| eager 替代 sdpa | batch=8, ctx=4096 | 71.22 ms = sdpa 的 **3.09×** |

## 与原假设的对照

| 参数 | 原假设 | 实测 | 偏差 | 结论 |
|---|---:|---:|---:|---|
| decode 单步（`virtual_clock.step_ms`） | 20 ms | 21.18 ms | +5.9% | ✅ 站得住 |
| prefill(2048) | 180 ms | 186.0 ms | +3.3% | ✅ 站得住 |
| 交织/纯 decode 比值 | 1.75× | 3.41× | **+94.8%** | ⚠️ 严重低估 |
| chunked prefill 系数 `k` | 0.004 | **0.0997** | **24.9×** | ❌ 错了一个量级 |
| chunked prefill `base_decode_ms` | 12 ms | 21.18 ms | +76.5% | ❌ 偏低 |
| kernel 退化倍数（FallbackDetector） | 4× | 3.09× | −23% | ⚠️ 量级对，略高估 |

复现（需要 GPU + torch + transformers，不能用 CI）：

```bash
cd 02_prefill_decode_cpu_gpu/experiments
python profile_real_gpu.py --out ../../docs/results/gpu_profile.json
cd ../../ && python scripts/recalibrate_from_gpu_profile.py
```

## 结论

### 1. 调度模拟的时间尺度是可信的

`step_ms = 20ms` 与实测 21.18ms 只差 5.9%，而调度实验的全部结论都是**相对比较**
（v1 vs v2 vs v3 vs v4），所以"短请求 P99 −51.2%"这类结论不受影响。

### 2. chunked prefill 的调优模型错了一个量级，且会误导生产

原模型 `decode_step_ms(chunk) = 12 + 0.004 × chunk` 认为 chunk 从 32 加到 2048
只让单步从 12.13ms 涨到 20.19ms。**实测根本不是这样**：每多一个 prefill token，
单步要多花约 0.0997ms（= prefill 总耗时摊到每个 token 上，另一个独立估计是 0.0908ms）。
chunk=2048 时单步实测约 **225ms**，不是 20ms。

用实测参数重跑调优（`scripts/recalibrate_from_gpu_profile.py`）：

| decode 单步目标 | 最优 chunk | 预期单步 | 是否可行 |
|---:|---:|---:|:--|
| 25 ms | **32** | 24.37 ms | 可行 |
| 30 ms | 64 | 27.56 ms | 可行 |
| 40 ms | 160 | 37.13 ms | 可行 |
| 60 ms | 384 | 59.47 ms | 可行 |

**同样是"目标 25ms"，原假设给出 chunk=2048，实测标定给出 chunk=32——差了 64 倍。**
如果照抄原假设的配置上生产，decode 单步会比预期慢一个量级。

> 这也正是 `tune()` 返回 `feasible` 标记的价值所在：
> 目标定得再严一点（例如 24ms），它会明确报"不可行"，而不是硬给一个达不到的 chunk。

### 3. P/D 分离的收益被低估了

`compare_disaggregated.py` 假设交织 28ms vs 分离 16ms（1.75×）。
实测交织单步是纯 decode 的 **3.41×**。不过要注意测量口径：

- 本测量把 decode 与 chunked prefill **串行**放在一个 step 里，是**上界**；
- 真实 serving 引擎会让两者部分重叠（prefill 是计算密集、decode 是访存密集），
  实际惩罚介于 1.0× 与 3.41× 之间。

所以"分离部署能把 decode 节奏稳住"这个结论成立且更值钱，但具体倍数需要用
你自己的引擎实测，不要直接引用 3.41×。

### 4. 反直觉：batch=1 时 decode 单步几乎不随上下文长度变化

ctx=2048 时 21.18ms，ctx=8192 时 21.20ms——几乎不变。

原因：单步访存量里权重占 16 GiB，而 8K 上下文的 KV 只有 1 GiB（GQA 8 个 KV head），
KV 的增长被权重的固定开销淹没了。

这条对优化方向有直接影响：

- **"上下文越长，单步越慢"在 batch=1 时不成立**，所以不要把长上下文的性能问题
  归因到 per-step 计算上；真正的恶化来自 batch 增大后的 KV 访存与显存带宽竞争
  （实测 batch=32 时单步 42.96ms，是 batch=1 的 2.03 倍）。
- KV 优化的收益主要体现在**显存容量与并发上限**（见 `docs/results/summary.md` 的
  KV 容量表：8K 请求 1.0 GiB、单卡并发 72），而不是单步延迟。

### 5. kernel 退化检测的阈值是合理的

退回到 eager 实现后单步涨到 **3.09×**（假设是 4×）。`FallbackDetector` 的判据是
`observed > baseline × 2`，3.09× 稳稳超过阈值 → **能检出**。反过来也说明它的盲区
（2× 以内漏报）在真实退化场景里通常不会触发，因为真实的 kernel 退化往往就是 3 倍量级。

## 还没做的

- **真实模型权重**：本文用随机权重标定时间。要验证生成**质量**相关的模块
  （`quality_monitor` 的 repeat/stuck 阈值），需要真实模型与真实语料。
- **真实 serving 引擎**：本文用 transformers 的 `sdpa` 路径，没有覆盖 vLLM 的
  PagedAttention + chunked prefill 调度器。要做"交织惩罚到底是多少"的最终结论，
  应该在 vLLM 里跑一次同样的负载。
- **多卡 / 不同卡型**：只有一张 A800 的数据点。
