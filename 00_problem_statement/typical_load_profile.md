# 典型负载画像：2048 in / 8192 out

## 目标场景

| 维度 | 值 |
|---|---|
| 平均输入长度 | 2048 tokens |
| 输出要求 | 8192 tokens（小说/长文） |
| 并发请求数 | 8~32（典型在线服务） |
| 模型 | 7B~70B 级 decoder-only |

## 时延结构拆解（单次请求）

```text
prefill:  ~ 2048 tokens  → 一次大矩阵乘，占时较短（相对）
decode:   ~ 8192 步逐 token 生成 → 每一步是小矩阵乘 + attention
          累计时延 = Σ_{i=1..8192} t_decode(i)
```

**关键洞察**：decode 步才是大头。任何让 decode 节奏不稳的因素
（prefill 抢占、batch 内长请求、KV 换入换出）都会被乘以 8192 倍放大。

实测（`02_prefill_decode_cpu_gpu/experiments/compare_disaggregated.py`，
单步延迟分布为模型假设，可替换为真实 profile）：

| 部署方式 | decode 占比 | prefill 占比 | decode 总耗时 | 超单步预算(25ms)步占比 |
|---|---:|---:|---:|---:|
| 同卡交织 | 99.9% | 0.1% | 229.6 s | 64.9% |
| 分离部署 | 99.8% | 0.2% | 131.1 s | 0.0% |

哪怕 prefill 完全免费，总时延也只降 0.1%。**优化必须落在 decode 的 8192 步上。**

## 资源占用画像

单个请求的 KV cache 占用由模型形状唯一决定：

```text
bytes_per_token = 2 × L × H_kv × d × bytes(dtype)
kv_bytes(seq)   = bytes_per_token × seq
并发上限         = ⌊GPU_bytes × utilization / kv_bytes(seq)⌋     # utilization 默认 0.9
```

其中 `L` = 层数、`H_kv` = **KV head 数**（GQA/MQA 会显著小于注意力 head 数）、
`d` = head_dim、因子 2 表示 K 与 V 各一份。
实现见 `05_kv_lifecycle/kv_math.py`，可用 `python -m 05_kv_lifecycle.experiments.kv_capacity_scan` 复算。

8K 序列下（单卡 80GB，利用率 90%）：

| 模型 | L | H_kv | KV/token | 8K 总占用 | 并发上限 |
|---|---:|---:|---:|---:|---:|
| llama3-8b (GQA) | 32 | 8 | 128 KiB | 1.0 GiB | 72 |
| llama2-7b (MHA) | 32 | 32 | 512 KiB | 4.0 GiB | 18 |
| llama3-70b (GQA) | 80 | 8 | 320 KiB | 2.5 GiB | 28 |
| llama2-70b (MHA) | 80 | 64 | 2560 KiB | 20.0 GiB | 3 |

要点：

- **有没有 GQA 差 4 倍**：同样"7B/8B 级"，MHA 的 8K 上下文要 4.0 GiB，GQA 只要 1.0 GiB。
  （本文件早期版本写的是 "7B 约 1~2 GB"，那个区间恰好横跨了这两种情况的原因 ——
  公式 `seq × layers × hidden × 2` 漏掉了 `H_kv`，对 MHA 模型会低估 4 倍。）
- **32 并发长请求 = 32 GiB KV**（llama3-8b），已经超过很多单卡的可用显存
  → 必须分页/换出/复用，这就是 05 层存在的理由。
- 长请求生命周期长：一个 8192 输出的请求按 20ms/step 计约 **164 秒**，
  期间持续占用调度槽位。

## 默认策略为什么不适配

默认 Continuous Batching（FCFS + 新请求见缝插针）在这种负载下：

- 先到的 8K 请求占住 batch，后续短请求被迫等待 → 吞吐看似高，P99 炸裂
  实测：短请求 P99 = **209.9 s**（v1 FCFS）；换成 v2 长输出感知后降到 **102.4 s（−51.2%）**
- prefill 大块计算与 decode 交织 → decode 单步延迟抖动（实测 64.9% 的步超过 25ms 预算）
- 没有 KV 预算概念 → 长请求互相挤占，触发频繁逐出
  （实测：预算紧到 700 blocks 时，运行期 KV 峰值 788，1481/12000 步处于超预算状态）

以上数字均来自 `python scripts/run_all_experiments.py`，
完整表格见 `docs/results/summary.md`。
