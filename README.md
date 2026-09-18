# Long Output Inference

[![CI](https://github.com/Apple-TWININGS/long_output_inference/actions/workflows/ci.yml/badge.svg)](https://github.com/Apple-TWININGS/long_output_inference/actions/workflows/ci.yml)

这个仓库不是为了复现某个论文。它是为了解决一个真实问题：
当你的模型需要写一篇8000字的小说，而你该怎么改。

## 它解决什么问题

平均输入 2048 tokens、输出 8192 tokens 的长文生成（小说、报告、长回答），
用针对"短输入短输出"调优的默认 Continuous Batching 策略去跑，会出现：

- 一个 8K 输出请求独占 batch 很长时间，阻塞后面所有短请求（尾延迟爆炸）
- Prefill 的大块计算打断 decode 的稳定节奏，导致逐 token 延迟抖动
- KV cache 随长请求持续增长，OOM 或频繁逐出导致重复计算
- 生成到后半段出现重复、跑偏、停滞，却只能等它跑完 8K 才发现

本仓库按"分层解耦"的思路，给出可单独替换、可逐步叠加的优化组件。
**下面每一条都有可复现的实测数字**（`docs/results/summary.md`，由
`scripts/run_all_experiments.py` 自动生成）。

## 快速开始

跨平台（Windows / Linux / macOS 都用同一条命令，**不依赖 bash**）：

```bash
# 1) 跑完所有实验，结果写入 docs/results/experiment_results.json
python scripts/run_all_experiments.py

# 2) 把 JSON 渲染成对齐的 Markdown 表格（docs/results/summary.md）
python scripts/render_results_md.py

# 3) 跑全部回归测试（41 个用例，覆盖各层的已知缺陷）
python -m pytest

# 4) 校验"文档里的数字"与"代码跑出来的数字"一致（CI 也跑这一步）
python scripts/check_results_drift.py
```

作为库使用（可选，装上之后可以在任意目录 `import loi`）：

```bash
pip install -e .          # 核心功能只用标准库，无第三方依赖
python -c "from loi.kv.kv_math import kv_gb; \
           print(kv_gb(8192, num_layers=32, num_kv_heads=8, head_dim=128))"   # 1.0
```

也可以单独跑某一层：

```bash
python -m loi.scheduler.benchmarks.benchmark_tail_latency   # 调度 v1~v4 对比
python -m loi.scheduler.tests.test_long_tail                # 长尾阻塞
python -m loi.scheduler.tests.test_starvation               # 防饿死 + KV 硬上限
python -m loi.prefill_decode.experiments.tune_chunk_size    # chunk size 调优
python -m loi.prefill_decode.experiments.tune_chunk_size --calibrated  # 用实测参数
python -m loi.prefill_decode.experiments.compare_disaggregated
python -m loi.kernel.experiments.kernel_degradation_scan
python -m loi.kv.experiments.kv_capacity_scan
python -m loi.integration.end_to_end_novel_generation       # 端到端 pipeline
```

需要 GPU 的标定脚本（不进 CI，因为 CI 没有 GPU）：

```bash
python -m loi.prefill_decode.experiments.profile_real_gpu       # 标定 decode/步、prefill
python -m loi.prefill_decode.experiments.measure_interleave_vllm # 真实引擎里的交织惩罚
python -m loi.taskflow.experiments.calibrate_quality_threshold   # 质量阈值标定
```

Linux / macOS 上也可以用 bash 脚本（内部调用同一批实验）：

```bash
bash scripts/benchmark_all_strategies.sh   # 全部实验 + 漂移校验 + 回归测试
bash scripts/simulate_long_tail.sh         # 长尾 + 防饿死
```

建议阅读顺序：`docs/problem_statement/` → `loi/scheduler/scheduler_v2.py`
→ `loi/taskflow/outline_generator.py` → `loi/integration/`。

## 目录结构

层号（01~06）是阅读顺序，也是代码里的模块划分；目录名是正常的 Python 包路径，
可以直接 `import`（重构前各层目录以数字开头，不是合法标识符，只能用 importlib 绕）。

| 层 | 模块 | 作用 |
|---|---|---|
| 问题定义 | `docs/problem_statement/` | 为什么长输出是不同问题、负载画像、现有框架缺口 |
| 01 调度 | `loi/scheduler/` | FCFS→长输出感知→防饿死→动态batch重组（v1~v4）+ 虚拟时钟/模拟驱动 |
| 02 Prefill/Decode | `loi/prefill_decode/` | chunked prefill 调优、prefill/decode 分离对比、真实 GPU 标定 |
| 03 Kernel | `loi/kernel/` | attention kernel 退化检测与长上下文自动选择 |
| 04 任务流 | `loi/taskflow/` | 大纲-续写、断点续写、剩余长度预测、质量监控与阈值标定 |
| 05 KV 生命周期 | `loi/kv/` | 三级缓存、分页回收、预算水位线、swap 策略、KV 占用公式 |
| 06 集成示例 | `loi/integration/` | 对接 vLLM / SGLang / TRT-LLM 的完整 pipeline |
| 工具 | `loi/reporting.py` | 实验输出排版（按东亚字符宽度对齐的表格） |
| 实验与结果 | `scripts/`、`docs/results/` | 跨平台实验运行器、结果 JSON、自动渲染的汇总表 |
| 真实标定 | `docs/gpu_calibration.md` | 在真实 GPU 上标定假设常数（需要 GPU，不进 CI） |

## 公式

所有公式都在代码里有唯一对应实现，**文档与代码不会各说各话**：

| # | 公式 | 含义 | 代码位置 |
|---|---|---|---|
| 1 | `T_e2e = T_prefill + Σ_{i=1..N_out} t_decode(i)` | 端到端时延分解；长输出时 decode 项是绝对主体 | `02_.../prefill_decode_ratio_analyzer.py::PDStats.report` |
| 2 | `kv_blocks(r) = (input_len + generated + 15) // 16 + 1` | 请求占用多少个 16-token 粒度的 KV block | `01_.../scheduler_v1.py::Request.kv_blocks` |
| 3 | `kv_used = Σ_{r ∈ running} kv_blocks(r)` | 运行中请求的 KV 总占用 | `01_.../scheduler_v1.py::FCFSScheduler._kv_used` |
| 4 | `准入 ⟺ kv_used + kv_blocks(req) ≤ max_kv_blocks − kv_headroom` | 准入水位线（防突发 OOM） | `01_.../scheduler_v2.py::_admission_ok` |
| 5 | `order_key(r) = (remaining(r), arrived_at)` | v2 排序键：剩余越短越优先 | `01_.../scheduler_v2.py::_order_key` |
| 6 | `age(r) = now − arrived_at`；`eff_remaining(r) = max(0, remaining − age · aging_rate · 1000)` | v3 老化：等得越久，等效剩余越短 | `01_.../scheduler_v3.py::_effective_remaining` |
| 7 | `强制准入 ⟺ age(r) ≥ force_admit_age` | v3 防饿死硬保证（默认 30s） | `01_.../scheduler_v3.py::_force_admit` |
| 8 | `forced_order(r) = (arrived_at, −remaining)` | 强制集合内部顺序：先等得久，再剩余长 | `01_.../scheduler_v3.py::_forced_order_key` |
| 9 | `降级 ⟺ running 满 ∧ waiting 非空 ∧ remaining > long_req_threshold ∧ 冷却期满` | v4 动态重组触发条件 | `01_.../scheduler_v4.py::_maybe_demote` |
| 10 | `latency_ms(r) = (finished_at − arrived_at) × 1000`，`1 step = step_ms = 20ms` | 虚拟时钟：延迟口径 | `01_.../virtual_clock.py`、`01_.../simulator.py` |
| 11 | `P_q = sorted(x)[⌈q/100 · N⌉ − 1]` | 最近秩百分位（与监控系统 P99 口径一致） | `01_.../simulator.py::percentile` |
| 12 | `decode_step_ms(chunk) = base_decode_ms + k · chunk` | chunk 越大，decode 单步越慢 | `02_.../chunked_prefill_tuner.py::decode_step_ms` |
| 13 | `prefill_overhead(chunk) = 1 + overhead_coef · (ref_chunk / chunk)` | chunk 越小，prefill 额外开销越大 | `02_.../chunked_prefill_tuner.py::prefill_overhead` |
| 14 | `bytes_per_token = 2 · L · H_kv · d · bytes(dtype)` | 单 token KV 占用（2 = K 与 V） | `05_.../kv_math.py::kv_bytes_per_token` |
| 15 | `kv_gb(seq) = bytes_per_token · seq / 1024³` | 序列长度 seq 的 KV 总量 | `05_.../kv_math.py::kv_gb` |
| 16 | `并发上限 = ⌊GPU_bytes · utilization / kv_bytes(seq)⌋` | 单卡能同时容纳多少个该长度请求 | `05_.../kv_math.py::max_concurrency` |
| 17 | `block_mib = bytes_per_token · tokens_per_block / 1024²` | 分页 KV 一个 block 的大小 | `05_.../kv_math.py::block_mib` |
| 18 | `水位 = used_tokens / max_tokens`；`≥0.85 → swap`，`≥1.0 → abort` | KV 预算水位线 | `05_.../budget_enforcer.py::BudgetEnforcer.evaluate` |
| 19 | `repeat_ratio = min(1, Σ_{count>1}(count−1) / |4-grams|)` | 质量退化：重复 n-gram 占比 | `04_.../quality_monitor.py::_repeat_ratio` |
| 20 | `fragmentation = 1 − 最长连续空闲段 / 空闲块总数` | 分页 KV 的外部碎片度 | `05_.../block_recycling.py::fragmentation` |

关键推导（第 14~16 式代入 Llama-3-8B：32 层、8 个 KV head、head_dim 128、fp16）：

```text
bytes_per_token = 2 × 32 × 8 × 128 × 2 B = 131072 B = 128 KiB
kv_gb(8192)     = 128 KiB × 8192 / 1024²   = 1.0 GiB
并发上限(80GB)   = ⌊80 × 0.9 × 1024³ / (128 KiB × 8192)⌋ = 72
```

注意因子 `H_kv`（KV head 数）：**有没有 GQA 会让同样大小的模型 KV 差 4 倍**
（Llama-3-8B 用 8 个 KV head，同规格的 MHA 7B 用 32 个 → 8K 上下文 1.0 GiB vs 4.0 GiB）。

## 实测结果

环境：Python 3.14 / win32；模拟时钟 1 step = 20ms，固定随机种子，结果确定可复现。
完整表格见 [`docs/results/summary.md`](docs/results/summary.md)，原始数据见
`docs/results/experiment_results.json`。

**1. 调度（长尾阻塞场景：4 个 8192-out 长请求 + 32 个短请求同时到达，batch=6）**

| 调度策略 | 短P50(ms) | 短P99(ms) | 长P99(ms) | 完成 | makespan(s) | 短P99 变化 |
|:---|---:|---:|---:|---:|---:|---:|
| v1 FCFS | 148480 | 209920 | 163840 | 36/36 | 210 | — |
| v2 长输出感知 | 20480 | 102400 | 250880 | 36/36 | 251 | **−51.2%** |
| v3 老化优先 | 20480 | 189440 | 204800 | 36/36 | 205 | −9.8% |
| v4 动态重组 | 20480 | 161400 | 265260 | 36/36 | 265 | −23.1% |

**这是本仓库最重要的一张表**：v2 把短请求 P99 砍掉一半，代价是长请求 P99 涨 53%
（长请求被有意推后）。这就是"长输出感知"的真实取舍 —— 不是免费午餐。

**2. 防饿死（持续短请求压力：2 个长请求 + 500 个短请求不断涌入）**

| 调度策略 | 长请求完成 | 长请求P99(ms) |
|:---|---:|---:|
| v1 FCFS | 2/2 | 163840 |
| v2 长输出感知 | **0/2（饿死）** | 未完成 |
| v3 老化优先 | 2/2 | 194560 |
| v4 动态重组 | 2/2 | 209560 |

v2 的"短剩余优先"在短请求源源不断时会让长请求**永远排不上队**；
v3 用老化 + 强制准入把它拉回来（代价：长请求延迟上界从"无"变成 ≈ force_admit_age + 生成长度）。

**3. Prefill/Decode 分离（2048 in / 8192 out，单步预算 25ms，分布为模型假设）**

| 部署方式 | decode P50 | decode P99 | decode 总耗时 | 超预算步占比 |
|:---|---:|---:|---:|---:|
| 同卡交织 | 28.0 ms | 46.5 ms | 229.6 s | 64.9% |
| 分离部署 | 16.0 ms | 20.6 ms | 131.1 s | **0.0%** |

decode 总耗时 **−42.9%**，P99 **−55.7%**；且 decode 占总时延 99.9%（prefill 仅 0.1%）
—— 优化重心必须放在 decode，这是本仓库所有调度/KV 设计的出发点。

> ⚠️ 上表的单步延迟分布是**模型假设**。真实 GPU 实测显示交织惩罚是 **3.41×**（而非假设的
> 1.75×），即分离部署的收益被这张表**低估**了。详见下方「真实 GPU 标定」。

**4. KV 容量（8192 tokens 序列，单卡 80GB，利用率 90%）**

| 模型 | KV/token | 8K 总占用 | 并发上限 |
|:---|---:|---:|---:|
| llama3-8b (GQA, 8 kv heads) | 128 KiB | 1.0 GiB | 72 |
| llama2-7b (MHA, 32 kv heads) | 512 KiB | 4.0 GiB | 18 |
| llama3-70b (GQA, 8 kv heads) | 320 KiB | 2.5 GiB | 28 |
| llama2-70b (MHA, 64 kv heads) | 2560 KiB | 20.0 GiB | 3 |

32 个并发 8K 长请求 = **32 GiB** KV；三级缓存模拟中 GPU 承担 97.8% 的访问命中，
74 个 block 被换出到 CPU，0 次 miss（`loi/kv/experiments/kv_capacity_scan.py`）。

**5. chunked prefill 调优（目标 decode 单步 ≤ 25ms）**

| chunk | decode_step_ms | prefill 开销 | prefill 总耗时 |
|---:|---:|---:|---:|
| 32 | 12.13 | ×1.800 | 324.0 ms |
| 512 | 14.05 | ×1.050 | 189.0 ms |
| 2048 | 20.19 | ×1.012 | 182.2 ms |

最优 `chunk_size=2048`。**但这不是"越大越好"**：目标若收紧到 16ms，最优就变成 992
（`02_.../tests/test_prefill_decode.py` 覆盖了这个边界）。

**6. 端到端 pipeline**

```text
生成 tokens≈7534（进度 92%）   checkpoints=5 @ [1505, 3017, 4517, 6034, 7534]
KV: 每 block 128 MiB（1024 tokens）；8192 tokens 全程约 1.0 GiB
三级缓存: GPU 512 MiB / CPU 640 MiB（离开 GPU 的 block 5 个，断点续写回取 2 个）
KV 预算动作: allow×4, swap×1       kernel: flash_attn×1, flash_attn_varlen×4
```

## 真实 GPU 标定

上面的模拟依赖几个**假设常数**。我们用一台真实 GPU 把它们测了出来，
完整报告见 [`docs/gpu_calibration.md`](docs/gpu_calibration.md)
（原始数据 `docs/results/gpu_profile.json`）。

环境：**A800 80GB PCIe** / torch 2.8 / CUDA 12.8 / Llama-3-8B 形状（fp16，随机权重）。
用随机权重就够，因为 decode 单步是访存瓶颈，耗时只取决于形状与 batch/上下文，与权重数值无关。

| 参数 | 原假设 | 实测 | 偏差 | 结论 |
|---|---:|---:|---:|---|
| decode 单步（`virtual_clock.step_ms`） | 20 ms | 21.18 ms | +5.9% | ✅ 站得住 |
| prefill(2048) | 180 ms | 186.0 ms | +3.3% | ✅ 站得住 |
| 交织/纯 decode 比值 | 1.75× | 3.41× | +94.8% | ⚠️ 低估了分离部署的收益 |
| chunked prefill 系数 `k` | 0.004 | **0.0997** | **24.9×** | ❌ 错了一个量级 |
| kernel 退化倍数 | 4× | 3.09× | −23% | ✅ 量级对，且能被 2× 阈值检出 |

**最重要的一条**：chunked prefill 的默认参数会让 `tune()` 在"目标 25ms"下推荐
`chunk=2048`，而按 A800 实测标定应该是 `chunk=32`——**差 64 倍**。
照抄默认值上生产，decode 单步会比预期慢一个量级（实测 chunk=2048 约 225ms/步）。

另一条反直觉的实测结论：**batch=1 时 decode 单步几乎不随上下文长度变化**
（ctx=2048 → 21.18ms，ctx=8192 → 21.20ms），因为 16 GiB 权重访存淹没了 1 GiB 的 KV。
所以 KV 优化的收益主要体现在**并发上限与显存容量**，而不是单步延迟。

```bash
# 需要 GPU + torch + transformers（不能进 CI）
cd loi/prefill_decode/experiments && python profile_real_gpu.py \
    --out ../../../docs/results/gpu_profile.json
cd ../../.. && python scripts/recalibrate_from_gpu_profile.py   # 反推参数修正量
```

## 设计原则

- **分层解耦**：调度、KV、任务流各自独立，可单独替换、单独测试
- **渐进式优化**：调度器 v1→v4 逐步增强，方便对比每一步的增益
- **可观测优先**：每个模块带 tests/ 与 profiler/，覆盖长尾与退化场景
- **数值可追溯**：文档里的每个数字都由 `scripts/run_all_experiments.py` 跑出来、
  经 `scripts/render_results_md.py` 渲染进 `docs/results/summary.md`，不手抄
- **可复现**：模拟走虚拟时钟（1 step = 20ms），不用墙钟，固定随机种子，
  同一份负载必然得到同一组数字

### 这条承诺由 CI 守住

`.github/workflows/ci.yml` 每次 push / PR 都会：

1. 跑 39 个回归用例（Python 3.10 与 3.13 双版本）
2. 重跑全部实验，校验结果与已提交的 JSON 一致（易变字段如时间戳、平台已剔除）
3. 重新渲染 Markdown，校验与 `docs/results/summary.md` 逐字节一致
4. 校验 `scripts/*.sh` 是 LF 换行且能被 `bash` 执行

也就是说：**谁改了模型参数却忘了更新文档（或反过来），CI 会直接红**。
本地可以随时用 `python scripts/check_results_drift.py` 复现这项检查。
