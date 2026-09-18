# 故障排查 Flow

先跑一次全量实验，拿到基线数字（所有下面的阈值都以它为准）：

```bash
python scripts/run_all_experiments.py && python scripts/render_results_md.py
python -m pytest        # 39 个回归用例，确认环境与基线一致
```

## 常见症状与处置

### A. 尾延迟（P99）突然升高
1. 跑 `python -m 01_batch_scheduler.benchmarks.benchmark_tail_latency` 对比 v1~v4
2. 若 v2/v4 明显优于 v1（实测短 P99 209.9s → 102.4s）→ 启用长输出感知调度
3. 检查是否有 8K 长请求独占 batch → `python -m 01_batch_scheduler.tests.test_long_tail`
4. **同时看长请求 P99**：v2 会让长请求 P99 从 163.8s 涨到 250.9s。
   若长请求有 SLA，直接上 v3（老化 + 强制准入）。

### B. decode 单步延迟抖动
1. 跑 `python -m 02_prefill_decode_cpu_gpu.experiments.compare_disaggregated`
   实测：交织模式 64.9% 的步超过 25ms 预算，分离后 0%
2. 调优 chunk size：`python -m 02_prefill_decode_cpu_gpu.experiments.tune_chunk_size`
   —— 注意 `feasible=False` 表示"连最小 chunk 都达不到目标"，此时应放宽目标或改架构，
   不要照抄一个达不到目标的 chunk 值
3. 考虑 prefill/decode 分离部署（`06/run_with_trt_llm.py`）

### C. 长序列吞吐骤降（疑似 kernel 退化）
1. 跑 `python -m 03_kernel_degradation.experiments.kernel_degradation_scan`
2. 检查 `kernel_inspector.detect()` 报告的后端
3. 必要时 `fixes/force_flash_attn_patch.apply(force_varlen=True)`
4. **已知盲区**：退化检测的判据是 `observed > baseline × ratio`（默认 ratio=2），
   所以 **2 倍以内的退化一律漏报**。要更灵敏就下调 `ratio_threshold`，
   代价是正常抖动也会报警。

### D. 生成后半段重复/跑偏
1. 启用 `04_task_flow_management/quality_monitor.py`
   （判据：4-gram 重复率 ≥ 0.25 或连续 16 token 内 ≤2 个不同值）
2. 退化时提前截断 + 触发重新生成（checkpoint 续写）
3. 自检：正常文本的 repeat_score 参考值 **0.212**（端到端 pipeline 实测）；
   若你的业务文本平时就在 0.25 附近，说明阈值需要按业务重新标定
   （`python -m 04_task_flow_management.tests.test_task_flow`）

### E. 显存吃紧 / OOM
1. 先算清楚该有多少：`python -m 05_kv_lifecycle.experiments.kv_capacity_scan`
   （实测：llama3-8b 8K 请求 = 1.0 GiB，32 并发 = 32 GiB）
2. 设 `05_kv_lifecycle/budget_enforcer.py` 预算水位线（≥85% 触发 swap，≥100% 触发 abort）
3. 启用 `hierarchical_cache.py` GPU→CPU→磁盘三级缓存
   （实测：GPU 承担 97.8% 命中，74 个 block 换出到 CPU，0 miss）
4. 定期 `block_recycling.defrag()` 减少碎片
   —— 它返回 `{旧 bid: 新 bid}` 映射，**调用方必须按它更新自己的块表**

### F. 请求"跑着跑着不见了"（无结果、也没报错）
历史缺陷：调度器在 KV 准入失败时会把该请求从等待队列弹出丢弃。
现在 `has_work` 覆盖 waiting/running/low_priority，驱动循环不会提前收工，
且未完成请求会被如实统计进 `unfinished`。回归用例：

```bash
python -m 01_batch_scheduler.tests.test_no_request_loss
```
