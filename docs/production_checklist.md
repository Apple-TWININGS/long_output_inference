# 生产环境上线 Checklist

## 上线前

- [ ] 跑通 `python scripts/run_all_experiments.py`，确认 6 个实验全部 OK
- [ ] 跑通 `python -m pytest`（39 个回归用例全绿）
- [ ] 确认调度器选型与业务 SLA 匹配 —— **这是最容易踩的坑**：
      v2 让短请求 P99 −51.2%，但长请求 P99 +53.1% 且可能被饿死；
      长请求有 SLA 就必须用 v3。用 `scripts/simulate_long_tail.sh` 或
      `python -m 01_batch_scheduler.tests.test_starvation` 验证你的负载下谁被牺牲
- [ ] 用真实负载验证 P99 达标，并同时记录**长请求**与**短请求**两个 P99
- [ ] 确认分位口径是最近秩（`⌈q/100·N⌉−1`），不是 `int(N*0.99)`
- [ ] 确认 chunked prefill chunk size 已按目标 decode 延迟调优（02 层）
      且 `tune()` 返回的 `feasible` 为 True
- [ ] 确认长上下文 kernel 选择正确（`kernel_inspector` + `test_kernel_path.py`），
      并知道 2 倍以内的退化检测不到
- [ ] 按 `kv_math` 复算 KV 需求与并发上限（`python -m 05_kv_lifecycle.experiments.kv_capacity_scan`）
- [ ] 确认 KV 预算水位线设置合理（05 层 `BudgetEnforcer`：swap ≥0.85 / abort ≥1.0）
- [ ] 确认质量监控阈值适配业务（`QualityMonitor` repeat_threshold / stuck_run）；
      参考基线：正常文本 repeat_score ≈ 0.212

## 上线时

- [ ] 部署 `scripts/deploy_monitoring.sh` 的监控采集
- [ ] 启用 `profiler/trace_cpu_blocking.py` 观察 decode 节奏
      （`summary()` 会给 step P50/P99 与 blocked_ratio）
- [ ] 端到端 pipeline 先用小流量灰度（`06/end_to_end_novel_generation.py`）

## 上线后

- [ ] 观察尾延迟曲线，对比上线前后 P50/P99（**长短请求分开看**）
- [ ] 观察 KV cache 命中率与 swap 频率（05 层 stats：hits/misses/hit_rate/dropped_mb）
- [ ] 观察 `kv_over_budget_steps`：准入时算得再准，KV 也会随生成增长而膨胀
      （实测：预算 700 blocks 时运行期峰值 788，1481/12000 步超预算）
- [ ] 观察长生成质量告警次数（04 层 QualityMonitor）
- [ ] 观察请求完成率与 `unfinished` 计数 —— 任何"没结果也没报错"的请求都属此类
- [ ] 定期重跑实验并 `render_results_md.py` 对比 `docs/results/summary.md`，防止配置回退
