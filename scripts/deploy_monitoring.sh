#!/usr/bin/env bash
# deploy_monitoring.sh — 部署长输出推理服务的监控采集（示例）。
# 实际生产可对接 Prometheus + Grafana；此处仅输出采集命令与指标清单。
set -e
echo "[monitor] 部署长输出推理监控..."
echo "  - 采集指标: decode_step_ms, prefill_ms, kv_used_blocks, kv_over_budget_steps,"
echo "              fallback_alerts, request_unfinished, short_p99_ms, long_p99_ms"
echo "  - 推荐面板: 长/短请求 P50/P99（必须分开看）、KV 三层占用与命中率、"
echo "              kernel 退化告警、质量退化告警次数"
echo "  - 采集命令（示例）:"
echo "      python -m 01_batch_scheduler.benchmarks.benchmark_tail_latency"
echo "      python -m 03_kernel_degradation.experiments.kernel_degradation_scan"
echo "      python -m 05_kv_lifecycle.experiments.kv_capacity_scan"
echo "  - 基线数值: docs/results/summary.md（由 scripts/run_all_experiments.py 生成）"
echo "[monitor] 完成（请按实际环境接入 Prometheus/Grafana）"
