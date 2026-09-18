#!/usr/bin/env bash
# benchmark_all_strategies.sh — 一键跑所有方案的对比基准（Linux / macOS）。
#
# Windows 上没有 bash，请直接跑等价的跨平台命令（README「快速开始」）：
#     python scripts/run_all_experiments.py
#     python scripts/render_results_md.py
#
# 本脚本内部调用的也是同一个运行器，保证两条路径结果一致。
set -e
cd "$(dirname "$0")/.."

echo "=== 全部实验（调度 / P-D / kernel / KV / 端到端）==="
python scripts/run_all_experiments.py

echo
echo "=== 渲染对齐的 Markdown 结果表 ==="
python scripts/render_results_md.py

echo
echo "=== 回归测试 ==="
python -m pytest
