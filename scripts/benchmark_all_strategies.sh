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

# 解析 Python 解释器：很多 Linux 发行版（如 Ubuntu 22.04）只有 python3、没有 python。
# 原先脚本硬编码 `python`，实测在真实机器上直接 `command not found`（exit 127）。
# 现在按 PYTHON 环境变量 → python3 → python 的顺序解析。
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
else
  PY=""
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "错误：找不到 python3 或 python，请用 PYTHON=/path/to/python 指定" >&2
  exit 1
fi

echo "=== 全部实验（调度 / P-D / kernel / KV / 端到端）==="
"$PY" scripts/run_all_experiments.py

echo
echo "=== 渲染对齐的 Markdown 结果表 ==="
"$PY" scripts/render_results_md.py

echo
echo "=== 校验文档数字未漂移 ==="
"$PY" scripts/check_results_drift.py

echo
echo "=== 回归测试 ==="
"$PY" -m pytest
