#!/usr/bin/env bash
# simulate_long_tail.sh — 长尾场景：8K 输出阻塞 2K/短输出，并验证长请求不被饿死。
#
# Windows 上的等价命令：
#     python -m 01_batch_scheduler.tests.test_long_tail
#     python -m 01_batch_scheduler.tests.test_starvation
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

echo "=== 长尾场景模拟（短请求被 8K 长请求阻塞）==="
"$PY" -m 01_batch_scheduler.tests.test_long_tail

echo
echo "=== 持续短请求压力（验证长请求不被饿死 + KV 硬上限）==="
"$PY" -m 01_batch_scheduler.tests.test_starvation

echo
echo "=== 完整对比基准（含两个场景的 P50/P99 表）==="
"$PY" -m 01_batch_scheduler.benchmarks.benchmark_tail_latency
