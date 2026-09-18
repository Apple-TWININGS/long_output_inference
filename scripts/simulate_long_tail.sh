#!/usr/bin/env bash
# simulate_long_tail.sh — 长尾场景：8K 输出阻塞 2K/短输出，并验证长请求不被饿死。
#
# Windows 上的等价命令：
#     python -m 01_batch_scheduler.tests.test_long_tail
#     python -m 01_batch_scheduler.tests.test_starvation
set -e
cd "$(dirname "$0")/.."

echo "=== 长尾场景模拟（短请求被 8K 长请求阻塞）==="
python -m 01_batch_scheduler.tests.test_long_tail

echo
echo "=== 持续短请求压力（验证长请求不被饿死 + KV 硬上限）==="
python -m 01_batch_scheduler.tests.test_starvation

echo
echo "=== 完整对比基准（含两个场景的 P50/P99 表）==="
python -m 01_batch_scheduler.benchmarks.benchmark_tail_latency
