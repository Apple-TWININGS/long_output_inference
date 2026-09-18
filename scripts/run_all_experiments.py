"""
scripts/run_all_experiments.py — 一键跑完全部实验，并把结果落盘成 JSON。

为什么需要它：
  仓库原有的 `scripts/*.sh` 依赖 bash，在 Windows 上根本跑不起来
  （README 的"快速开始"因此在 Windows 上完全失效）；而且 .sh 只把结果
  打到 stdout，没法回溯"文档里的数字是从哪次实验来的"。

本脚本用 importlib 直接调用各实验模块的 `collect()`：
  - 跨平台（Windows / Linux / macOS 都是同一条命令）
  - 结果同时打印到终端并写入 docs/results/experiment_results.json
  - 任何一个实验失败都会以非 0 退出码结束，便于接 CI

用法：
    python scripts/run_all_experiments.py
    python scripts/run_all_experiments.py --quiet      # 只写 JSON，不打印明细
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RESULT_PATH = os.path.join(_ROOT, "docs", "results", "experiment_results.json")

EXPERIMENTS = [
    ("01 调度尾延迟 / 防饿死",
     "01_batch_scheduler.benchmarks.benchmark_tail_latency"),
    ("02 chunked prefill chunk size 调优",
     "02_prefill_decode_cpu_gpu.experiments.tune_chunk_size"),
    ("02 prefill/decode 分离 vs 交织",
     "02_prefill_decode_cpu_gpu.experiments.compare_disaggregated"),
    ("03 kernel 选择与退化检测",
     "03_kernel_degradation.experiments.kernel_degradation_scan"),
    ("05 KV 容量与三级缓存",
     "05_kv_lifecycle.experiments.kv_capacity_scan"),
    ("06 端到端小说生成 pipeline",
     "06_integration_examples.end_to_end_novel_generation"),
]


def _jsonable(obj):
    """把 dataclass / tuple / Enum 等转成可 JSON 序列化的结构。"""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "value"):            # Enum
        return _jsonable(obj.value)
    if hasattr(obj, "__dict__"):         # dataclass / 普通对象
        return {k: _jsonable(v) for k, v in vars(obj).items()
                if not k.startswith("_")}
    return str(obj)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="跑完所有长输出推理实验")
    parser.add_argument("--quiet", action="store_true", help="不打印实验明细")
    parser.add_argument("--out", default=RESULT_PATH, help="结果 JSON 输出路径")
    args = parser.parse_args(argv)

    verbose = not args.quiet
    results, failures = {}, []
    t_start = time.time()

    for title, module_name in EXPERIMENTS:
        if verbose:
            print(f"\n{'=' * 78}\n=== {title}  [{module_name}]\n{'=' * 78}")
        t0 = time.time()
        try:
            mod = importlib.import_module(module_name)
            payload = mod.collect(verbose=verbose)
            results[module_name] = _jsonable(payload)
            if verbose:
                print(f"--- OK  ({time.time() - t0:.2f}s)")
        except Exception as exc:                      # noqa: BLE001
            failures.append({"module": module_name, "error": repr(exc)})
            print(f"--- FAILED [{module_name}]: {exc!r}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "step_ms": 20.0,
        "wall_time_s": round(time.time() - t_start, 2),
        "failures": failures,
        "experiments": results,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # newline="\n"：Windows 上 Python 文本模式会把 \n 转成 CRLF，
    # 导致工作区文件与仓库内（.gitattributes 规定 LF）字节不一致。
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 78}")
    print(f"共 {len(EXPERIMENTS)} 个实验，失败 {len(failures)} 个，"
          f"耗时 {report['wall_time_s']}s")
    # Windows 上输出路径可能在不同盘符，relpath 会抛 ValueError
    try:
        shown = os.path.relpath(args.out, _ROOT)
    except ValueError:
        shown = args.out
    print(f"结果已写入: {shown}")
    for f_ in failures:
        print(f"  ✗ {f_['module']}: {f_['error']}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
