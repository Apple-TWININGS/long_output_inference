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
    ("01 Scheduling — tail latency / starvation",
     "loi.scheduler.benchmarks.benchmark_tail_latency"),
    ("02 Chunked prefill — chunk-size tuning",
     "loi.prefill_decode.experiments.tune_chunk_size"),
    ("02 Prefill/decode — disaggregated vs colocated",
     "loi.prefill_decode.experiments.compare_disaggregated"),
    ("03 Kernel selection and degradation detection",
     "loi.kernel.experiments.kernel_degradation_scan"),
    ("05 KV capacity and the three-tier cache",
     "loi.kv.experiments.kv_capacity_scan"),
    ("06 End-to-end novel-generation pipeline",
     "loi.integration.end_to_end_novel_generation"),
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
    parser = argparse.ArgumentParser(
        description="Run every long-output inference experiment")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print per-experiment detail")
    parser.add_argument("--out", default=RESULT_PATH,
                        help="path of the results JSON to write")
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
    # newline="\n" keeps the working tree byte-identical to the repository
    # (.gitattributes mandates LF); Python's text mode writes CRLF on Windows.
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 78}")
    print(f"{len(EXPERIMENTS)} experiments, {len(failures)} failed, "
          f"{report['wall_time_s']}s")
    # On Windows the output path may live on a different drive; relpath raises there.
    try:
        shown = os.path.relpath(args.out, _ROOT)
    except ValueError:
        shown = args.out
    print(f"results written to: {shown}")
    for f_ in failures:
        print(f"  x {f_['module']}: {f_['error']}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
