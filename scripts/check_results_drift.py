"""
scripts/check_results_drift.py — CI 守卫：确保"文档里的数字"和"代码跑出来的数字"一致。

这个仓库最核心的承诺是"文档中每个数字都能跑出来"。本脚本把该承诺变成可执行的检查：

  1. 重跑全部实验，与已提交的 docs/results/experiment_results.json 比较；
  2. 重新渲染 Markdown，与已提交的 docs/results/summary.md 比较；
  3. 任一不一致 → 非 0 退出，并打印差异位置。

**易变字段会被剔除**（时间戳、Python 版本、平台、墙钟耗时），
否则每次运行的元数据都不同，校验永远为红、最后被人无视。

用法：
    python scripts/check_results_drift.py
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# 每次运行都不同的字段：只保留"实验数值"参与比较
VOLATILE_KEYS = {"generated_at", "python", "platform", "wall_time_s", "elapsed_s",
                 "elapsed_ms"}

RESULT_JSON = os.path.join(_ROOT, "docs", "results", "experiment_results.json")
SUMMARY_MD = os.path.join(_ROOT, "docs", "results", "summary.md")


def strip_volatile(obj):
    """递归剔除易变字段。"""
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items()
                if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


def _diff_paths(a, b, path="") -> list:
    """返回所有不同的路径（a=已提交，b=新跑）。"""
    out = []
    if type(a) is not type(b):
        # 类型不同也要把值显示出来，否则只看到"int vs float"不知道差在哪
        return [f"{path or '<root>'}: {a!r} ({type(a).__name__}) → "
                f"{b!r} ({type(b).__name__})"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}.{k}: 新增 {b[k]!r}")
            elif k not in b:
                out.append(f"{path}.{k}: 缺失（提交里有 {a[k]!r}）")
            else:
                out += _diff_paths(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: 长度不同 {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += _diff_paths(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {a!r} → {b!r}")
    return out


def main() -> int:
    runner = importlib.import_module("scripts.run_all_experiments")
    renderer = importlib.import_module("scripts.render_results_md")

    # 1) 重跑实验到临时文件（不动仓库里的结果）
    tmp = os.path.join(tempfile.mkdtemp(), "fresh_results.json")
    rc = runner.main(["--quiet", "--out", tmp])
    if rc != 0:
        print("[drift] 实验运行失败，无法校验")
        return rc

    with open(RESULT_JSON, encoding="utf-8") as f:
        raw_committed = f.read()
    with open(tmp, encoding="utf-8") as f:
        raw_fresh = f.read()

    def _load(text: str, label: str):
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            # 结果文件损坏（例如被带 BOM 的编辑器写过）时给出可读报错，
            # 而不是丢一串 traceback 让人以为校验器坏了
            hint = ""
            if text.startswith("\ufeff"):
                hint = "（文件带 UTF-8 BOM，请以 UTF-8 无 BOM 保存）"
            raise SystemExit(f"[drift] ✗ {label} 不是合法 JSON{hint}: {exc}")

    committed = _load(raw_committed, RESULT_JSON)
    fresh = _load(raw_fresh, "本次实验结果")

    problems = []

    # 2) 比较实验数值
    diffs = _diff_paths(strip_volatile(committed), strip_volatile(fresh))
    if diffs:
        problems.append("experiment_results.json 与本次运行不一致：")
        problems += [f"    {d}" for d in diffs[:40]]
        if len(diffs) > 40:
            problems.append(f"    ...（共 {len(diffs)} 处差异）")

    # 3) 比较渲染出的 Markdown
    rendered = renderer.render(fresh)
    with open(SUMMARY_MD, encoding="utf-8") as f:
        committed_md = f.read()
    if rendered.strip() != committed_md.strip():
        problems.append("docs/results/summary.md 与最新实验不一致"
                        "（请重跑 render_results_md.py 并提交）")

    if problems:
        print("[drift] ✗ 文档数字已与代码脱节：")
        for p in problems:
            print(p)
        print("\n修复：python scripts/run_all_experiments.py && "
              "python scripts/render_results_md.py，然后提交结果文件。")
        return 1

    print("[drift] ✓ 文档数字与本次实验完全一致（易变字段已剔除）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
