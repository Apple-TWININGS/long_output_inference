"""
scripts/check_results_drift.py — CI guard: keep the documented numbers equal to the
numbers the code actually produces.

The repository's central promise is that every figure in the documentation can be
reproduced. This script turns that promise into an executable check:

  1. re-run every experiment and compare against the committed
     `docs/results/experiment_results.json`;
  2. re-render the Markdown and compare against the committed
     `docs/results/summary.md`;
  3. on any mismatch, exit non-zero and print exactly where it differs.

**Volatile fields are excluded** (timestamps, Python version, platform, wall-clock
durations). Without that, every run would differ in metadata and the check would be
permanently red — and therefore ignored.

Usage:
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

# Fields that differ on every run: only experiment *values* take part in the comparison.
VOLATILE_KEYS = {"generated_at", "python", "platform", "wall_time_s", "elapsed_s",
                 "elapsed_ms"}

RESULT_JSON = os.path.join(_ROOT, "docs", "results", "experiment_results.json")
SUMMARY_MD = os.path.join(_ROOT, "docs", "results", "summary.md")


def strip_volatile(obj):
    """Recursively drop volatile fields."""
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items()
                if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


def _diff_paths(a, b, path="") -> list:
    """Return every differing path (a = committed, b = fresh run)."""
    out = []
    if type(a) is not type(b):
        # Show the values too, otherwise "int vs float" tells you nothing about what moved.
        return [f"{path or '<root>'}: {a!r} ({type(a).__name__}) -> "
                f"{b!r} ({type(b).__name__})"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(f"{path}.{k}: added in this run: {b[k]!r}")
            elif k not in b:
                out.append(f"{path}.{k}: missing (committed has {a[k]!r})")
            else:
                out += _diff_paths(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length differs {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += _diff_paths(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {a!r} -> {b!r}")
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
            # A corrupt results file (e.g. written by an editor that added a BOM)
            # should produce a readable error, not a traceback that looks like the
            # checker itself is broken.
            hint = ""
            if text.startswith("\ufeff"):
                hint = " (file starts with a UTF-8 BOM; save it as UTF-8 without BOM)"
            raise SystemExit(f"[drift] FAIL: {label} is not valid JSON{hint}: {exc}")

    committed = _load(raw_committed, RESULT_JSON)
    fresh = _load(raw_fresh, "this run's results")

    problems = []

    # 2) compare experiment values
    diffs = _diff_paths(strip_volatile(committed), strip_volatile(fresh))
    if diffs:
        problems.append("experiment_results.json differs from this run:")
        problems += [f"    {d}" for d in diffs[:40]]
        if len(diffs) > 40:
            problems.append(f"    ... ({len(diffs)} differences in total)")

    # 3) compare the rendered Markdown
    rendered = renderer.render(fresh)
    with open(SUMMARY_MD, encoding="utf-8") as f:
        committed_md = f.read()
    if rendered.strip() != committed_md.strip():
        problems.append("docs/results/summary.md does not match the latest experiments "
                        "(re-run render_results_md.py and commit the result)")

    if problems:
        print("[drift] FAIL: the documented numbers no longer match the code:")
        for p in problems:
            print(p)
        print("\nFix: python scripts/run_all_experiments.py && "
              "python scripts/render_results_md.py, then commit the results.")
        return 1

    print("[drift] OK: documented numbers match this run "
          "(volatile fields excluded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
