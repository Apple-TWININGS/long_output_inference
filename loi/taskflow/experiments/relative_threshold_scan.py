"""
experiments/relative_threshold_scan.py — 绝对阈值跨模型失败，那"相对阈值"能不能救？

背景（审稿意见指出的问题）：
  repeat_score 的**绝对**阈值不可跨模型搬运。1.5B 上最优的 0.02 搬到 7B 上是
  100% 误报，因为两个模型的健康基线本身差 2.75 倍（0.016 vs 0.044）。

本脚本检验一个直接的修正：不设绝对阈值，而设**相对阈值**

    trigger  ⟺  repeat_score > multiplier × healthy_baseline(model)

其中 healthy_baseline 来自该模型自己的标定（默认取健康组的 P50）。如果相对阈值
在两个模型上给出相近的假阳性/检出率，那么"不可移植"这个问题就被降级为
"需要先跑一次标定"，而不是"指标本身是死路"。

注意本脚本能回答什么、不能回答什么：
  - 能：相对阈值是否让**假阳性侧**变得可移植（这正是审稿人指出的矛盾）
  - 不能：它仍然是字符 4-gram 口径。语义漂移（不重复但跑题）依然看不见，
    那需要语义熵/双向蕴含一类的判据，属于另一个量级的工作（见 PAPER §7）。

用法：
    python -m loi.taskflow.experiments.relative_threshold_scan \\
        --one-5b docs/results/quality_threshold.json \\
        --seven-b docs/results/quality_threshold_7b.json \\
        --out docs/results/quality_relative_threshold.json
"""

from __future__ import annotations

import argparse
import json

HEALTHY = "healthy_temp0.9"
# 与 calibrate_quality_threshold.py 的退化组定义保持一致
DEGENERATE = ("low_entropy_temp0.2", "greedy", "loop_bait")


def load_model(path: str) -> dict:
    d = json.load(open(path, encoding="utf-8"))
    groups = d["groups"]
    healthy = groups[HEALTHY]
    baseline = healthy["p50"]
    if baseline <= 0:
        # P50 可能为 0；退化为用健康组的最小非零值，避免除零
        nz = [s for s in healthy["repeat_scores"] if s > 0]
        baseline = min(nz) if nz else 1e-6
    return {
        "path": path,
        "baseline_p50": baseline,
        "healthy": healthy["repeat_scores"],
        "degenerate": {g: groups[g]["repeat_scores"] for g in DEGENERATE},
        "max_healthy": max(healthy["repeat_scores"]),
    }


def scan(model: dict, multipliers) -> list:
    """在给定的 multiplier 上扫，返回 [(mult, fp_rate, detection_rate)]。"""
    thr_of = lambda m: m * model["baseline_p50"]  # noqa: E731
    n_healthy = len(model["healthy"])
    deg = [s for g in model["degenerate"].values() for s in g]
    out = []
    for m in multipliers:
        t = thr_of(m)
        fp = sum(1 for s in model["healthy"] if s > t) / n_healthy
        det = sum(1 for s in deg if s > t) / len(deg)
        out.append({"multiplier": m, "threshold": round(t, 5),
                    "fp_rate": round(fp, 3), "detection": round(det, 3)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one-5b", default="docs/results/quality_threshold.json")
    ap.add_argument("--seven-b", default="docs/results/quality_threshold_7b.json")
    ap.add_argument("--out", default="docs/results/quality_relative_threshold.json")
    args = ap.parse_args(argv)

    m15 = load_model(args.one_5b)
    m7 = load_model(args.seven_b)
    mults = [2, 3, 5, 8, 10, 15, 20, 25]

    print("=== 两个模型的健康基线（相对阈值的归一化分母）===")
    for name, m in (("1.5B", m15), ("7B", m7)):
        print(f"  {name:5s} healthy P50={m['baseline_p50']:.4f} "
              f"max={m['max_healthy']:.4f}")
    ratio = m7["baseline_p50"] / m15["baseline_p50"]
    print(f"  基线之比 7B/1.5B = {ratio:.2f}×  ← 绝对阈值不可移植的根源\n")

    s15, s7 = scan(m15, mults), scan(m7, mults)
    print("=== 相对阈值扫描：trigger ⟺ score > multiplier × healthy_P50 ===")
    print(f"{'mult':>5} {'1.5B thr':>9} {'1.5B FP':>8} {'1.5B det':>9} "
          f"{'7B thr':>8} {'7B FP':>7} {'7B det':>8}  {'两侧都 0 FP?':>12}")
    print("-" * 78)
    both_zero = []
    for a, b in zip(s15, s7):
        ok = (a["fp_rate"] == 0.0 and b["fp_rate"] == 0.0)
        if ok:
            both_zero.append(a["multiplier"])
        print(f"{a['multiplier']:>5} {a['threshold']:>9.4f} {a['fp_rate']:>8.0%} "
              f"{a['detection']:>9.0%} {b['threshold']:>8.4f} {b['fp_rate']:>7.0%} "
              f"{b['detection']:>8.0%}  {'yes' if ok else 'no':>12}")

    print(f"\n两个模型都零误报的 multiplier: {both_zero}")
    if both_zero:
        best = max(both_zero, key=lambda m: min(
            s15[[x['multiplier'] for x in s15].index(m)]["detection"],
            s7[[x['multiplier'] for x in s7].index(m)]["detection"]))
        d15 = s15[[x['multiplier'] for x in s15].index(best)]["detection"]
        d7 = s7[[x['multiplier'] for x in s7].index(best)]["detection"]
        print(f"取其最小检出率最高者: {best}× → 检出 1.5B {d15:.0%} / 7B {d7:.0%}")
        print(f"对比绝对阈值：1.5B 最优 0.02 在 7B 上 100% 误报")
        print("→ 相对阈值把\"假阳性不可移植\"降级为\"需先跑一次标定\"。")

    doc = {
        "question": "repeat_score 的绝对阈值不可跨模型；相对阈值是否可移植？",
        "baseline_definition": "该模型自己健康组的 repeat_score P50",
        "baselines": {"1.5B": m15["baseline_p50"], "7B": m7["baseline_p50"],
                      "ratio_7b_over_1_5b": round(ratio, 3)},
        "scan_1_5b": s15,
        "scan_7b": s7,
        "multipliers_with_zero_fp_on_both": both_zero,
        "caveat": "仍是字符 4-gram 口径；语义漂移（不重复但跑题）看不见，"
                  "那需要语义熵一类的判据，不在本次测量范围内。",
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
