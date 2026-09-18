"""
scripts/render_results_md.py — render docs/results/experiment_results.json into
                docs/results/summary.md (aligned Markdown tables).

This keeps the numbers in the documentation tied to what the code actually produced:
no hand-copied figures, no stale values left behind after a parameter change.

Usage:
    python scripts/run_all_experiments.py     # first: run experiments -> JSON
    python scripts/render_results_md.py       # then: render JSON -> Markdown
"""

from __future__ import annotations

import importlib
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_ru = importlib.import_module("loi.reporting")
md_table = _ru.to_markdown_table

RESULT_JSON = os.path.join(_ROOT, "docs", "results", "experiment_results.json")
OUT_MD = os.path.join(_ROOT, "docs", "results", "summary.md")


def _exp(report: dict, name: str) -> dict:
    for key, val in report["experiments"].items():
        if key.endswith(name):
            return val
    raise KeyError(f"experiment not found in results: {name}")


def render(report: dict) -> str:
    L = []
    L.append("# Experiment Results (auto-generated — do not edit by hand)")
    L.append("")
    # Deliberately no generation timestamp / host info here: those differ on every run
    # and would make the CI "results have not drifted" check fail forever.
    # Provenance metadata lives in the JSON.
    L.append(f"- Simulation clock: 1 decode step = {report['step_ms']:.0f} ms "
             f"(virtual time — deterministic and platform-independent)")
    L.append("- Raw data: `docs/results/experiment_results.json` "
             "(includes timestamp and host metadata)")
    L.append("")
    L.append("Regenerate with: `python scripts/run_all_experiments.py && "
             "python scripts/render_results_md.py`")
    L.append("")

    # ---------- 01 scheduling ----------
    sched = _exp(report, "benchmark_tail_latency")
    burst, sustained = sched["scenarios"][0], sched["scenarios"][1]
    L.append("## 01 Scheduling — burst long-tail scenario")
    L.append("")
    L.append(f"Workload: {burst['params']['n_long']} long requests "
             f"({burst['params']['kv_blocks']}-block KV budget) plus "
             f"{burst['params']['n_short']} short requests arriving at once; "
             f"batch = {burst['params']['batch_size']}, "
             f"KV = {burst['params']['kv_blocks']} blocks. Latencies in ms.")
    L.append("")
    L.append(md_table(
        ["Policy", "Short P50", "Short P99", "Long P50", "Long P99", "Done",
         "Makespan (s)", "KV peak"],
        [[r["name"], f"{r['short_P50_ms']:.0f}", f"{r['short_P99_ms']:.0f}",
          f"{r['long_P50_ms']:.0f}", f"{r['long_P99_ms']:.0f}",
          f"{r['completed']}/{r['submitted']}", f"{r['makespan_s']:.0f}",
          str(r["kv_peak_blocks"])] for r in burst["results"]]))
    L.append("")
    base = burst["results"][0]
    L.append("Change relative to v1 (FCFS):")
    L.append("")
    L.append(md_table(
        ["Policy", "Short P99 change", "Long P99 change"],
        [[r["name"],
          f"{(r['short_P99_ms'] / base['short_P99_ms'] - 1) * 100:+.1f}%",
          f"{(r['long_P99_ms'] / base['long_P99_ms'] - 1) * 100:+.1f}%"]
         for r in burst["results"][1:]]))
    L.append("")

    L.append("## 01 Scheduling — sustained pressure (starvation guarantee)")
    L.append("")
    L.append(f"Workload: {sustained['params']['n_long']} long requests plus "
             f"{sustained['params']['n_short']} short requests (batch saturated at t=0, "
             f"then one arrival every {sustained['params']['arrival_gap_steps']} steps); "
             f"limit {sustained['params']['max_steps']} steps.")
    L.append("")
    L.append(md_table(
        ["Policy", "Completed / total", "Long requests done", "Long P99 (ms)",
         "Preemptions"],
        [[r["name"], f"{r['completed']}/{r['submitted']}",
          f"{r['long_n']}/{sustained['params']['n_long']}",
          f"{r['long_P99_ms']:.0f}" if r["long_n"] == sustained["params"]["n_long"]
          else "**not completed**",
          str(r["preemptions"])] for r in sustained["results"]]))
    L.append("")

    # ---------- 02 ----------
    chunk = _exp(report, "tune_chunk_size")
    L.append("## 02 Chunked prefill — chunk-size tuning")
    L.append("")
    L.append(f"Model: `decode_step_ms(chunk) = {chunk['params']['base_decode_ms']} + "
             f"{chunk['params']['k']} * chunk`, target ≤ "
             f"{chunk['params']['target_decode_ms']} ms.")
    L.append("")
    L.append(md_table(
        ["chunk", "decode_step_ms", "prefill overhead", "prefill total (ms)",
         "meets target"],
        [[str(r["chunk"]), f"{r['decode_step_ms']:.2f}",
          f"{r['prefill_overhead']:.3f}", f"{r['prefill_total_ms']:.1f}",
          "yes" if r["meets_target"] else "no"] for r in chunk["scan"]]))
    L.append("")
    L.append(f"Best: `chunk_size={chunk['best']['chunk_size']}`, "
             f"expected decode step {chunk['best']['expected_decode_step_ms']} ms, "
             f"prefill overhead ×{chunk['best']['prefill_overhead_ratio']}.")
    L.append("")

    pd = _exp(report, "compare_disaggregated")
    L.append("## 02 Prefill/decode — disaggregated vs colocated")
    L.append("")
    L.append(f"Workload {pd['params']['input_len']} in / {pd['params']['output_len']} out, "
             f"decode step budget {pd['params']['decode_budget_ms']} ms. "
             f"Step-latency distributions are model assumptions; substitute a real profile.")
    L.append("")
    L.append(md_table(
        ["Deployment", "decode P50", "decode P95", "decode P99", "stdev",
         "decode total (s)", "end-to-end (s)", "steps over budget"],
        [[r["mode"], f"{r['decode_p50_ms']:.1f}", f"{r['decode_p95_ms']:.1f}",
          f"{r['decode_p99_ms']:.1f}", f"{r['decode_sd_ms']:.1f}",
          f"{r['decode_total_s']:.1f}", f"{r['e2e_s']:.1f}",
          f"{r['steps_over_budget_ratio']:.1%}"] for r in pd["results"]]))
    L.append("")
    v = pd["verdict"]
    L.append(f"- decode total time: **-{v['decode_total_reduction_pct']}%**")
    L.append(f"- decode P99: **-{v['decode_p99_reduction_pct']}%**")
    L.append(f"- steps over budget: {v['over_budget_ratio_before']:.1%} → "
             f"{v['over_budget_ratio_after']:.1%}")
    L.append("")

    # ---------- 03 ----------
    kern = _exp(report, "kernel_degradation_scan")
    L.append("## 03 Kernel selection and degradation detection")
    L.append("")
    L.append(f"varlen threshold: `seq_len > {kern['params']['varlen_threshold']}` "
             f"(shared constant between the inspector and the selector).")
    L.append("")
    L.append(md_table(
        ["seq_len", "recommended kernel", "varlen capable"],
        [[str(r["seq_len"]), r["recommended"], "yes" if r["supports_varlen"] else "no"]
         for r in kern["kernel_choices"]]))
    L.append("")
    L.append(f"Degradation-detection sensitivity (baseline "
             f"{kern['params']['baseline_ms_at_4k']} ms at 4K, alert ratio "
             f"×{kern['params']['alert_ratio']:.0f}):")
    L.append("")
    L.append(md_table(
        ["seq_len", "baseline (ms)", "alert threshold (ms)",
         "degradation ×1.5", "×2.0", "×4.0"],
        [[str(r["seq_len"]), f"{r['baseline_ms']:.1f}",
          f"{r['alert_threshold_ms']:.1f}",
          "detected" if r["detected"]["×1.5"] else "missed",
          "detected" if r["detected"]["×2.0"] else "missed",
          "detected" if r["detected"]["×4.0"] else "missed"]
         for r in kern["fallback_detection"]]))
    L.append("")

    # ---------- 05 ----------
    kv = _exp(report, "kv_capacity_scan")
    L.append("## 05 KV capacity and the three-tier cache")
    L.append("")
    L.append(f"Sequence length {kv['params']['seq_len']} tokens, single "
             f"{kv['params']['gpu_gb']:.0f} GB GPU at 90% utilization.")
    L.append("")
    L.append(md_table(
        ["Model", "KV/token (KiB)", "8K total (GiB)", "per 1K-token block (MiB)",
         "max concurrency"],
        [[r["model"], f"{r['kv_per_token_kib']}", f"{r['kv_gb_at_8k']}",
          f"{r['block_mib']}", str(r["max_concurrency_80g"])]
         for r in kv["model_table"]]))
    L.append("")
    cs = kv["cache_simulation"]
    L.append(f"Three-tier cache simulation: {kv['params']['n_requests']} x "
             f"{kv['params']['seq_len']}-token requests = {cs['total_blocks']} blocks x "
             f"{cs['block_mib']:.0f} MiB = **{cs['total_kv_gib']} GiB** of KV.")
    L.append("")
    L.append(md_table(
        ["Tier", "Capacity (MiB)", "Used (MiB)", "Blocks", "Hits", "Hit share"],
        [["GPU", str(kv["params"]["gpu_mb"]), f"{cs['gpu_used_mb']:.0f}",
          str(cs["gpu_blocks"]), str(cs["hits"]["gpu"]),
          f"{cs['hits']['gpu'] / cs['accesses']:.1%}"],
         ["CPU", str(kv["params"]["cpu_mb"]), f"{cs['cpu_used_mb']:.0f}",
          str(cs["cpu_blocks"]), str(cs["hits"]["cpu"]),
          f"{cs['hits']['cpu'] / cs['accesses']:.1%}"],
         ["Disk", str(kv["params"]["disk_mb"]), f"{cs['disk_used_mb']:.0f}",
          str(cs["disk_blocks"]), str(cs["hits"]["disk"]),
          f"{cs['hits']['disk'] / cs['accesses']:.1%}"]]))
    L.append("")
    L.append(f"- {cs['accesses']} accesses, hit rate {cs['hit_rate']:.1%}, "
             f"misses {cs['misses']}")
    L.append(f"- Blocks migrated off GPU: {cs['migrated_blocks']}")
    L.append(f"- Earliest blocks revived on checkpoint resume: "
             f"{cs['revived_blocks']} succeeded")
    L.append("")

    # ---------- 06 ----------
    e2e = _exp(report, "end_to_end_novel_generation")["result"]
    L.append("## 06 End-to-end novel-generation pipeline")
    L.append("")
    L.append(md_table(
        ["Metric", "Value"],
        [["Generated tokens", str(e2e["tokens"])],
         ["Progress", f"{e2e['progress']:.0%}"],
         ["Checkpoints", str(e2e["checkpoints"])],
         ["Checkpoint positions",
          ", ".join(str(s) for s in e2e["checkpoint_steps"])],
         ["KV per block", f"{e2e['kv_axis']['kv_mib_per_block']} MiB"],
         ["KV total at 8192 tokens",
          f"{e2e['kv_axis']['kv_gb_at_max_tokens']} GiB"],
         ["GPU used", f"{e2e['cache_stats']['gpu_used_mb']:.0f} MiB"],
         ["CPU used", f"{e2e['cache_stats']['cpu_used_mb']:.0f} MiB"],
         ["Blocks migrated off GPU", str(e2e["migrated_blocks"])],
         ["Blocks revived on resume", str(e2e["revived_blocks"])],
         ["KV budget actions", ", ".join(f"{k}×{v}" for k, v in
                                         e2e["kv_budget_actions"].items() if v)],
         ["Kernel selection", ", ".join(f"{k}×{v}" for k, v in
                                        e2e["kernel_choices"].items())],
         ["Quality repeat_score", str(e2e["quality"]["repeat_score"])]]))
    L.append("")
    L.append("> Note: the pipeline's continuations are deterministic pseudo-text "
             "(swap in a real LLM call for production). These figures validate the "
             "cross-layer orchestration, not model quality.")
    L.append("")
    return "\n".join(L)


def main() -> int:
    with open(RESULT_JSON, encoding="utf-8") as f:
        report = json.load(f)
    md = render(report)
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    # newline="\n" keeps the working tree byte-identical to the repository
    # (.gitattributes mandates LF); Python's text mode would write CRLF on Windows.
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(f"rendered {os.path.relpath(OUT_MD, _ROOT)} ({len(md)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
