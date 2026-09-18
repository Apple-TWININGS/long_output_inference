"""
scripts/render_results_md.py — 把 docs/results/experiment_results.json 渲染成
                docs/results/summary.md（Markdown 表格，宽度已对齐）。

这样"文档里的数字"永远来自真实跑出来的结果，不会再出现手抄错、
或者文档写着旧数字而代码已经改过的情况。

用法：
    python scripts/run_all_experiments.py     # 先跑实验，产出 JSON
    python scripts/render_results_md.py       # 再把 JSON 渲染成 Markdown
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
    raise KeyError(f"结果里找不到实验 {name}")


def render(report: dict) -> str:
    L = []
    L.append("# 实验结果汇总（自动生成，请勿手工编辑）")
    L.append("")
    # 这里刻意不写"生成时间 / 运行环境"——它们每次运行都不同，
    # 会让 CI 的"结果未漂移"校验永远失败。时间与环境见 JSON 的元数据字段。
    L.append(f"- 模拟时钟：1 decode step = {report['step_ms']:.0f} ms（虚拟时间，"
             f"结果确定可复现，与运行平台无关）")
    L.append(f"- 原始数据：`docs/results/experiment_results.json`"
             f"（含生成时间与运行环境）")
    L.append("")
    L.append("重新生成：`python scripts/run_all_experiments.py && "
             "python scripts/render_results_md.py`")
    L.append("")

    # ---------- 01 调度 ----------
    sched = _exp(report, "benchmark_tail_latency")
    burst, sustained = sched["scenarios"][0], sched["scenarios"][1]
    L.append("## 01 调度：长尾阻塞场景（burst）")
    L.append("")
    L.append(f"负载：{burst['params']['n_long']} 个 8192-out 长请求 + "
             f"{burst['params']['n_short']} 个短请求同时到达，"
             f"batch={burst['params']['batch_size']}，"
             f"KV={burst['params']['kv_blocks']} blocks。单位 ms。")
    L.append("")
    L.append(md_table(
        ["调度策略", "短P50", "短P99", "长P50", "长P99", "完成", "makespan(s)", "KV峰值"],
        [[r["name"], f"{r['short_P50_ms']:.0f}", f"{r['short_P99_ms']:.0f}",
          f"{r['long_P50_ms']:.0f}", f"{r['long_P99_ms']:.0f}",
          f"{r['completed']}/{r['submitted']}", f"{r['makespan_s']:.0f}",
          str(r["kv_peak_blocks"])] for r in burst["results"]]))
    L.append("")
    base = burst["results"][0]
    L.append("相对 v1(FCFS) 的变化：")
    L.append("")
    L.append(md_table(
        ["调度策略", "短P99 变化", "长P99 变化"],
        [[r["name"],
          f"{(r['short_P99_ms'] / base['short_P99_ms'] - 1) * 100:+.1f}%",
          f"{(r['long_P99_ms'] / base['long_P99_ms'] - 1) * 100:+.1f}%"]
         for r in burst["results"][1:]]))
    L.append("")

    L.append("## 01 调度：持续短请求压力（防饿死）")
    L.append("")
    L.append(f"负载：{sustained['params']['n_long']} 个长请求 + "
             f"{sustained['params']['n_short']} 个短请求（开头占满 batch，"
             f"之后每 {sustained['params']['arrival_gap_steps']} 步来一个），"
             f"上限 {sustained['params']['max_steps']} 步。")
    L.append("")
    L.append(md_table(
        ["调度策略", "完成/总数", "长请求完成", "长请求P99(ms)", "抢占"],
        [[r["name"], f"{r['completed']}/{r['submitted']}",
          f"{r['long_n']}/{sustained['params']['n_long']}",
          f"{r['long_P99_ms']:.0f}" if r["long_n"] == sustained["params"]["n_long"]
          else "**未完成（饿死）**",
          str(r["preemptions"])] for r in sustained["results"]]))
    L.append("")

    # ---------- 02 ----------
    chunk = _exp(report, "tune_chunk_size")
    L.append("## 02 chunked prefill：chunk size 调优")
    L.append("")
    L.append(f"模型 `decode_step_ms(chunk) = {chunk['params']['base_decode_ms']} + "
             f"{chunk['params']['k']} * chunk`，目标 ≤ "
             f"{chunk['params']['target_decode_ms']} ms。")
    L.append("")
    L.append(md_table(
        ["chunk", "decode_step_ms", "prefill 开销倍数", "prefill 总耗时(ms)", "满足目标"],
        [[str(r["chunk"]), f"{r['decode_step_ms']:.2f}",
          f"{r['prefill_overhead']:.3f}", f"{r['prefill_total_ms']:.1f}",
          "是" if r["meets_target"] else "否"] for r in chunk["scan"]]))
    L.append("")
    L.append(f"最优：`chunk_size={chunk['best']['chunk_size']}`，"
             f"预期 decode 单步 {chunk['best']['expected_decode_step_ms']} ms，"
             f"prefill 开销 ×{chunk['best']['prefill_overhead_ratio']}。")
    L.append("")

    pd = _exp(report, "compare_disaggregated")
    L.append("## 02 prefill/decode：分离部署 vs 交织")
    L.append("")
    L.append(f"负载 {pd['params']['input_len']} in / {pd['params']['output_len']} out，"
             f"decode 单步预算 {pd['params']['decode_budget_ms']} ms。"
             f"单步延迟分布为模型假设，可替换为真实 profile。")
    L.append("")
    L.append(md_table(
        ["部署方式", "decode P50", "decode P95", "decode P99", "标准差",
         "decode 总耗时(s)", "端到端(s)", "超预算步占比"],
        [[r["mode"], f"{r['decode_p50_ms']:.1f}", f"{r['decode_p95_ms']:.1f}",
          f"{r['decode_p99_ms']:.1f}", f"{r['decode_sd_ms']:.1f}",
          f"{r['decode_total_s']:.1f}", f"{r['e2e_s']:.1f}",
          f"{r['steps_over_budget_ratio']:.1%}"] for r in pd["results"]]))
    L.append("")
    v = pd["verdict"]
    L.append(f"- decode 总耗时下降 **{v['decode_total_reduction_pct']}%**")
    L.append(f"- decode P99 下降 **{v['decode_p99_reduction_pct']}%**")
    L.append(f"- 超出单步预算的比例：{v['over_budget_ratio_before']:.1%} → "
             f"{v['over_budget_ratio_after']:.1%}")
    L.append("")

    # ---------- 03 ----------
    kern = _exp(report, "kernel_degradation_scan")
    L.append("## 03 kernel 选择与退化检测")
    L.append("")
    L.append(f"varlen 阈值：`seq_len > {kern['params']['varlen_threshold']}`"
             f"（inspector 与 selector 共用同一常量）。")
    L.append("")
    L.append(md_table(
        ["seq_len", "推荐 kernel", "支持 varlen"],
        [[str(r["seq_len"]), r["recommended"], "是" if r["supports_varlen"] else "否"]
         for r in kern["kernel_choices"]]))
    L.append("")
    L.append(f"退化检测灵敏度（基线 {kern['params']['baseline_ms_at_4k']} ms@4K，"
             f"报警倍率 ×{kern['params']['alert_ratio']:.0f}）：")
    L.append("")
    L.append(md_table(
        ["seq_len", "基线(ms)", "报警阈值(ms)", "退化×1.5", "退化×2.0", "退化×4.0"],
        [[str(r["seq_len"]), f"{r['baseline_ms']:.1f}",
          f"{r['alert_threshold_ms']:.1f}",
          "检出" if r["detected"]["×1.5"] else "漏报",
          "检出" if r["detected"]["×2.0"] else "漏报",
          "检出" if r["detected"]["×4.0"] else "漏报"]
         for r in kern["fallback_detection"]]))
    L.append("")

    # ---------- 05 ----------
    kv = _exp(report, "kv_capacity_scan")
    L.append("## 05 KV 容量与三级缓存")
    L.append("")
    L.append(f"序列长度 {kv['params']['seq_len']} tokens，单卡 {kv['params']['gpu_gb']:.0f}GB，"
             f"利用率 90%。")
    L.append("")
    L.append(md_table(
        ["模型", "KV/token (KiB)", "8K 总占用 (GiB)", "每 1K-token block (MiB)", "并发上限"],
        [[r["model"], f"{r['kv_per_token_kib']}", f"{r['kv_gb_at_8k']}",
          f"{r['block_mib']}", str(r["max_concurrency_80g"])]
         for r in kv["model_table"]]))
    L.append("")
    cs = kv["cache_simulation"]
    L.append(f"三级缓存模拟：{kv['params']['n_requests']} 个 "
             f"{kv['params']['seq_len']} 长请求 = {cs['total_blocks']} 个 block × "
             f"{cs['block_mib']:.0f} MiB = **{cs['total_kv_gib']} GiB** KV。")
    L.append("")
    L.append(md_table(
        ["层级", "容量(MiB)", "占用(MiB)", "块数", "命中次数", "命中占比"],
        [["GPU", str(kv["params"]["gpu_mb"]), f"{cs['gpu_used_mb']:.0f}",
          str(cs["gpu_blocks"]), str(cs["hits"]["gpu"]),
          f"{cs['hits']['gpu'] / cs['accesses']:.1%}"],
         ["CPU", str(kv["params"]["cpu_mb"]), f"{cs['cpu_used_mb']:.0f}",
          str(cs["cpu_blocks"]), str(cs["hits"]["cpu"]),
          f"{cs['hits']['cpu'] / cs['accesses']:.1%}"],
         ["磁盘", str(kv["params"]["disk_mb"]), f"{cs['disk_used_mb']:.0f}",
          str(cs["disk_blocks"]), str(cs["hits"]["disk"]),
          f"{cs['hits']['disk'] / cs['accesses']:.1%}"]]))
    L.append("")
    L.append(f"- 总访问 {cs['accesses']} 次，命中率 {cs['hit_rate']:.1%}，miss {cs['misses']}")
    L.append(f"- 离开 GPU 的 block：{cs['migrated_blocks']} 个")
    L.append(f"- 断点续写回取最早 block：成功 {cs['revived_blocks']} 个")
    L.append("")

    # ---------- 06 ----------
    e2e = _exp(report, "end_to_end_novel_generation")["result"]
    L.append("## 06 端到端小说生成 pipeline")
    L.append("")
    L.append(md_table(
        ["指标", "数值"],
        [["生成 tokens", str(e2e["tokens"])],
         ["完成进度", f"{e2e['progress']:.0%}"],
         ["checkpoint 数", str(e2e["checkpoints"])],
         ["checkpoint 位置", ", ".join(str(s) for s in e2e["checkpoint_steps"])],
         ["KV 每 block", f"{e2e['kv_axis']['kv_mib_per_block']} MiB"],
         ["8192 tokens KV 总量", f"{e2e['kv_axis']['kv_gb_at_max_tokens']} GiB"],
         ["GPU 占用", f"{e2e['cache_stats']['gpu_used_mb']:.0f} MiB"],
         ["CPU 占用", f"{e2e['cache_stats']['cpu_used_mb']:.0f} MiB"],
         ["离开 GPU 的 block", str(e2e["migrated_blocks"])],
         ["断点续写回取", str(e2e["revived_blocks"])],
         ["KV 预算动作", ", ".join(f"{k}×{v}" for k, v in
                                   e2e["kv_budget_actions"].items() if v)],
         ["kernel 选择", ", ".join(f"{k}×{v}" for k, v in
                                   e2e["kernel_choices"].items())],
         ["质量 repeat_score", str(e2e["quality"]["repeat_score"])]]))
    L.append("")
    L.append("> 注：pipeline 里的「续写」是确定性伪文本（真实部署替换为 LLM 调用即可），"
             "这里的数字用于验证各层协同逻辑，不代表模型质量。")
    L.append("")
    return "\n".join(L)


def main() -> int:
    with open(RESULT_JSON, encoding="utf-8") as f:
        report = json.load(f)
    md = render(report)
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    # newline="\n"：保持与仓库内（.gitattributes 规定 LF）一致，
    # 避免 Windows 上写出 CRLF 造成工作区与远程字节不同。
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print(f"已渲染 {os.path.relpath(OUT_MD, _ROOT)}（{len(md)} 字符）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
