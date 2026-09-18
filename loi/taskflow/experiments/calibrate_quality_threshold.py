"""
experiments/calibrate_quality_threshold.py — 用真实模型标定质量监控的 repeat_threshold。

问题：`QualityMonitor` 的默认阈值 `repeat_threshold=0.25` 从来没有被真实数据检验过。
仓库里唯一的参考点是伪文本上的 0.212 —— 那是我自己造的文本，不能作为标定依据。

本脚本用**真实模型生成的真实文本**给出两类分布：
  - 正常采样（temperature 0.9 / top_p 0.95）：应当**不**被判退化（假阳性要低）
  - 退化采样（贪婪解码 / 极低温度）：长生成容易进入重复循环，应当**被**判退化（假阴性要低）

然后看 0.25 这个阈值到底能不能把两类分开，并给出建议值。

用法（需要 GPU + transformers + 一个本地模型）：
    python calibrate_quality_threshold.py \
        --model /root/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/xxx \
        --out quality_threshold.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_qm = importlib.import_module("loi.taskflow.quality_monitor")
QualityMonitor = _qm.QualityMonitor

PROMPTS = [
    "写一段关于深海探索的科幻小说片段，要求情节连贯、细节丰富。",
    "描述一座在风暴中被困的灯塔，以及守塔人一夜之间的经历。",
    "写一篇关于城市清晨的散文，从声音、光线和气味三个角度展开。",
    "讲述一个机器人学习绘画的过程，注意情绪变化与细节刻画。",
]

# (名称, 采样参数) —— "退化"组用贪婪/极低温度，长生成下小模型很容易进入重复循环
SETTINGS = [
    ("healthy_temp0.9", dict(do_sample=True, temperature=0.9, top_p=0.95)),
    ("low_entropy_temp0.2", dict(do_sample=True, temperature=0.2, top_p=0.9)),
    ("greedy", dict(do_sample=False)),
]


def pct(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = math.ceil(q / 100.0 * len(s)) - 1
    return s[max(0, min(len(s) - 1, k))]


def load_model(path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    kwargs = {"device_map": "cuda"}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16,
                                                     **kwargs)
    except TypeError:                      # 旧版 transformers 用 torch_dtype
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16,
                                                     **kwargs)
    model.eval()
    return tok, model


def generate(tok, model, prompt: str, max_new_tokens: int, sampling: dict) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.eos_token_id, **sampling)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="quality_threshold.json")
    ap.add_argument("--tokens", type=int, default=1200)
    ap.add_argument("--limit-prompts", type=int, default=4)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("没有 GPU", file=sys.stderr)
        return 2

    tok, model = load_model(args.model)
    mon = QualityMonitor()                       # 默认 repeat_threshold=0.25
    print(f"模型: {args.model}")
    print(f"QualityMonitor 默认阈值: repeat={mon.repeat_thr}, stuck_run={mon.stuck_run}")
    print(f"每段生成 {args.tokens} tokens\n")

    results = {}
    for name, sampling in SETTINGS:
        scores, stuck_flags, samples = [], [], []
        for prompt in PROMPTS[:args.limit_prompts]:
            text = generate(tok, model, prompt, args.tokens, sampling)
            rep = mon.check(text)
            scores.append(rep.repeat_score)
            stuck_flags.append(rep.stuck)
            samples.append({"prompt": prompt[:20], "chars": len(text),
                            "repeat_score": rep.repeat_score,
                            "stuck": rep.stuck,
                            "degraded_at_0.25": rep.degraded})
        results[name] = {
            "repeat_scores": scores,
            "p50": round(pct(scores, 50), 4),
            "p95": round(pct(scores, 95), 4),
            "max": round(max(scores), 4),
            "stuck_rate": round(sum(stuck_flags) / len(stuck_flags), 3),
            "degraded_rate_at_0.25": round(
                sum(1 for s in samples if s["degraded_at_0.25"]) / len(samples), 3),
            "samples": samples,
        }
        r = results[name]
        print(f"{name:22s} repeat_score: P50={r['p50']:.3f} P95={r['p95']:.3f} "
              f"max={r['max']:.3f}  判退化比例={r['degraded_rate_at_0.25']:.0%} "
              f"(stuck={r['stuck_rate']:.0%})")

    # 阈值扫描：在"正常组假阳性率"与"退化组检出率"之间找平衡
    healthy = results["healthy_temp0.9"]["repeat_scores"]
    degen = []
    for k in ("low_entropy_temp0.2", "greedy"):
        degen += results[k]["repeat_scores"]

    print("\n=== 阈值扫描（假阳性=正常组被判退化；检出率=退化组被判退化）===")
    scan = []
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        fp = sum(1 for s in healthy if s >= thr) / max(1, len(healthy))
        tp = sum(1 for s in degen if s >= thr) / max(1, len(degen))
        scan.append({"threshold": thr, "false_positive_rate": round(fp, 3),
                     "detection_rate": round(tp, 3)})
        print(f"  thr={thr:.2f}  假阳性={fp:.0%}  检出率={tp:.0%}")

    out = {
        "env": {"model": os.path.basename(args.model.rstrip("/")),
                "gpu": torch.cuda.get_device_properties(0).name,
                "torch": torch.__version__},
        "tokens_per_segment": args.tokens,
        "groups": results,
        "threshold_scan": scan,
        "current_default_threshold": mon.repeat_thr,
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
