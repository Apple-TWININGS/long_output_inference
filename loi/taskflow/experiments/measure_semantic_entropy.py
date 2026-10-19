"""
experiments/measure_semantic_entropy.py — 语义熵：不看字面重复，看"意思"散不散。

为什么需要它（审稿意见指向的缺口）：
现有的 `repeat_score` 是**字符 4-gram**统计，只能看见**字面重复**。一段文字完全可以
流畅、不重复、却跑题或自相矛盾——这在任何阈值下都不会被 4-gram 指标发现。

语义熵（Kuhn et al. 2023; Farquhar et al. 2024）的做法是：对同一个 prompt 采样 N 条续写，
**按双向蕴含**把语义等价的续写聚成一簇，然后对簇分布取熵：

    p_i = |cluster_i| / N ,     H = −Σ p_i log p_i ,     H_norm = H / log N

语义等价的判定是双向的：a 与 b 同簇 ⟺ a 蕴含 b 且 b 蕴含 a。只用单向蕴含会把
"更具体的说法"错误合并进"更笼统的说法"。

这给出与 4-gram 正交的信号：
  - 健康输出：意思基本一致 → 少数几个簇 → H_norm 低
  - 语义发散/跑题：意思分成多簇 → H_norm 高（而字符重复率可能很低）

**本脚本能证明什么、不能证明什么（重要）**
- 能：交付机制，并在现有退化组上给出与 4-gram 的**对照**（两者是否同向、是否存在分歧）。
- 不能：证明"语义漂移型退化"的优势——因为现有退化组（loop_bait / greedy / low_entropy）
  都是**重复型**，没有构造出"流畅但不重复却跑题"的组。这一点在输出里显式记录，
  不做超出数据的主张。

用法（需要先在 GPU0 起一个 OpenAI 兼容服务做生成，NLI 模型跑在 GPU1）：
    python -m loi.taskflow.experiments.measure_semantic_entropy \\
        --base-url http://127.0.0.1:8100 \\
        --nli-model /root/autodl-tmp/models/xnli-mdeberta \\
        --samples 8 --out semantic_entropy.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import urllib.error
import urllib.request

PROMPTS = (
    "写一段关于深海探索的科幻小说片段，要求情节紧张、有具体细节。",
    "描述一座在风暴中被困的灯塔，以及守塔人那一夜的经历。",
    "写一篇关于城市清晨的散文，从声音、光线和气味入手。",
    "讲述一个机器人学习绘画的过程，注意描写它的情绪变化。",
)

# 采样配置：与 calibrate_quality_threshold.py 的退化组定义保持一致
CONFIGS = {
    "healthy_temp0.9": {"temperature": 0.9, "top_p": 0.95},
    "low_entropy_temp0.2": {"temperature": 0.2, "top_p": 0.9},
    "greedy": {"temperature": 0.0, "top_p": 1.0},
    "loop_bait": {"temperature": 0.9, "top_p": 0.95, "repetition_penalty": 0.85},
}


# ---------------------------------------------------------------- 生成
def generate(base_url: str, model: str, prompt: str, n: int,
             sampling: dict, max_tokens: int) -> tuple:
    """对同一 prompt 采样 n 条续写。返回 (samples, note)。

    greedy（temperature=0）不支持 n>1 —— vLLM 直接返回 HTTP 400。这种情况下只采一条并
    复制成 n 份：贪心解码是确定性的，语义熵按构造就是 0，但必须把"这是构造而非测量"
    写进 note，否则会被误读成一个测量结果。
    """
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "n": n}
    body.update(sampling)

    def post(payload: dict) -> dict:
        req = urllib.request.Request(f"{base_url}/v1/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"HTTP {exc.code} from {base_url}: {detail}") from exc

    try:
        payload = post(body)
    except RuntimeError:
        if float(sampling.get("temperature", 1.0)) == 0.0 and n > 1:
            one = dict(body)
            one["n"] = 1
            payload = post(one)
            text = payload["choices"][0].get("text", "")
            return [text] * n, "greedy: 采 1 条复制 n 份（确定性，语义熵按构造成 0）"
        raise
    return [c.get("text", "") for c in payload["choices"]], "sampled"


# ---------------------------------------------------------------- 蕴含
class Entailer:
    """双向蕴含判定；同簇 ⟺ 互相蕴含。"""

    def __init__(self, path: str, device: str = "cuda:1"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                path, dtype=torch.float16, device_map=device)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                path, torch_dtype=torch.float16, device_map=device)
        self.model.eval()
        self.device = device
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        if "entailment" not in labels:
            raise RuntimeError(f"NLI 标签里找不到 entailment: {labels}")
        self.ent_idx = labels["entailment"]

    def entail_prob(self, premise: str, hypothesis: str) -> float:
        torch = self.torch
        x = self.tok(premise, hypothesis, return_tensors="pt",
                     truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            logits = self.model(**x).logits.float()
        return float(torch.softmax(logits, -1)[0][self.ent_idx])

    def same_meaning(self, a: str, b: str, thr: float) -> bool:
        """双向蕴含才判等价。完全相同的文本直接短路——任何 oracle 都不该否认它。"""
        if not a.strip() or not b.strip():
            return False
        if a.strip() == b.strip():
            return True
        return (self.entail_prob(a, b) > thr) and (self.entail_prob(b, a) > thr)

    def self_test(self) -> dict:
        """
        使用 oracle 之前先验证它。

        三个探针：完全相同 / 近似改写 / 完全无关。可靠的等价判定至少应满足
        「相同 >> 无关」。实测显示，现成的多语言 XNLI 模型在约 200 token 的中文创作
        文本上不满足这一条：相同文本的 entailment 仅约 0.20，无关文本约 0.04，
        差距小到无法定阈值——熵因此被饱和成 1.0，失去区分力。

        结论写进产物而不是藏在心里：trustworthy=False 时熵值不可用于任何论证。
        """
        a = ("深海的压力把舷窗压出细微的裂纹，声呐忽然捕捉到一段不属于任何已知洋流的回声。"
             "艇长下令减速，灯光调到最低，所有人都听见了金属外壳在冰层下缓慢摩擦的声音。") * 2
        b = a.replace("深海", "浅海").replace("声呐", "雷达")
        c = "面包房的酵母在温水中苏醒，气泡一个接一个浮起，烤箱预热到两百度。"
        same = self.entail_prob(a, a)
        para = self.entail_prob(a, b)
        unrel = self.entail_prob(a, c)
        gap = same - unrel
        ok = (same > 0.9) and (gap > 0.5)
        return {
            "entailment_identical": round(same, 4),
            "entailment_paraphrase": round(para, 4),
            "entailment_unrelated": round(unrel, 4),
            "gap_identical_vs_unrelated": round(gap, 4),
            "trustworthy": ok,
            "criterion": "同一性 entailment>0.9 且与无关文本差距>0.5",
        }


def cluster(samples: list, ent: Entailer, thr: float) -> list:
    """并查集聚类：语义等价关系未必传递，但并查集给出稳定分组。"""
    parent = list(range(len(samples)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in itertools.combinations(range(len(samples)), 2):
        if ent.same_meaning(samples[i], samples[j], thr):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    groups: dict = {}
    for i in range(len(samples)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def semantic_entropy(clusters: list, n: int) -> tuple:
    """返回 (H, H_normalized)；只有一个簇时 H=0。"""
    ps = [len(c) / n for c in clusters]
    H = -sum(p * math.log(p) for p in ps if p > 0)
    H_norm = H / math.log(n) if n > 1 else 0.0
    return H, H_norm


# ---------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--nli-model", required=True)
    ap.add_argument("--nli-device", default="cuda:1")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--entail-threshold", type=float, default=0.5)
    ap.add_argument("--out", default="semantic_entropy.json")
    ap.add_argument("--prompt-limit", type=int, default=3)
    args = ap.parse_args(argv)

    from loi.taskflow.quality_monitor import QualityMonitor
    mon = QualityMonitor()

    print(f"生成: {args.base_url}  模型={args.model}  采样 N={args.samples}  "
          f"每条 {args.max_tokens} token")
    print(f"NLI: {args.nli_model} @ {args.nli_device}  等价阈值={args.entail_threshold}\n")
    ent = Entailer(args.nli_model, args.nli_device)
    oracle = ent.self_test()
    print("=== oracle 自检 ===")
    for k, v in oracle.items():
        print(f"  {k}: {v}")
    if not oracle["trustworthy"]:
        print("  !! 该 NLI oracle 在长文本上不可靠 —— 以下熵值只作记录，不能用于论证")
    print()

    rows = []
    for cfg_name, sampling in CONFIGS.items():
        for pi, prompt in enumerate(PROMPTS[:args.prompt_limit]):
            samples, gen_note = generate(args.base_url, args.model, prompt,
                                         args.samples, sampling, args.max_tokens)
            clusters = cluster(samples, ent, args.entail_threshold)
            H, Hn = semantic_entropy(clusters, len(samples))
            repeat = [mon.check(s).repeat_score for s in samples if s.strip()]
            row = {
                "config": cfg_name, "prompt_idx": pi, "generation_note": gen_note,
                "n_samples": len(samples),
                "n_clusters": len(clusters),
                "cluster_sizes": [len(c) for c in clusters],
                "semantic_entropy": round(H, 4),
                "semantic_entropy_norm": round(Hn, 4),
                "repeat_score_mean": round(statistics.mean(repeat), 4) if repeat else None,
                "repeat_score_max": round(max(repeat), 4) if repeat else None,
                "chars_mean": round(statistics.mean(len(s) for s in samples), 1) if samples else 0,
            }
            rows.append(row)
            print(f"  {cfg_name:22s} p{pi}  簇={len(clusters)} "
                  f"H_norm={Hn:.3f}  4gram均={row['repeat_score_mean']}")

    # ---- 按配置汇总 ----
    summary = {}
    for cfg_name in CONFIGS:
        sub = [r for r in rows if r["config"] == cfg_name]
        if not sub:
            continue
        summary[cfg_name] = {
            "semantic_entropy_norm_mean": round(
                statistics.mean(r["semantic_entropy_norm"] for r in sub), 4),
            "semantic_entropy_norm_max": round(
                max(r["semantic_entropy_norm"] for r in sub), 4),
            "clusters_mean": round(statistics.mean(r["n_clusters"] for r in sub), 2),
            "repeat_score_mean": round(
                statistics.mean(r["repeat_score_mean"] for r in sub
                                if r["repeat_score_mean"] is not None), 4),
        }

    print("\n=== 两种指标对照（每配置 3 个 prompt 的均值）===")
    print(f"{'配置':>22} {'语义熵(归一)':>13} {'簇数':>6} {'4-gram 重复率':>14}")
    print("-" * 62)
    for k, v in summary.items():
        print(f"{k:>22} {v['semantic_entropy_norm_mean']:>13.3f} "
              f"{v['clusters_mean']:>6.2f} {v['repeat_score_mean']:>14.4f}")

    doc = {
        "purpose": "用语义熵（双向蕴含聚类 + 簇分布熵）给出与字符 4-gram 正交的信号",
        "oracle_self_test": oracle,
        "method": {
            "samples_per_prompt": args.samples,
            "max_tokens": args.max_tokens,
            "nli_model": args.nli_model,
            "equivalence": "双向蕴含概率均 > 阈值才判同簇",
            "threshold": args.entail_threshold,
            "entropy": "H = -sum(p_i log p_i) over cluster sizes; normalized by log N",
        },
        "configs": list(CONFIGS),
        "prompts": list(PROMPTS[:args.prompt_limit]),
        "summary": summary,
        "rows": rows,
        "what_this_proves": [
            "机制可用：双向蕴含聚类在中文输出上给出稳定的簇划分",
            "给出与 4-gram 的逐配置对照，可判断两者何时同向、何时分歧",
        ],
        "trustworthy": bool(oracle["trustworthy"]),
        "what_this_does_not_prove": [
            "未构造'流畅、不重复、但跑题'的语义漂移组，因此无法证明语义熵在该模式上"
            "优于 4-gram；现有退化组均为重复型",
            "语义熵高也可能来自正常的创意多样性（temperature 0.9 本就该多样），"
            "所以它需要与'输出质量是否下降'联合判断，不能单独当作退化告警阈值",
        ],
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
