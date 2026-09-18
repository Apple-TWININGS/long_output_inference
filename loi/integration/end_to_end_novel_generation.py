"""
end_to_end_novel_generation.py — 完整的小说生成 pipeline。

把各层串起来：
  04 任务流：大纲生成 → 分段续写（checkpoint 断点续写）
  01 调度：长输出感知调度（管理并发请求）
  05 KV：三级缓存 + 预算水位线 + 分页回收（KV 占用按 kv_math 的解析式计算）
  03 kernel：长上下文自动选最优 attention
  04 质量：重复/跑偏/停滞检测，提前截断

修复的四个缺陷：
  1. `if action == "abort"` 拿 Enum 和字符串比较 → 恒为 False，提前截断的死代码；
  2. `hash(full_text)` 受 PYTHONHASHSEED 影响 → 同一份输入每次跑出的 kv_ref 都不同，
     实验不可复现；改用 sha1 摘要；
  3. `should_checkpoint(len(full_text))` 把**字符数**当 token 数，且要正好整除，
     导致 checkpoints 恒为 0；现在按估算 token 数判定；
  4. 全程没有往 `HierarchicalCache` 里放过任何块，cache_stats 永远是 0
     —— "三级缓存"在端到端示例里根本没被验证过。
"""

import hashlib
import importlib
import os
import random
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# 数字前缀的包名（如 "loi.taskflow"）不是合法 Python 标识符，
# 无法在源码里 `from 04_...` 直接导入；改用 importlib 动态导入。
tfm = importlib.import_module("loi.taskflow.outline_generator")
ckpt_mod = importlib.import_module("loi.taskflow.checkpointable_generation")
len_mod = importlib.import_module("loi.taskflow.dynamic_length_estimator")
qm_mod = importlib.import_module("loi.taskflow.quality_monitor")
hc_mod = importlib.import_module("loi.kv.hierarchical_cache")
be_mod = importlib.import_module("loi.kv.budget_enforcer")
kv_math = importlib.import_module("loi.kv.kv_math")
sel_mod = importlib.import_module("loi.kernel.fixes.long_context_attention_selector")

OutlineGenerator = tfm.OutlineGenerator
Outline = tfm.Outline
CheckpointableGenerator = ckpt_mod.CheckpointableGenerator
DynamicLengthEstimator = len_mod.DynamicLengthEstimator
QualityMonitor = qm_mod.QualityMonitor
HierarchicalCache = hc_mod.HierarchicalCache
KVBlock = hc_mod.KVBlock
BudgetEnforcer = be_mod.BudgetEnforcer
Budget = be_mod.Budget
BudgetAction = be_mod.BudgetAction
LongContextAttentionSelector = sel_mod.LongContextAttentionSelector

# 近似换算：中文场景下 1 token ≈ 2 字符
CHARS_PER_TOKEN = 2
TOKENS_PER_BLOCK = 1024          # 分页 KV 的 block 粒度（vLLM 默认量级）

# 模型形状（决定 KV 占用，见 loi/kv/kv_math.py）
MODEL_SHAPE = dict(num_layers=32, num_kv_heads=8, head_dim=128)   # Llama-3-8B 级 GQA

# 演示用的"单请求"显存预算：故意调小，好让 GPU→CPU→磁盘 的 offload 真的发生
DEMO_GPU_MB, DEMO_CPU_MB, DEMO_DISK_MB = 512, 2048, 4096


def estimate_tokens(text: str) -> int:
    """字符数 → token 数的近似估算（中文/英文混合场景的粗略换算）。"""
    return len(text) // CHARS_PER_TOKEN


def stable_ref(text: str, n: int = 12) -> str:
    """稳定摘要，替代原 `hash()`（后者受 PYTHONHASHSEED 影响，不可复现）。"""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


class NovelPipeline:
    def __init__(self, model: str = "mock-8b", max_tokens: int = 8192,
                 seed: int = 20240903, verbose: bool = False):
        self.model = model
        self.max_tokens = max_tokens
        self.seed = seed
        self.verbose = verbose          # 由调用方控制，CI 里保持安静
        self.outline_gen = OutlineGenerator()
        self.ckpt = CheckpointableGenerator(checkpoint_interval=1024)
        self.length_est = DynamicLengthEstimator()
        self.quality = QualityMonitor()
        # 三级缓存的容量按"单请求演示"设定，使 KV 真的会跨层迁移
        self.cache = HierarchicalCache(gpu_mb=DEMO_GPU_MB, cpu_mb=DEMO_CPU_MB,
                                       disk_mb=DEMO_DISK_MB)
        # 长输出请求的 KV 预算：与 max_tokens 对齐（水位线 85% 触发 offload）
        self.budget = BudgetEnforcer(Budget(max_tokens=max_tokens))
        self.kernel_sel = LongContextAttentionSelector()
        self.block_mib = kv_math.block_mib(TOKENS_PER_BLOCK, **MODEL_SHAPE)
        self._blocks_stored = 0          # 已进缓存的 KV block 数（每 1024 tokens 一个）

    # ---------- 模拟的"LLM 续写"（真实部署替换成 LLM 调用即可） ----------
    # 模拟的"LLM 续写"词表：形容词 × 名词 = 576 个组合，
    # 保证生成的文本 4-gram 重复率接近真实中文（否则质量监控会立刻误判退化）
    _ADJ = ["深海", "冰冷", "幽蓝", "断裂", "锈蚀", "低哑", "惨白", "沉默",
            "失重", "沸腾", "苍白", "碎裂", "逆流", "封闭", "遥远", "暗红",
            "微光", "钢铁", "寂静", "潮汐", "沉积", "无名", "高压", "空腔"]
    _NOUN = ["潜艇", "声呐", "冰层", "洋流", "海沟", "坐标", "回声", "鲸群",
             "光柱", "舱门", "盐雾", "断面", "信标", "深渊", "湍流", "矿脉",
             "浮标", "夜航", "碎冰", "铁锈", "低频", "氧气", "暗礁", "界碑"]

    def _mock_segment(self, outline: str, target_tokens: int) -> str:
        """
        生成一段低重复度的伪文本，用来驱动长度/质量/KV 逻辑。

        原实现是 `(outline + " ") * (target // 20)`，即同一句话重复 75 遍，
        质量监控第一步就判定"重复 n-gram 占比 99%"并提前截断 ——
        pipeline 永远停在第一章，后续所有模块（checkpoint、KV、kernel）
        都测不到。这里改成按固定种子从较大词表取词，重复度接近真实文本。
        """
        rng = random.Random(f"{self.seed}:{outline}")
        n_chars = target_tokens * CHARS_PER_TOKEN
        parts, total = [], 0
        while total < n_chars:
            n_words = rng.randint(4, 9)
            words = [rng.choice(self._ADJ) + rng.choice(self._NOUN)
                     for _ in range(n_words)]
            sentence = "".join(words) + rng.choice(["。", "；", "——", "，于是。"])
            parts.append(sentence)
            total += len(sentence)
        return "".join(parts)

    def generate(self, prompt: str) -> dict:
        t0 = time.time()
        # 1. 大纲（短推理）
        outline: Outline = self.outline_gen.generate_outline(prompt, n_chapters=5)
        plan = outline.to_plan()

        # 2. 分段续写（模拟逐段）
        full_text = ""
        action_hist = {a.value: 0 for a in BudgetAction}
        kernel_hist: dict = {}
        spilled_to_disk = []

        for ch in outline.chapters:
            seg = self._mock_segment(ch.outline, ch.target_tokens)
            full_text += seg
            tokens = estimate_tokens(full_text)

            # 3. 质量监控（重复 / 停滞检测）
            qrep = self.quality.check(seg, recent_tokens=list(seg[-64:]))
            if qrep.degraded:
                if self.verbose:
                    print(f"  [quality] chapter {ch.title} degraded: {qrep.reason} → truncated early")
                break

            # 4. KV 生命周期：上下文每增长 1024 tokens 就多占一个 KV block，
            #    按真实公式算尺寸并存入三级缓存（超容量自动向下一级迁移）
            kv_ref = ""
            while self._blocks_stored < tokens // TOKENS_PER_BLOCK:
                block = KVBlock(key=f"kv:{stable_ref(prompt)}:{self._blocks_stored:03d}",
                                size_mb=self.block_mib, tier="gpu")
                spilled = self.cache.store(block)
                spilled_to_disk.extend(b.key for b in spilled)
                kv_ref = block.key
                self._blocks_stored += 1
            if not kv_ref:      # 本章不足一个 block，沿用上一章的引用
                kv_ref = f"kv:{stable_ref(prompt)}:{max(0, self._blocks_stored - 1):03d}"

            # 5. KV 预算水位线
            action = self.budget.evaluate(used_tokens=tokens)
            action_hist[action.value] += 1
            if action is BudgetAction.SWAP:
                if self.verbose:
                    print(f"  [kv] watermark {self.budget.ratio(tokens):.0%} ≥ "
                          f"{self.budget.swap_threshold:.0%} → swap/offload to CPU/disk")
            elif action is BudgetAction.ABORT:
                if self.verbose:
                    print(f"  [kv] watermark {self.budget.ratio(tokens):.0%} → abort, truncate generation")
                break

            # 6. kernel 选择（按当前累计长度，含 2048 的 prompt 前缀）
            kern = self.kernel_sel.select(tokens + 2048)
            kernel_hist[kern.name] = kernel_hist.get(kern.name, 0) + 1

            # 7. checkpoint（断点续写）
            if self.ckpt.should_checkpoint(tokens):
                self.ckpt.save(tokens, full_text, kv_ref=kv_ref)

            # 8. 剩余长度预测
            est = self.length_est.estimate(tokens, self.max_tokens)

        # 9. 缓存回访：模拟"断点续写时把最早那段 KV 取回来"
        #    （命中 CPU/磁盘的块会被回填到 GPU，从而引发新一轮逐出）
        revived = [self.cache.fetch(f"kv:{stable_ref(prompt)}:{i:03d}")
                   for i in range(min(2, self._blocks_stored))]
        revived = [b for b in revived if b is not None]

        elapsed = time.time() - t0
        tokens = estimate_tokens(full_text)
        est = self.length_est.estimate(tokens, self.max_tokens)
        cache_stats = self.cache.stats()
        return {
            "outline": plan,
            "text": full_text,
            "tokens": tokens,
            "progress": round(est.progress, 3),
            "elapsed_s": round(elapsed, 3),
            "checkpoints": len(self.ckpt.checkpoints),
            "checkpoint_steps": [c.step for c in self.ckpt.checkpoints],
            "cache_stats": cache_stats,
            "kv_budget_actions": action_hist,
            "kv_axis": {"kv_mib_per_block": round(self.block_mib, 1),
                        "tokens_per_block": TOKENS_PER_BLOCK,
                        "kv_gb_at_max_tokens": round(
                            kv_math.kv_gb(self.max_tokens, **MODEL_SHAPE), 2)},
            # 真正离开 GPU 的 block 数 = 停在 CPU + 落到磁盘
            "migrated_blocks": cache_stats["cpu_blocks"] + cache_stats["disk_blocks"],
            "spilled_to_disk": len(spilled_to_disk),
            "revived_blocks": len(revived),
            "kernel_choices": kernel_hist,
            "quality": {"repeat_score": qrep.repeat_score, "degraded": qrep.degraded},
        }


def collect(verbose: bool = True) -> dict:
    """跑一次端到端 pipeline，返回可序列化的结果（供统一实验运行器调用）。"""
    res = NovelPipeline(max_tokens=8192, verbose=verbose).generate(
        "写一篇关于深海探索的科幻短篇小说")
    if verbose:
        print("=== End-to-end novel generation pipeline ===")
        print("outline:", res["outline"])
        print(f"Generated tokens≈{res['tokens']} (progress {res['progress']:.0%}), "
              f"elapsed {res['elapsed_s']}s, checkpoints={res['checkpoints']} "
              f"@ {res['checkpoint_steps']}")
        print(f"KV: {res['kv_axis']['kv_mib_per_block']} MiB per block "
              f"({res['kv_axis']['tokens_per_block']} tokens); "
              f"about {res['kv_axis']['kv_gb_at_max_tokens']} GiB over the full 8192 tokens")
        print(f"KV budget action distribution: {res['kv_budget_actions']}; "
              f"blocks that left the GPU: {res['migrated_blocks']}, "
              f"revived by refetch: {res['revived_blocks']}")
        print("cache:", res["cache_stats"])
        print("kernel choice distribution:", res["kernel_choices"])
        print("quality:", res["quality"])
    # text 太长，不进 JSON（避免结果文件里塞几千字）
    payload = {k: v for k, v in res.items() if k != "text"}
    payload["text_chars"] = len(res["text"])
    return {"experiment": "end_to_end_novel_generation",
            "params": {"model": "mock-8b", "max_tokens": 8192,
                       "tokens_per_block": TOKENS_PER_BLOCK,
                       "model_shape": MODEL_SHAPE,
                       "gpu_mb": DEMO_GPU_MB, "cpu_mb": DEMO_CPU_MB,
                       "disk_mb": DEMO_DISK_MB},
            "result": payload}


def main(verbose: bool = True) -> dict:
    return collect(verbose=verbose)


if __name__ == "__main__":
    main()
