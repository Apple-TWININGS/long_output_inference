"""
chunked_prefill_tuner.py — 针对长 decode 场景自动调 chunked prefill 的 chunk size。

问题：chunked prefill 把大 prefill 拆成小块与 decode 交织，避免一次 prefill 卡住 decode。
但 chunk 太大 → decode 仍抖动；chunk 太小 → prefill 总耗时增加、吞吐下降。
本模块根据"目标 decode 单步延迟上限"自动搜索合适 chunk size。

公式（对应 README「公式」小节）：

    decode_step_ms(chunk)     = base_decode_ms + k * chunk
    prefill_overhead(chunk)   = 1 + overhead_coef * (ref_chunk / chunk)
    prefill_total_ms(chunk)   = prefill_base_ms * prefill_overhead(chunk)
    最优 chunk                = max{ chunk : decode_step_ms(chunk) <= target_decode_ms }

原实现的两个问题：
  1. docstring 里的 `prefill_overhead_ratio(chunk) = prefill_total / (1 - 0)`
     是一句没有意义的占位公式，和代码里的 `1 + 0.05 * (512 / chunk)` 也对不上；
  2. `tune()` 在"连最小 chunk 都超过目标"时会**静默返回 32**，调用方拿到一个
     根本达不到目标的配置却毫不知情。现在显式返回 `feasible` 标记。

**默认参数已被真实 GPU 测量证伪，用之前请先标定**（`docs/gpu_calibration.md`）：

    默认假设:  base_decode_ms=12.0, k=0.004   → 目标 25ms 时推荐 chunk=2048
    A800 实测: base_decode_ms=21.2, k=0.0997  → 目标 25ms 时推荐 chunk=32

实测的 k 比默认值大 **24.9 倍**：默认参数会让 chunk=2048 的单步被估成 20ms，
而真机上约是 225ms。也就是说，"chunk 大一点没关系"这个直觉是错的——
prefill 每多一个 token 都在往 decode 的步长上加约 0.1ms 的可见成本。
"""

from dataclasses import dataclass, field
import json
import os


@dataclass
class ChunkTuneResult:
    chunk_size: int
    expected_decode_step_ms: float
    prefill_overhead_ratio: float
    feasible: bool = True           # False = 连最小 chunk 都达不到目标延迟
    scanned: tuple = ()             # (chunk, decode_ms) 扫描明细，便于画图/写文档


class ChunkedPrefillTuner:
    """
    经验模型（可替换为真实 profile 数据）：
      decode_step_ms(chunk) = base_decode + k * chunk
      prefill_overhead(chunk) = 1 + overhead_coef * (ref_chunk / chunk)
    目标：在满足 decode_step_ms <= target_decode_ms 的前提下取**最大** chunk。
    """

    def __init__(self, base_decode_ms: float = 12.0, k: float = 0.004,
                 target_decode_ms: float = 25.0, ref_chunk: int = 512,
                 overhead_coef: float = 0.05, prefill_base_ms: float = 180.0):
        self.base_decode = base_decode_ms   # 无 prefill 时的纯 decode 单步延迟
        self.k = k                           # chunk 带来的边际延迟系数
        self.target = target_decode_ms       # decode 单步延迟上限
        self.ref_chunk = ref_chunk           # 开销公式的参考 chunk
        self.overhead_coef = overhead_coef   # 小 chunk 带来的 prefill 额外开销系数
        self.prefill_base_ms = prefill_base_ms

    def decode_step_ms(self, chunk_size: int) -> float:
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须为正数")
        return self.base_decode + self.k * chunk_size

    def prefill_overhead(self, chunk_size: int) -> float:
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须为正数")
        return 1.0 + self.overhead_coef * (self.ref_chunk / chunk_size)

    def prefill_total_ms(self, chunk_size: int) -> float:
        return self.prefill_base_ms * self.prefill_overhead(chunk_size)

    def scan(self, max_chunk: int = 2048, step: int = 32) -> list:
        return [(c, round(self.decode_step_ms(c), 2))
                for c in range(step, max_chunk + 1, step)]

    def tune(self, max_chunk: int = 2048, step: int = 32) -> ChunkTuneResult:
        best = None
        for c, d in self.scan(max_chunk, step):
            if d <= self.target:
                best = (c, d)             # 单调递增 → 保留满足条件的最大 chunk
            else:
                break
        if best is None:
            # 连最小 chunk 都超目标：如实报告不可行，而不是假装 32 是最优解
            smallest = step
            return ChunkTuneResult(
                chunk_size=smallest,
                expected_decode_step_ms=round(self.decode_step_ms(smallest), 2),
                prefill_overhead_ratio=round(self.prefill_overhead(smallest), 3),
                feasible=False,
                scanned=tuple(self.scan(max_chunk, step)),
            )
        c, d = best
        return ChunkTuneResult(
            chunk_size=c,
            expected_decode_step_ms=d,
            prefill_overhead_ratio=round(self.prefill_overhead(c), 3),
            feasible=True,
            scanned=tuple(self.scan(max_chunk, step)),
        )

    # ---------- 用真实 GPU 实测数据构造（推荐用于生产） ----------
    # 本文件位于 loi/prefill_decode/，上溯 3 层才是仓库根
    DEFAULT_PROFILE = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "docs", "results", "gpu_profile.json")

    # gpu_profile.json 里实测过的 batch 档位（键名 → 该档的 batch 数）
    MEASURED_BATCHES = {"batch1": 1, "batch8": 8, "batch32": 32}

    @classmethod
    def _base_for_batch(cls, decode_pure: dict, batch_size: int) -> tuple:
        """
        给出某个 batch 下的纯 decode 单步延迟，返回 (base_ms, source说明)。

        为什么必须按 batch 取：`base_decode_ms` 是 chunk 预算的**减数**，它随 batch 增长得
        很快（A800 实测 21.18 → 23.03 → 42.96 ms，batch 1/8/32）。用 batch-1 的最乐观值
        去算 chunk*，会系统性高估可用的 prefill 预算。

        精确命中实测档位就用实测值；否则在相邻两档之间**线性插值**并如实标注，不假装
        那个数是测出来的。
        """
        pairs = sorted((cls.MEASURED_BATCHES[k], k) for k in decode_pure
                       if k in cls.MEASURED_BATCHES)
        if not pairs:
            raise ValueError("profile 里没有可用的 decode_pure batch 档位")

        for b, key in pairs:                       # 精确命中
            if b == batch_size:
                return float(decode_pure[key]["p50_ms"]), f"measured:{key}"

        lo = max((p for p in pairs if p[0] < batch_size), default=None)
        hi = min((p for p in pairs if p[0] > batch_size), default=None)
        if lo is None or hi is None:               # 落在测量范围之外
            b, key = (pairs[0] if lo is None else pairs[-1])
            return float(decode_pure[key]["p50_ms"]), f"extrapolated:{key}"

        (b_lo, k_lo), (b_hi, k_hi) = lo, hi
        y_lo = decode_pure[k_lo]["p50_ms"]
        y_hi = decode_pure[k_hi]["p50_ms"]
        frac = (batch_size - b_lo) / (b_hi - b_lo)
        return (float(y_lo + (y_hi - y_lo) * frac),
                f"interpolated:{k_lo}..{k_hi}")

    def max_chunk_tokens(self) -> float:
        """
        预算允许的最大 chunk（连续值，不取整）。

        `chunk* = (target − base) / k`。负值表示**纯 decode 一步就已经超过预算**，
        此时不存在任何可行的 chunk。
        """
        return (self.target - self.base_decode) / self.k

    @classmethod
    def from_gpu_profile(cls, path: str | None = None,
                         target_decode_ms: float = 25.0,
                         base_decode_ms: float | None = None,
                         k: float | None = None,
                         batch_size: int | None = None,
                         **kwargs) -> "ChunkedPrefillTuner":
        """
        用 `profile_real_gpu.py` 产出的实测数据构造 tuner。

        为什么必须有这个入口：默认参数（base=12ms, k=0.004）是**示例值**，
        实测（A800）是 base=21.2ms, k≈0.0997 —— k 差了近 25 倍。
        直接使用默认值会得出"目标 25ms 下 chunk=2048"这种在真机上
        （实测约 225ms/步）完全达不到的结论。

        参数来源：
            base_decode_ms = decode_pure.<batch>.p50_ms
            k              = (decode_interleaved.p50_ms - base) / chunk_prefill_tokens
                             （即"每多一个 prefill token，decode 步长增加多少毫秒"）
            prefill_base_ms = prefill_2048_ms

        **batch_size 很重要**：不给时沿用 batch-1（校准点，也是最乐观的一档）。但真实
        服务通常跑 `--max-num-seqs 6` 以上，`base` 会明显更大，chunk* 因此更小；到
        batch 32 时纯 decode 一步就超过 25 ms，任何 chunk 都不可行。生产环境请显式传入。
        """
        path = path or cls.DEFAULT_PROFILE
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到实测数据 {path}；请先在真实 GPU 上运行 "
                f"loi/prefill_decode/experiments/profile_real_gpu.py")
        with open(path, encoding="utf-8") as f:
            p = json.load(f)

        m = p["measurements"]
        decode_pure = m["decode_pure"]
        measured_base = decode_pure["batch1"]["p50_ms"]
        inter = m["decode_interleaved"]
        measured_k = ((inter["p50_ms"] - measured_base)
                      / inter["chunk_prefill_tokens"])
        prefill_2048 = m.get("prefill_2048_ms")

        if batch_size is None:
            batch_base, base_source = measured_base, "measured:batch1"
        else:
            batch_base, base_source = cls._base_for_batch(decode_pure, batch_size)

        tuner = cls(
            base_decode_ms=batch_base if base_decode_ms is None else base_decode_ms,
            k=measured_k if k is None else k,
            target_decode_ms=target_decode_ms,
            prefill_base_ms=prefill_2048 if prefill_2048 else 180.0,
            **kwargs,
        )
        # 记录出处，便于日志里一眼看出这份参数是哪台机器、哪个 batch 测的
        tuner.calibration = {
            "source": path,
            "gpu": p.get("env", {}).get("gpu"),
            "torch": p.get("env", {}).get("torch"),
            "batch_size": batch_size,
            "base_decode_source": base_source,
            "measured_base_decode_ms": measured_base,
            "used_base_decode_ms": round(tuner.base_decode, 3),
            "measured_k_ms_per_token": round(measured_k, 5),
            "measured_prefill_2048_ms": prefill_2048,
            "interleave_ratio": round(inter["p50_ms"] / measured_base, 3),
            "max_chunk_tokens": round(tuner.max_chunk_tokens(), 1),
        }
        return tuner
