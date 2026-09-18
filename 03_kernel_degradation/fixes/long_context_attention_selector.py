"""
fixes/long_context_attention_selector.py — 长上下文自动选择最优 attention kernel。

根据当前序列长度、可用后端，返回应使用的 kernel 名称与原因，
供调用方在生成过程中动态切换（如超长时切到 varlen / 滑动窗口）。

修复：本文件原先用 `seq_len > window_size * 2`（window=4096 → 阈值 8192）
判定 varlen，而 `kernel_inspector.recommend()` 用的是 `seq_len > 4096`。
同一个 8192 长度的序列，两个组件会给出**不同**的 kernel 推荐
（8192 正是本仓库的目标序列长度），运行时会在两条路径间来回切。
现在两者共用 `VARLEN_THRESHOLD`，边界只定义一次。
"""

from dataclasses import dataclass

# 唯一的 varlen 判定阈值：序列长度超过它就切 varlen
VARLEN_THRESHOLD = 4096


@dataclass
class KernelChoice:
    name: str
    reason: str
    supports_varlen: bool = False


class LongContextAttentionSelector:
    def __init__(self, flash_available: bool = True, window_size: int | None = None,
                 varlen_threshold: int = VARLEN_THRESHOLD):
        self.flash = flash_available
        # window_size 为旧参数名，语义就是 varlen 阈值（保留以兼容旧调用）
        self.threshold = window_size if window_size is not None else varlen_threshold

    def select(self, seq_len: int, num_heads: int = 32) -> KernelChoice:
        if not self.flash:
            return KernelChoice("math", "flash attention 不可用，退回 math（慢）")
        if seq_len > self.threshold:
            return KernelChoice("flash_attn_varlen",
                                f"seq_len={seq_len} > {self.threshold}，"
                                f"超长序列使用变长 flash attention",
                                supports_varlen=True)
        return KernelChoice("flash_attn",
                            f"seq_len={seq_len} <= {self.threshold}，"
                            f"标准 flash attention 已是最优")
