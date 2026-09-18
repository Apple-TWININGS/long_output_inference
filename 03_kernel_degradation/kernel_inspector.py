"""
kernel_inspector.py — 检查当前 attention/kernel 走的是否为最优路径。

长上下文（>4096）下，框架可能回退到低效的 naive attention 或 math backend，
导致吞吐骤降。本模块读取环境变量/配置，报告当前 kernel 选择。

varlen 阈值与 `fixes/long_context_attention_selector.py` 共用同一个常量，
避免两个组件对同一序列长度给出互相矛盾的推荐。
"""

import os

from .fixes.long_context_attention_selector import VARLEN_THRESHOLD


class KernelInspector:
    def __init__(self, backend: str = "auto"):
        self.backend = backend  # 可由外部注入真实检测结果

    def detect(self) -> dict:
        """返回当前各算子的 kernel 后端选择。"""
        info = {
            "attention": os.environ.get("ATTN_BACKEND", self.backend),
            "flash_attn": os.environ.get("USE_FLASH_ATTN", "auto"),
            "fa_varlen": os.environ.get("USE_FLASH_ATTN_VARLEN", "auto"),
        }
        return info

    def recommend(self, seq_len: int) -> str:
        """
        根据序列长度推荐最优 attention kernel。

        原实现最后两个分支都返回 "flash_attn"（`if seq_len > 1024` 之后又
        无条件 `return "flash_attn"`），是明显的死分支/占位代码。
        现在按统一的 `VARLEN_THRESHOLD` 给出明确推荐。
        """
        return "flash_attn_varlen" if seq_len > VARLEN_THRESHOLD else "flash_attn"

    def describe(self, seq_len: int) -> dict:
        """给出推荐结果 + 理由，便于日志与告警面板直接使用。"""
        rec = self.recommend(seq_len)
        return {
            "seq_len": seq_len,
            "recommended": rec,
            "reason": (f"seq_len > {VARLEN_THRESHOLD}，长上下文需 varlen 以避免退回慢 kernel"
                       if rec == "flash_attn_varlen"
                       else f"seq_len <= {VARLEN_THRESHOLD}，flash_attn 已是最优路径"),
            "detected": self.detect(),
        }
