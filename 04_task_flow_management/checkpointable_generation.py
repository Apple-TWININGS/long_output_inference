"""
checkpointable_generation.py — 支持断点续写 / 暂停恢复。

长生成过程中每生成一段（checkpoint_interval tokens）保存一次 KV cache 快照
（或等价地保存已生成文本 + 前缀），支持中断后从最近 checkpoint 恢复，
避免从头重跑 8K。本模块提供状态机与序列化接口（KV 快照对接 05 层三级缓存）。
"""

import json
import time
from dataclasses import dataclass, field


@dataclass
class Checkpoint:
    step: int                 # 已生成 token 数
    text: str                  # 已生成文本
    kv_ref: str | None = None  # 对应 KV cache 的缓存键（由 05 层分配）
    saved_at: float = field(default_factory=time.time)


class CheckpointableGenerator:
    def __init__(self, checkpoint_interval: int = 1024):
        self.interval = checkpoint_interval
        self.checkpoints: list[Checkpoint] = []

    def should_checkpoint(self, generated_tokens: int) -> bool:
        """
        是否该打 checkpoint。

        修复：原实现是 `generated_tokens % interval == 0`，要求已生成 token 数
        恰好等于 interval 的整数倍。真实生成里 token 数是逐段累加的
        （例如每次 +787），几乎不可能正好落在 1024/2048 上 →
        checkpoint 永远不触发（端到端示例里 checkpoints 恒为 0）。
        现在改为"跨过了一个 interval 边界就打"。
        """
        if generated_tokens <= 0:
            return False
        boundary = generated_tokens // self.interval
        if boundary < 1:
            return False
        if not self.checkpoints:
            return True
        return boundary > self.checkpoints[-1].step // self.interval

    def save(self, generated_tokens: int, text: str, kv_ref: str | None = None) -> Checkpoint:
        cp = Checkpoint(step=generated_tokens, text=text, kv_ref=kv_ref)
        self.checkpoints.append(cp)
        return cp

    def latest(self) -> Checkpoint | None:
        return self.checkpoints[-1] if self.checkpoints else None

    def resume_from(self, checkpoint: Checkpoint) -> str:
        """返回恢复时已有的前缀文本，供续写。"""
        return checkpoint.text

    def to_json(self) -> str:
        return json.dumps([{"step": c.step, "text": c.text, "kv_ref": c.kv_ref}
                           for c in self.checkpoints], ensure_ascii=False)
