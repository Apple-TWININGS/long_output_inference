"""
kv_math.py — KV cache 占用的解析式（文档里的数字都由这里算出来，不靠拍脑袋）。

公式（对应 README「公式」小节）：

    bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
    kv_bytes(seq)   = bytes_per_token * seq
    kv_gb(seq)      = kv_bytes(seq) / 1024**3
    并发上限         = floor(gpu_bytes / kv_bytes(seq))

其中因子 2 表示同时缓存 K 和 V 两个张量。
GQA/MQA 会显著减少 `num_kv_heads`（例如 Llama-3-8B 只有 8 个 KV head，
而 Llama-2-7B 是 32 个），这就是"同样是 7B/8B，KV 占用差 4 倍"的原因。

这些函数同时被 05 层的分页缓存与 06 层的端到端示例使用，
保证"文档里的公式"和"代码里的实现"是同一份。
"""

from __future__ import annotations

MIB = 1024 ** 2
GIB = 1024 ** 3

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1}

# 典型 decoder-only 模型的 KV 形状（num_kv_heads = 有 GQA 时的 KV head 数）
MODEL_PRESETS = {
    "llama3-8b (GQA, 8 kv heads)": dict(num_layers=32, num_kv_heads=8, head_dim=128),
    "llama2-7b (MHA, 32 kv heads)": dict(num_layers=32, num_kv_heads=32, head_dim=128),
    "llama3-70b (GQA, 8 kv heads)": dict(num_layers=80, num_kv_heads=8, head_dim=128),
    "llama2-70b (MHA, 64 kv heads)": dict(num_layers=80, num_kv_heads=64, head_dim=128),
}


def kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int,
                       dtype: str = "fp16") -> int:
    """单个 token 的 KV cache 字节数（K 与 V 各一份）。"""
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"未知 dtype: {dtype}，可选 {list(DTYPE_BYTES)}")
    return 2 * num_layers * num_kv_heads * head_dim * DTYPE_BYTES[dtype]


def kv_bytes(seq_len: int, num_layers: int, num_kv_heads: int, head_dim: int,
             dtype: str = "fp16") -> int:
    return kv_bytes_per_token(num_layers, num_kv_heads, head_dim, dtype) * seq_len


def kv_gb(seq_len: int, num_layers: int, num_kv_heads: int, head_dim: int,
          dtype: str = "fp16") -> float:
    return kv_bytes(seq_len, num_layers, num_kv_heads, head_dim, dtype) / GIB


def kv_mib(seq_len: int, num_layers: int, num_kv_heads: int, head_dim: int,
           dtype: str = "fp16") -> float:
    return kv_bytes(seq_len, num_layers, num_kv_heads, head_dim, dtype) / MIB


def max_concurrency(gpu_gb: float, seq_len: int, num_layers: int,
                    num_kv_heads: int, head_dim: int, dtype: str = "fp16",
                    utilization: float = 0.9) -> int:
    """给定显存与序列长度，估算能同时容纳多少个该长度的请求（含利用率折扣）。"""
    per_req = kv_bytes(seq_len, num_layers, num_kv_heads, head_dim, dtype)
    if per_req <= 0:
        return 0
    return int(gpu_gb * GIB * utilization // per_req)


def block_mib(tokens_per_block: int, num_layers: int, num_kv_heads: int,
              head_dim: int, dtype: str = "fp16") -> float:
    """分页 KV 里一个 block 占用的 MiB（与 vLLM 的 block_size 概念一致）。"""
    return kv_mib(tokens_per_block, num_layers, num_kv_heads, head_dim, dtype)


def model_table(seq_len: int = 8192, gpu_gb: float = 80.0,
                tokens_per_block: int = 1024) -> list:
    """生成"模型 × KV 占用 × 并发上限"表，供文档直接引用。"""
    rows = []
    for name, cfg in MODEL_PRESETS.items():
        per_tok_kib = kv_bytes_per_token(**cfg) / 1024
        rows.append({
            "model": name,
            "kv_per_token_kib": round(per_tok_kib, 1),
            "kv_gb_at_8k": round(kv_gb(seq_len, **cfg), 2),
            "block_mib": round(block_mib(tokens_per_block, **cfg), 1),
            "max_concurrency_80g": max_concurrency(gpu_gb, seq_len, **cfg),
        })
    return rows


__all__ = [
    "DTYPE_BYTES", "MODEL_PRESETS", "kv_bytes_per_token", "kv_bytes", "kv_gb",
    "kv_mib", "max_concurrency", "block_mib", "model_table", "MIB", "GIB",
]
