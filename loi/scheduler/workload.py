"""
workload.py — 可复现的长输出混合负载生成器。

设计动机：原基准里长短请求的**输出长度完全一致**（长=8192、短=2048），
所有短请求会在同一步一起完成，形成"整齐的波次"，把调度策略之间的差异
抹平（v1 与 v2 测出来几乎一样）。真实在线服务里短请求长度是分布的。

本模块用固定随机种子生成混合负载，保证：
  - 每次运行结果完全一致（可复现、可写进文档）；
  - 长短输出混杂，且长请求先到（复现"一个 8K 请求阻塞一堆短请求"的长尾场景）。
"""

from __future__ import annotations

import random
from typing import List, Sequence, Tuple

from .scheduler_v1 import Request

# 短请求输出长度分布（tokens）与权重：短问答/摘要/短文案混杂
SHORT_OUTPUT_CHOICES = (256, 512, 1024, 2048)
SHORT_OUTPUT_WEIGHTS = (0.35, 0.30, 0.20, 0.15)


def make_long_tail_workload(
    n_long: int = 4,
    n_short: int = 32,
    long_input: int = 2048,
    long_output: int = 8192,
    short_input: int = 512,
    seed: int = 20240903,
) -> Tuple[List[Request], List[int]]:
    """
    返回 (requests, arrival_steps)。

    到达顺序：长请求先到（长尾阻塞的根因），随后短请求在同一时刻涌入。
    全部 burst 到 step 0，用于复现"batch 一开始就被长请求占满"的场景。
    """
    rng = random.Random(seed)
    reqs: List[Request] = []
    arrivals: List[int] = []

    for i in range(n_long):
        reqs.append(Request(rid=f"long-{i:02d}", input_len=long_input,
                            max_output_len=long_output))
        arrivals.append(0)

    for i in range(n_short):
        out = rng.choices(SHORT_OUTPUT_CHOICES, weights=SHORT_OUTPUT_WEIGHTS, k=1)[0]
        reqs.append(Request(rid=f"short-{i:02d}", input_len=short_input,
                            max_output_len=out))
        arrivals.append(0)

    return reqs, arrivals


def make_sustained_short_pressure(
    n_short: int = 500,
    n_long: int = 2,
    long_output: int = 8192,
    long_input: int = 2048,
    short_input: int = 512,
    arrival_gap_steps: int = 60,
    saturate_at_t0: int = 6,
    seed: int = 7,
) -> Tuple[List[Request], List[int]]:
    """
    短请求**持续涌入**的场景：用于验证"长请求会不会被饿死"（v3/v4 的老化）。

    关键：开头先让 `saturate_at_t0` 个短请求与长请求**同时**到达，把 batch
    占满；之后每 `arrival_gap_steps` 步再来一个短请求，使等待队列始终非空。
    只有这样，"纯短剩余优先"的策略（v2）才会真正让长请求永远排不上队
    —— 若短请求是慢慢来的，长请求会在压力形成之前就挤进 batch，
    饥饿现象根本复现不出来。
    """
    rng = random.Random(seed)
    reqs: List[Request] = []
    arrivals: List[int] = []

    for i in range(n_long):
        reqs.append(Request(rid=f"long-{i:02d}", input_len=long_input,
                            max_output_len=long_output))
        arrivals.append(0)

    for i in range(n_short):
        out = rng.choices(SHORT_OUTPUT_CHOICES, weights=SHORT_OUTPUT_WEIGHTS, k=1)[0]
        reqs.append(Request(rid=f"short-{i:03d}", input_len=short_input,
                            max_output_len=out))
        if i < saturate_at_t0:
            arrivals.append(0)                       # 先把 batch 占满
        else:
            arrivals.append((i - saturate_at_t0 + 1) * arrival_gap_steps)

    return reqs, arrivals


__all__ = ["make_long_tail_workload", "make_sustained_short_pressure",
           "SHORT_OUTPUT_CHOICES", "SHORT_OUTPUT_WEIGHTS"]
