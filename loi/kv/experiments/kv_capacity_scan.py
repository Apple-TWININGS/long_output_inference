"""
experiments/kv_capacity_scan.py — KV 容量与三级缓存行为的量化实验。

输出：
  A. 各模型在 8K 序列下、单卡 80GB 时的 KV 占用与并发上限（公式见 kv_math）
  B. 三级缓存模拟：N 个并发 8K 长请求（按串行到达）在给定
     GPU/CPU/磁盘 预算下的分层占用、迁移量与命中率

用法：
    python -m loi.kv.experiments.kv_capacity_scan
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

km = importlib.import_module("loi.kv.kv_math")
hc = importlib.import_module("loi.kv.hierarchical_cache")
_ru = importlib.import_module("loi.reporting")

KVBlock = hc.KVBlock
HierarchicalCache = hc.HierarchicalCache

SEQ_LEN = 8192
TOKENS_PER_BLOCK = 1024
GPU_GB = 80.0

# 三级缓存模拟参数（单机在线服务量级）
SIM = {
    "n_requests": 32,            # 32 个并发长请求（00 层负载画像的上界）
    "tokens_per_request": SEQ_LEN,
    "tokens_per_block": TOKENS_PER_BLOCK,
    "gpu_mb": 24576,             # 24 GiB 给 KV
    "cpu_mb": 131072,            # 128 GiB 主机内存
    "disk_mb": 524288,           # 512 GiB 本地盘
    "model": "llama3-8b (GQA, 8 kv heads)",
}


def collect(verbose: bool = True) -> dict:
    table = km.model_table(seq_len=SEQ_LEN, gpu_gb=GPU_GB,
                           tokens_per_block=TOKENS_PER_BLOCK)
    if verbose:
        print(f"=== A. KV footprint and concurrency (sequence {SEQ_LEN} tokens, single card {GPU_GB:.0f}GB, "
              f"utilization 90%) ===")
        print(_ru.table(
            ["Model", "KV/token(KiB)", "8K total(GiB)", "per 1K-token block(MiB)",
             "Max concurrency"],
            [[r["model"], f"{r['kv_per_token_kib']}", f"{r['kv_gb_at_8k']}",
              f"{r['block_mib']}", str(r["max_concurrency_80g"])] for r in table]))

    # ---------- B. 三级缓存模拟 ----------
    cfg = km.MODEL_PRESETS[SIM["model"]]
    block_mib = km.block_mib(SIM["tokens_per_block"], **cfg)
    cache = HierarchicalCache(gpu_mb=SIM["gpu_mb"], cpu_mb=SIM["cpu_mb"],
                              disk_mb=SIM["disk_mb"])
    blocks_per_req = SIM["tokens_per_request"] // SIM["tokens_per_block"]

    accesses = 0
    earliest_keys, all_keys = [], []
    for req in range(SIM["n_requests"]):
        keys = []
        for i in range(blocks_per_req):        # 生成过程中持续写入新 block
            key = f"r{req:03d}-b{i:02d}"
            cache.store(KVBlock(key=key, size_mb=block_mib))
            keys.append(key)
            # 生成时反复回看最近的 2 个 block（注意力局部性）
            for back in range(1, 3):
                if i - back >= 0:
                    cache.fetch(f"r{req:03d}-b{i - back:02d}")
                    accesses += 1
        earliest_keys.append(keys[0])          # 每个请求最早的 block（最先被换出）
        all_keys.extend(keys)

    # 断点续写：所有请求都完成后，才回头取各自最早的 block。
    # 此时它们大多已经被挤出 GPU —— 这才是真正考验 CPU/磁盘层与回填逻辑的场景。
    revived = [cache.fetch(k) for k in earliest_keys]
    accesses += len(earliest_keys)

    st = cache.stats()
    total_blocks = SIM["n_requests"] * blocks_per_req
    revived_ok = sum(1 for b in revived if b is not None)
    if verbose:
        print(f"\n=== B. Three-tier cache simulation: {SIM['n_requests']} long requests of {SEQ_LEN} tokens, "
              f"{total_blocks} blocks × {block_mib:.0f} MiB = "
              f"{total_blocks * block_mib / 1024:.1f} GiB KV ===")
        print(_ru.table(
            ["Tier", "Capacity(MiB)", "Used(MiB)", "Blocks", "Hits", "Hit share"],
            [["GPU", str(SIM["gpu_mb"]), f"{st['gpu_used_mb']:.0f}",
              str(st["gpu_blocks"]), str(st["hits"]["gpu"]),
              f"{st['hits']['gpu'] / accesses:.1%}"],
             ["CPU", str(SIM["cpu_mb"]), f"{st['cpu_used_mb']:.0f}",
              str(st["cpu_blocks"]), str(st["hits"]["cpu"]),
              f"{st['hits']['cpu'] / accesses:.1%}"],
             ["Disk", str(SIM["disk_mb"]), f"{st['disk_used_mb']:.0f}",
              str(st["disk_blocks"]), str(st["hits"]["disk"]),
              f"{st['hits']['disk'] / accesses:.1%}"]]))
        print(f"  {accesses} accesses, overall hit rate {st['hit_rate']:.1%} (miss {st['misses']}), "
              f"{st['cpu_blocks'] + st['disk_blocks']} blocks left the GPU, "
              f"{st['dropped_mb']:.0f} MiB dropped (did not fit on disk either)")
        print(f"  checkpoint-resume refetch took {len(earliest_keys)} earliest blocks, {revived_ok} succeeded")

    return {
        "experiment": "kv_capacity_scan",
        "params": {"seq_len": SEQ_LEN, "tokens_per_block": TOKENS_PER_BLOCK,
                   "gpu_gb": GPU_GB, **SIM},
        "model_table": table,
        "cache_simulation": {
            "total_blocks": total_blocks,
            "block_mib": round(block_mib, 1),
            "total_kv_gib": round(total_blocks * block_mib / 1024, 2),
            "accesses": accesses,
            "revived_blocks": revived_ok,
            **st,
            "migrated_blocks": st["cpu_blocks"] + st["disk_blocks"],
        },
    }


def main(verbose: bool = True) -> dict:
    return collect(verbose=verbose)


if __name__ == "__main__":
    main()
