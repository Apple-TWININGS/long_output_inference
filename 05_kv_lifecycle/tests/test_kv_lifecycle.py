"""
tests/test_kv_lifecycle.py — 三级缓存 / 分页回收 / swap 策略 / KV 公式的回归测试。

覆盖的历史缺陷：
  - _Tier.put 对同 key 重复累加尺寸 → 容量虚高、逐出提前
  - fetch() 命中后不回填 GPU → LRU 语义失效
  - 磁盘层不存在 → 只有两级却被描述成三级
  - BlockRecycler.defrag() 什么都不做却返回一个有误导性的计数
  - SwapPolicy.select_victims() 忽略显存压力，与 decide() 自相矛盾
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

hc = importlib.import_module("05_kv_lifecycle.hierarchical_cache")
br = importlib.import_module("05_kv_lifecycle.block_recycling")
sp = importlib.import_module("05_kv_lifecycle.swap_policy")
dsa = importlib.import_module("05_kv_lifecycle.dsa_eviction_policy")
be = importlib.import_module("05_kv_lifecycle.budget_enforcer")
km = importlib.import_module("05_kv_lifecycle.kv_math")

KVBlock = hc.KVBlock
HierarchicalCache = hc.HierarchicalCache
BlockRecycler = br.BlockRecycler
SwapPolicy = sp.SwapPolicy
SwapDecision = sp.SwapDecision
BlockMeta = sp.BlockMeta
DSAAttentionEvictionPolicy = dsa.DSAAttentionEvictionPolicy
DSABlockMeta = dsa.DSABlockMeta
Budget = be.Budget
BudgetEnforcer = be.BudgetEnforcer
BudgetAction = be.BudgetAction


def test_tier_put_does_not_double_count():
    cache = HierarchicalCache(gpu_mb=100, cpu_mb=100, disk_mb=100)
    cache.store(KVBlock(key="a", size_mb=40))
    assert cache.gpu.used == 40
    cache.store(KVBlock(key="a", size_mb=40))     # 同 key 重入
    assert cache.gpu.used == 40, f"同 key 重入导致重复累加: {cache.gpu.used}"
    assert len(cache.gpu) == 1
    print("[PASS] test_tier_put_does_not_double_count")


def test_three_tier_migration():
    """GPU 满 → CPU；CPU 满 → 磁盘。验证三级真的存在且计数正确。"""
    cache = HierarchicalCache(gpu_mb=100, cpu_mb=100, disk_mb=1000)
    spilled = []
    for i in range(6):                             # 6 × 40MiB = 240MiB
        spilled += cache.store(KVBlock(key=f"b{i}", size_mb=40))
    st = cache.stats()
    assert st["gpu_blocks"] == 2 and st["cpu_blocks"] == 2, st
    assert st["disk_blocks"] == 2, f"第三级（磁盘）没有收到块: {st}"
    assert len(spilled) == 2
    assert st["gpu_used_mb"] == 80 and st["cpu_used_mb"] == 80
    print("[PASS] test_three_tier_migration", st["gpu_blocks"], st["cpu_blocks"],
          st["disk_blocks"])


def test_fetch_promotes_to_gpu():
    """命中低速层后必须回填 GPU，否则"最近使用"对 LRU 毫无意义。"""
    cache = HierarchicalCache(gpu_mb=100, cpu_mb=100, disk_mb=1000)
    for i in range(4):
        cache.store(KVBlock(key=f"c{i}", size_mb=40))
    assert cache.stats()["cpu_blocks"] == 2
    hit = cache.fetch("c0")                        # 最老的块已被挤到 CPU
    assert hit is not None and hit.tier == "gpu", "命中后未回填 GPU"
    assert cache.hits["cpu"] == 1
    assert cache.fetch("nope") is None and cache.misses == 1
    assert cache.hit_rate() == 0.5                 # 1 hit / (1 hit + 1 miss)
    print("[PASS] test_fetch_promotes_to_gpu", cache.stats()["hits"])


def test_defrag_compacts_and_reports_mapping():
    r = BlockRecycler(n_blocks=16)
    a = r.alloc(3)          # 0,1,2
    r.alloc(2)
    r.free(a)               # 前面空出 0,1,2
    before = r.stats()
    mapping = r.defrag()
    after = r.stats()
    assert after["used"] == before["used"], "压缩不能丢块"
    live = [b.bid for b in r.blocks if not b.free]
    assert live == list(range(after["used"])), f"未压缩到前部: {live}"
    assert mapping == {3: 0, 4: 1}, f"映射不对: {mapping}"
    assert r.stats()["fragmentation"] == 0.0
    print("[PASS] test_defrag_compacts_and_reports_mapping", mapping)


def test_swap_policy_respects_pressure():
    p = SwapPolicy(gpu_pressure_threshold=0.85)
    blocks = [BlockMeta(key=f"k{i}", last_accessed_step=i * 10) for i in range(10)]
    # 压力不足：既不 offload，也不该挑"受害者"
    assert p.select_victims(blocks, gpu_used_ratio=0.3, current_step=1000) == []
    assert p.decide(blocks[0], 0.3, 1000) is SwapDecision.KEEP
    # 压力大：挑最久未访问的
    victims = p.select_victims(blocks, gpu_used_ratio=0.95, current_step=1000, n=3)
    assert [v.key for v in victims] == ["k0", "k1", "k2"]
    # 小块且久未用 → 重算比换入划算
    small = BlockMeta(key="s", last_accessed_step=0, size_mb=4.0)
    assert p.decide(small, 0.95, 1000) is SwapDecision.RECOMPUTE
    print("[PASS] test_swap_policy_respects_pressure")


def test_dsa_eviction_prefers_distant_low_attention():
    pol = DSAAttentionEvictionPolicy()
    blocks = [
        DSABlockMeta("near_hot", 100, distance=1.0, attention=0.9),
        DSABlockMeta("far_cold", 100, distance=9.0, attention=0.05),
        DSABlockMeta("mid", 100, distance=5.0, attention=0.5),
    ]
    victims = pol.select_victims(blocks, gpu_used_ratio=0.9, current_step=100, n=1)
    assert victims[0].key == "far_cold", "应优先驱逐「远且注意力低」的块"
    # 压力不足时不驱逐（与父类判据一致）
    assert pol.select_victims(blocks, gpu_used_ratio=0.1, current_step=100, n=1) == []
    print("[PASS] test_dsa_eviction_prefers_distant_low_attention")


def test_budget_enforcer():
    e = BudgetEnforcer(Budget(max_tokens=4096, swap_threshold=0.85))
    assert e.evaluate(1000) is BudgetAction.ALLOW
    assert e.evaluate(3600) is BudgetAction.SWAP
    assert e.evaluate(4096) is BudgetAction.ABORT
    assert e.remaining(4000) == 96
    assert e.ratio(2048) == 0.5
    print("[PASS] test_budget_enforcer")


def test_kv_math_formula():
    """KV 公式：bytes/token = 2 * layers * kv_heads * head_dim * dtype_bytes。"""
    cfg = dict(num_layers=32, num_kv_heads=8, head_dim=128)     # Llama-3-8B (GQA)
    assert km.kv_bytes_per_token(**cfg) == 2 * 32 * 8 * 128 * 2      # 131072 B
    assert km.kv_bytes_per_token(**cfg) / 1024 == 128.0              # 128 KiB/token
    assert km.kv_gb(8192, **cfg) == 1.0                              # 8K → 1 GiB
    # 无 GQA 的 7B 是它的 4 倍
    mha = dict(num_layers=32, num_kv_heads=32, head_dim=128)
    assert km.kv_gb(8192, **mha) == 4.0
    # 80GB 卡、90% 可用、8K 序列下的并发上限
    assert km.max_concurrency(80.0, 8192, **cfg) == 72
    assert km.block_mib(1024, **cfg) == 128.0
    rows = km.model_table()
    assert len(rows) == len(km.MODEL_PRESETS)
    print("[PASS] test_kv_math_formula",
          {r["model"]: r["kv_gb_at_8k"] for r in rows})


if __name__ == "__main__":
    test_tier_put_does_not_double_count()
    test_three_tier_migration()
    test_fetch_promotes_to_gpu()
    test_defrag_compacts_and_reports_mapping()
    test_swap_policy_respects_pressure()
    test_dsa_eviction_prefers_distant_low_attention()
    test_budget_enforcer()
    test_kv_math_formula()
