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

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

hc = importlib.import_module("loi.kv.hierarchical_cache")
br = importlib.import_module("loi.kv.block_recycling")
sp = importlib.import_module("loi.kv.swap_policy")
dsa = importlib.import_module("loi.kv.dsa_eviction_policy")
be = importlib.import_module("loi.kv.budget_enforcer")
km = importlib.import_module("loi.kv.kv_math")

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


def test_reuse_rate_counts_blocks_not_events():
    """
    复用率必须按**块身份**统计，不能按分层事件相除。

    反例（曾踩过）：块会被 GPU→CPU→磁盘逐级下沉，从磁盘读回时并不计入
    revived["cpu"]，于是"revived[cpu] / swapped_out[gpu]" 会被稀释，甚至会随
    局部性上升而**下降**（实测出现过 0.25→6.8%、0.50→0.3% 的非单调结果）。
    """
    cache = HierarchicalCache(gpu_mb=2 * 128, cpu_mb=8 * 128, disk_mb=32 * 128)
    for i in range(10):
        cache.store(KVBlock(key=f"b{i}", size_mb=128))
    st = cache.stats()
    assert st["distinct_evicted"] == 8, st          # GPU 只装得下 2 块
    assert st["reuse_rate"] == 0.0                  # 一块都没读回
    # 读回 3 个被挤出的块
    for i in (0, 1, 2):
        assert cache.fetch(f"b{i}") is not None
    st = cache.stats()
    assert st["distinct_refetched"] == 3
    # 注意：把块晋升回 GPU 会再挤出原来驻留的块，分母也会变大——
    # 所以断言恒等式而不是某个写死的分数。
    assert st["distinct_evicted"] >= 8, st
    assert abs(st["reuse_rate"] - 3 / st["distinct_evicted"]) < 1e-9, st
    # 读一个从未被挤出、且仍在 GPU 里的块，不应抬高复用率
    cached_keys = set(KVBlock(key=k).key for k in cache.gpu.keys())
    before = cache.stats()
    for k in cached_keys:
        cache.fetch(k)
    assert cache.stats()["distinct_refetched"] == before["distinct_refetched"]
    print("[PASS] test_reuse_rate_counts_blocks_not_events", st["reuse_rate"])


def test_reuse_rate_undefined_when_nothing_evicted():
    cache = HierarchicalCache(gpu_mb=64 * 128, cpu_mb=64 * 128)
    cache.store(KVBlock(key="only", size_mb=128))
    assert cache.stats()["reuse_rate"] is None      # 无换出 → 无定义，不是 0
    assert cache.stats()["distinct_evicted"] == 0
    print("[PASS] test_reuse_rate_undefined_when_nothing_evicted")


def test_swap_breakeven_matches_documented_arithmetic():
    """
    盈亏平衡复用率 r* = c_out / (2·c_recompute − c_in)。

    这个数决定 swap 策略是正优化还是负优化，所以用文档里发布的实测值把它钉住。
    """
    msr = importlib.import_module("loi.kv.experiments.measure_swap_reuse")
    r_star = msr.breakeven_reuse()
    # 实测：c_out=c_in=128 MiB / 12215 MiB/s ≈ 10.48 ms，c_recompute=1024×0.0908 ≈ 92.98 ms
    assert abs(msr.C_OUT_S - 128.0 / 12215.0) < 1e-12
    assert abs(msr.C_RECOMPUTE_S - 1024 * 0.0908 / 1000.0) < 1e-12
    assert 0.055 < r_star < 0.065, r_star          # ≈ 5.97%
    # 复用率在 r* 上下应给出相反的结论
    lo = msr.simulate(0.05)                        # 实测复用 2.7% < r*
    hi = msr.simulate(0.25)                        # 实测复用 20%  > r*
    assert lo["reuse_rate"] < r_star < hi["reuse_rate"]
    assert lo["swap_is_better"] is False
    assert hi["swap_is_better"] is True
    print("[PASS] test_swap_breakeven_matches_documented_arithmetic",
          f"r*={r_star:.2%}")


def test_reuse_rate_is_monotonic_in_locality():
    """复用率必须随局部性单调上升 —— 非单调说明口径又算错了。"""
    msr = importlib.import_module("loi.kv.experiments.measure_swap_reuse")
    rates = [msr.simulate(loc)["reuse_rate"] for loc in (0.0, 0.10, 0.25, 0.50, 0.90)]
    assert rates == sorted(rates), rates
    assert rates[0] <= 0.01 and rates[-1] > 0.85, rates
    print("[PASS] test_reuse_rate_is_monotonic_in_locality", rates)


if __name__ == "__main__":
    test_tier_put_does_not_double_count()
    test_three_tier_migration()
    test_fetch_promotes_to_gpu()
    test_defrag_compacts_and_reports_mapping()
    test_swap_policy_respects_pressure()
    test_dsa_eviction_prefers_distant_low_attention()
    test_budget_enforcer()
    test_kv_math_formula()
    test_reuse_rate_counts_blocks_not_events()
    test_reuse_rate_undefined_when_nothing_evicted()
    test_swap_breakeven_matches_documented_arithmetic()
    test_reuse_rate_is_monotonic_in_locality()
