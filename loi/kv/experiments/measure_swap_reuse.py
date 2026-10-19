"""
experiments/measure_swap_reuse.py — 换出的 KV 有多少被读回来？以及 swap 到底值不值？

为什么必须测这个：
`HierarchicalCache` 原本只报命中率。但命中率回答不了"swap 策略是否值得"——
一个块被换到 CPU/磁盘后可能再也没人碰，那次搬迁就是纯开销。判断 swap 的经济性
需要的量是**换出后的复用率**（revived / swapped_out），以及它与"重算成本"的比较。

两种可选策略，被 GPU 容量挤出的块只有两个去向：

  swap   —— 搬到 CPU（成本 c_out）；若后来被读回（概率 r），再花 c_in 搬回来，
            但省下一次重算 c_recompute
  drop   —— 直接丢弃（成本 0）；若后来需要（概率 r），付 c_recompute 重算

期望成本：
  E[swap] = c_out + r·c_in − r·c_recompute
  E[drop] = r·c_recompute
  swap 更优  ⟺  c_out + r·(c_in − c_recompute) < r·c_recompute
             ⟺  r > c_out / (2·c_recompute − c_in)  ≡  r*

r* 就是盈亏平衡复用率。本脚本测出真实 r，并与 r* 对照。

成本来自实测（docs/gpu_calibration.md）：
  c_out / c_in  : 128 MiB 块经主机内存 12,215 MiB/s  → 各约 10.5 ms
  c_recompute   : 1024 token 重算，按 prefill 0.0908 ms/token → 约 93 ms

用法：
    python -m loi.kv.experiments.measure_swap_reuse --out swap_reuse.json
"""

from __future__ import annotations

import argparse
import json
import random

from loi.kv.hierarchical_cache import HierarchicalCache, KVBlock

# ---- 实测成本（见 docs/gpu_calibration.md 与 docs/results/p2p_kv_transfer.json） ----
BLOCK_TOKENS = 1024
BLOCK_MIB = 128.0                      # 8B GQA：128 KiB/token × 1024
HOST_BW_MIB_S = 12215.0                # GPU⇄CPU 经主机内存中转，实测
PREFILL_MS_PER_TOKEN = 0.0908          # 实测 prefill(2048)=186.0 ms
C_OUT_S = BLOCK_MIB / HOST_BW_MIB_S            # 换出一次
C_IN_S = BLOCK_MIB / HOST_BW_MIB_S             # 换回一次
C_RECOMPUTE_S = BLOCK_TOKENS * PREFILL_MS_PER_TOKEN / 1000.0


def breakeven_reuse() -> float:
    """r* = c_out / (2·c_recompute − c_in)"""
    return C_OUT_S / (2.0 * C_RECOMPUTE_S - C_IN_S)


def simulate(locality: float, n_requests: int = 40, blocks_per_request: int = 6,
             gpu_blocks: int = 24, seed: int = 20240903) -> dict:
    """
    两阶段负载：
      阶段 1：所有请求写入自己的 blocks_per_request 个块（GPU 装不下 → 换出）
      阶段 2：以概率 locality 决定该请求是否"续写"（重新读回自己的旧块）

    locality 就是复用率的来源：locality=0 时换出的块永远不会被读回。
    """
    rng = random.Random(seed)
    cache = HierarchicalCache(gpu_mb=gpu_blocks * BLOCK_MIB,
                              cpu_mb=4 * gpu_blocks * BLOCK_MIB,
                              disk_mb=16 * gpu_blocks * BLOCK_MIB)
    keys = []
    for r in range(n_requests):
        mine = []
        for b in range(blocks_per_request):
            k = f"req{r:02d}-blk{b}"
            mine.append(k)
            cache.store(KVBlock(key=k, size_mb=BLOCK_MIB))
        keys.append(mine)

    # 阶段 2：续写时读回旧块
    for mine in keys:
        if rng.random() < locality:
            for k in mine:
                cache.fetch(k)

    st = cache.stats()
    reuse = st["reuse_rate"]
    r = 0.0 if reuse is None else reuse
    swapped = st["swapped_out"]["gpu"]

    # 两种策略的期望成本（秒）：以 GPU 换出事件为基数
    e_swap = swapped * (C_OUT_S + r * (C_IN_S - C_RECOMPUTE_S))
    e_drop = swapped * (r * C_RECOMPUTE_S)
    return {
        "locality": locality,
        "swapped_out_gpu": swapped,
        "distinct_evicted": st["distinct_evicted"],
        "distinct_refetched": st["distinct_refetched"],
        "reuse_rate": None if reuse is None else round(reuse, 3),
        "hit_rate": st["hit_rate"],
        "net_cost_swap_s": round(e_swap, 4),
        "net_cost_drop_s": round(e_drop, 4),
        "swap_is_better": e_swap < e_drop,
        "saving_vs_drop_s": round(e_drop - e_swap, 4),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="swap_reuse.json")
    args = ap.parse_args(argv)

    r_star = breakeven_reuse()
    print("=== 实测成本（决定盈亏平衡点）===")
    print(f"  块大小            {BLOCK_MIB:.0f} MiB = {BLOCK_TOKENS} token")
    print(f"  c_out  (换出)     {C_OUT_S * 1000:.2f} ms   @ {HOST_BW_MIB_S:.0f} MiB/s")
    print(f"  c_in   (换回)     {C_IN_S * 1000:.2f} ms")
    print(f"  c_recompute       {C_RECOMPUTE_S * 1000:.2f} ms  @ "
          f"{PREFILL_MS_PER_TOKEN} ms/token")
    print(f"  → 盈亏平衡复用率 r* = c_out/(2·c_recompute − c_in) = **{r_star:.3%}**")
    print(f"    即：换出后复用率低于 {r_star:.1%} 时，drop（丢弃重算）反而更省\n")

    print("=== 不同局部性下的实测复用率与两种策略成本 ===")
    header = (f"{'locality':>9} {'evicted':>8} {'refetch':>8} {'reuse':>7} "
              f"{'net_swap':>10} {'net_drop':>10}  {'结论':>8}")
    print(header)
    print("-" * len(header))
    rows = []
    for loc in (0.0, 0.05, 0.10, 0.25, 0.50, 0.90):
        row = simulate(loc)
        rows.append(row)
        reuse = "n/a" if row["reuse_rate"] is None else f"{row['reuse_rate']:.1%}"
        verdict = "swap" if row["swap_is_better"] else "drop"
        print(f"{loc:>9.2f} {row['distinct_evicted']:>8d} "
              f"{row['distinct_refetched']:>8d} "
              f"{reuse:>7} {row['net_cost_swap_s']:>10.4f} "
              f"{row['net_cost_drop_s']:>10.4f}  {verdict:>8}")

    doc = {
        "block_mib": BLOCK_MIB,
        "block_tokens": BLOCK_TOKENS,
        "costs_s": {"c_out": round(C_OUT_S, 5), "c_in": round(C_IN_S, 5),
                    "c_recompute": round(C_RECOMPUTE_S, 5)},
        "source": "c_out/c_in from docs/results/p2p_kv_transfer.json (host-staged "
                  "12215 MiB/s); c_recompute from measured prefill 186.0 ms / 2048 tokens",
        "breakeven_reuse_rate": round(r_star, 4),
        "runs": rows,
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
