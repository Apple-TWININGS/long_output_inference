"""
measure_p2p_kv_transfer.py — 同机两卡之间的 KV 传输代价（PCIe / P2P vs 经主机内存）。

为什么单独测这个：
之前在两台独立实例之间测到 82.1 MiB/s（走 AutoDL 公共 SSH 网关），据此得到
"8K 请求的 1.0 GiB KV 要传 12.5 s = 该请求 decode 时间的 7.2%"。但那是**跨公网**
的路径。生产里的 P/D 分离通常是同机多卡或同机房直连，KV 走 PCIe / NVLink，
带宽可能高两三个数量级。若真如此，那条 "7.2%" 的判据就只对特定拓扑成立，
必须标明适用范围。

本脚本在两卡之间测：
  1. 是否支持 PCIe P2P（cudaDeviceCanAccessPeer）
  2. P2P 直接拷贝的带宽（GPU0 -> GPU1）
  3. 经主机内存中转的带宽（GPU0 -> CPU -> GPU1），作为对照
  4. 换算成 8K / 8B-GQA 请求的 KV（1.0 GiB）传输时间

用法：
    python measure_p2p_kv_transfer.py --out p2p.json [--size-mib 512] [--iters 20]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import torch

# 128 KiB/token：8B GQA（32 层 / 8 KV head / head_dim 128 / fp16）
KV_MIB_8K = 2 * 32 * 8 * 128 * 2 / 1024 / 1024 * 8192      # = 1024 MiB
DECODE_STEP_S = 0.02118                                     # A800 实测，batch1 ctx2048


def timeit(fn, iters: int, warmup: int = 3) -> list:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return out


def sweep(args) -> int:
    """
    载荷大小扫描。

    为什么需要它：只报一个 512 MiB 的数字，读者有理由怀疑那是一个精心挑过的点
    （"也许 292× 只在这个尺寸成立"）。把曲线画出来可以直接回答：带宽在大载荷上
    饱和，小载荷退化为延迟受限——而后者的绝对时间小到不影响结论。

    同时这也是对 NVLink 问题的诚实回应：本机两卡是 PCIe switch（topo=PXB，
    NVLink 全部 inactive），所以**无法**在这里测 NVLink。但 NVLink 的带宽只会
    更高，因此"同机传输代价可忽略"这个结论在 NVLink 下更成立（保守方向）。
    """
    if torch.cuda.device_count() < 2:
        print(f"需要至少 2 张卡，当前 {torch.cuda.device_count()}", file=sys.stderr)
        return 2

    peer_01 = torch.cuda.can_device_access_peer(0, 1)
    print(f"GPU0: {torch.cuda.get_device_properties(0).name}")
    print(f"GPU1: {torch.cuda.get_device_properties(1).name}")
    print(f"P2P 0->1: {peer_01}\n")
    torch.cuda.set_device(0)

    sizes = [1, 4, 16, 64, 128, 256, 512, 1024]
    rows = []
    print(f"{'MiB':>6} {'ms(median)':>12} {'MiB/s':>10} {'GB/s':>7} "
          f"{'1 GiB 用时':>12}")
    print("-" * 56)
    for mib in sizes:
        n_elem = (mib << 20) // 2
        src = torch.empty(n_elem, dtype=torch.float16, device="cuda:0").normal_()
        dst = torch.empty(n_elem, dtype=torch.float16, device="cuda:1")
        torch.cuda.synchronize()
        iters = max(3, min(args.iters, 2_000_000_000 // max(1, mib << 20)))
        ts = timeit(lambda: dst.copy_(src), iters, warmup=2)
        med = statistics.median(ts)
        bw = mib / med
        gib_s = (1024 / bw)
        rows.append({"mib": mib, "median_ms": round(med * 1000, 3),
                     "mib_s": round(bw, 1), "gb_s": round(bw / 1024, 2),
                     "one_gib_s": round(gib_s, 4)})
        print(f"{mib:>6} {med * 1000:>12.3f} {bw:>10.0f} {bw / 1024:>7.2f} "
              f"{gib_s:>11.4f}s")
        del src, dst
        torch.cuda.empty_cache()

    # 结论：用最大的两档看饱和带宽
    big = [r for r in rows if r["mib"] >= 256]
    sat = statistics.mean(r["mib_s"] for r in big)
    small = [r for r in rows if r["mib"] <= 4]
    small_ms = statistics.mean(r["median_ms"] for r in small)
    print(f"\n饱和带宽（≥256 MiB）: {sat:,.0f} MiB/s ({sat / 1024:.1f} GB/s)")
    print(f"小载荷（≤4 MiB）平均耗时: {small_ms:.3f} ms —— 延迟受限，但绝对量可忽略")
    print(f"1 GiB KV 传输: {1024 / sat:.4f} s = "
          f"{1024 / sat / (8192 * DECODE_STEP_S):.4%} 的 decode 时间")
    print(f"\n跨公网网关实测 82.1 MiB/s → 同机快 {sat / 82.1:,.0f} 倍")
    print("注：本机两卡为 PCIe switch（NVLink 全部 inactive），无法测 NVLink；")
    print("    NVLink 带宽只会更高，故“同机可忽略”的结论在 NVLink 下更成立。")

    doc = {"gpu0": torch.cuda.get_device_properties(0).name,
           "gpu1": torch.cuda.get_device_properties(1).name,
           "peer_0_to_1": peer_01,
           "topology_note": "PCIe switch (PXB); NVLink inactive on this host — "
                            "NVLink could not be measured, and would be faster",
           "sweep": rows,
           "saturated_mib_s": round(sat, 1),
           "small_payload_ms": round(small_ms, 3),
           "one_gib_s": round(1024 / sat, 4),
           "fraction_of_decode": round(1024 / sat / (8192 * DECODE_STEP_S), 6),
           "speedup_vs_public_gateway": round(sat / 82.1, 1)}
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="p2p.json")
    ap.add_argument("--size-mib", type=int, default=512)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--sweep", action="store_true",
                    help="扫描多个载荷大小，确认带宽不是单点结论")
    args = ap.parse_args(argv)

    if args.sweep:
        return sweep(args)

    if torch.cuda.device_count() < 2:
        print(f"需要至少 2 张卡，当前 {torch.cuda.device_count()}", file=sys.stderr)
        return 2

    props0 = torch.cuda.get_device_properties(0)
    props1 = torch.cuda.get_device_properties(1)
    nbytes = args.size_mib << 20
    n_elem = nbytes // 2                       # fp16

    print(f"GPU0: {props0.name}")
    print(f"GPU1: {props1.name}")

    peer_01 = torch.cuda.can_device_access_peer(0, 1)
    peer_10 = torch.cuda.can_device_access_peer(1, 0)
    print(f"P2P access: 0->1 {peer_01}, 1->0 {peer_10}\n")

    torch.cuda.set_device(0)
    src = torch.empty(n_elem, dtype=torch.float16, device="cuda:0").normal_()
    dst = torch.empty(n_elem, dtype=torch.float16, device="cuda:1")
    torch.cuda.synchronize()

    results = {"size_mib": args.size_mib, "iterations": args.iters,
               "peer_0_to_1": peer_01, "peer_1_to_0": peer_10,
               "gpu0": props0.name, "gpu1": props1.name}

    # ---------- 1) P2P 直拷 ----------
    if peer_01:
        ts = timeit(lambda: dst.copy_(src), args.iters)
    else:
        # 没有 P2P 时 torch 会自动经主机中转，这里显式走中转路径做对照
        ts = timeit(lambda: dst.copy_(src), args.iters)
        print("（未启用 P2P；以下数值实际是经主机中转的路径）")
    med = statistics.median(ts)
    bw = args.size_mib / med
    print(f"[direct]  {args.size_mib} MiB 中位耗时 {med * 1000:.1f} ms -> {bw:,.0f} MiB/s")
    results["direct_ms_median"] = round(med * 1000, 2)
    results["direct_mib_s"] = round(bw, 1)

    # ---------- 2) 显式经主机内存中转 ----------
    cpu_buf = torch.empty(n_elem, dtype=torch.float16, pin_memory=True)

    def via_host():
        cpu_buf.copy_(src, non_blocking=False)
        dst.copy_(cpu_buf, non_blocking=False)

    ts_host = timeit(via_host, max(3, args.iters // 4))
    med_h = statistics.median(ts_host)
    bw_h = args.size_mib / med_h
    print(f"[via host] {args.size_mib} MiB 中位耗时 {med_h * 1000:.1f} ms -> "
          f"{bw_h:,.0f} MiB/s")
    results["via_host_ms_median"] = round(med_h * 1000, 2)
    results["via_host_mib_s"] = round(bw_h, 1)

    # ---------- 3) 换算 ----------
    best = max(bw, bw_h)
    t_kv = KV_MIB_8K / best
    print(f"\n=== 换算到 8K / 8B-GQA 请求的 KV ===")
    print(f"  KV 体积 = {KV_MIB_8K:.0f} MiB")
    print(f"  传输耗时 = {t_kv:.3f} s")
    print(f"  该请求 decode ≈ 8192 × {DECODE_STEP_S*1000:.2f}ms = "
          f"{8192 * DECODE_STEP_S:.1f} s")
    print(f"  占比 = {t_kv / (8192 * DECODE_STEP_S):.4%}")
    print(f"\n  对照：跨公网网关实测 82.1 MiB/s -> 12.5 s -> 7.2%")
    print(f"  同机路径快了约 {best / 82.1:,.0f} 倍")

    results["kv_mib_8k"] = round(KV_MIB_8K, 1)
    results["kv_transfer_s"] = round(t_kv, 4)
    results["fraction_of_decode"] = round(t_kv / (8192 * DECODE_STEP_S), 6)
    results["speedup_vs_public_gateway"] = round(best / 82.1, 1)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
