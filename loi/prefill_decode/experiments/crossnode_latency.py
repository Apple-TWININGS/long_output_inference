"""
crossnode_latency.py — 跨节点「延迟 + 带宽」两参数模型（在 010机 上运行，测到对端容器）。

为什么补这个：
之前的跨节点测量只报了一个吞吐数字（512 MiB → 82.1 MiB/s）。但 fabric 类拓扑
（InfiniBand / RoCE）与公网网关的差别，主要不在**饱和带宽**，而在**每次传输的固定
开销**：P/D 分离要搬的是一块块 KV，如果每块都要付一次 RTT，那么"小载荷"才是常态，
而吞吐量数字完全反映不了这件事。

本脚本：
  1. 用 SSH ControlMaster 复用同一条 TCP 连接，测**每条命令的往返延迟**（去掉握手噪声）
  2. 在同一连接上扫载荷 1 KiB → 256 MiB，测每次传输耗时
  3. 拟合 t(bytes) = a + bytes / bw，得到**固定开销 a** 与**带宽 bw**
  4. 换算成 KV 分块的传输时间，并与 decode 步预算对比

诚实边界：这里测的是**经公网 SSH 网关**的路径，不是 RDMA。所以 a 里含 SSH 协议开销，
bw 受网关限速。它给出的是该拓扑的上界，不是 fabric 的性能。
"""

from __future__ import annotations

import statistics
import subprocess
import time

HOST = "connect.nma1.seetacloud.com"
PORT = "45932"
CTL = "/tmp/loi_cm_ctl"

# (标签, 字节数)
SIZES = [
    ("1 KiB", 1 << 10),
    ("16 KiB", 16 << 10),
    ("64 KiB", 64 << 10),
    ("256 KiB", 256 << 10),
    ("1 MiB", 1 << 20),
    ("4 MiB", 4 << 20),
    ("16 MiB", 16 << 20),
    ("64 MiB", 64 << 20),
    ("256 MiB", 256 << 20),
]

SSH_TARGET = f"root@{HOST}"
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20", "-p", PORT]


def open_master() -> bool:
    subprocess.run(["ssh", *SSH_OPTS, "-o", "ControlMaster=yes", "-o",
                    f"ControlPath={CTL}", "-o", "ControlPersist=600", "-N", "-f",
                    SSH_TARGET], check=False)
    time.sleep(2)
    r = subprocess.run(["ssh", *SSH_OPTS, "-o", f"ControlPath={CTL}", SSH_TARGET, "echo ok"],
                       capture_output=True)
    return r.returncode == 0


def close_master() -> None:
    subprocess.run(["ssh", *SSH_OPTS, "-o", f"ControlPath={CTL}", "-O", "exit",
                    SSH_TARGET], check=False)


def cmd_over_master(cmd: str) -> float:
    """在复用连接上执行一条命令，返回耗时（秒）。"""
    t0 = time.perf_counter()
    subprocess.run(["ssh", *SSH_OPTS, "-o", f"ControlPath={CTL}", SSH_TARGET, cmd],
                   capture_output=True)
    return time.perf_counter() - t0


def send_over_master(nbytes: int) -> float:
    """
    在复用连接上发送 nbytes **随机**字节并由对端丢弃，返回耗时。

    必须用随机数据：全零负载高度可压缩，一旦链路上有任何压缩（SSH、网关、甚至内核
    TCP 缓冲效应），测出来的就不是网络。实测中 /dev/zero 让 16 MiB 那一点跑到
    264 MiB/s、把拟合带偏成 a=0，就是这个问题。KV 数据本身不可压缩，随机流才是对的。
    """
    t0 = time.perf_counter()
    src = subprocess.Popen(["head", "-c", str(nbytes), "/dev/urandom"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    dst = subprocess.Popen(["ssh", *SSH_OPTS, "-o", f"ControlPath={CTL}", SSH_TARGET,
                            "cat > /dev/null"],
                           stdin=src.stdout, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    src.stdout.close()
    dst.wait()
    src.wait()
    return time.perf_counter() - t0


def robust_fit(rows: list, local_overhead: float) -> tuple:
    """
    稳健两参数估计，而不是对所有点做最小二乘。

    最小二乘会被最大的那个点支配（256 MiB 的 4 秒完全压过 1 KiB 的 9 毫秒），
    于是截距被拟合成 0 —— 但小载荷的耗时明明全是固定开销。正确做法：
      固定开销 a = 小载荷平台段中位耗时（这段里传输时间可忽略）
      带宽     bw = 最大载荷的有效吞吐
    并报出两者的交叉点：低于它由延迟主导，高于它由带宽主导。
    """
    small = [r["seconds"] for r in rows if r["bytes"] <= (64 << 10)]
    a = max(0.0, statistics.median(small) - local_overhead) if small else 0.0
    big = max(rows, key=lambda r: r["bytes"])
    bw = (big["bytes"] / (1 << 20)) / big["seconds"] if big["seconds"] > 0 else 0.0
    # 交叉点：a = bytes / bw
    cross_mib = a * bw if bw > 0 else 0.0
    return a, bw, cross_mib


def main() -> int:
    if not open_master():
        print("ControlMaster 建立失败")
        return 1
    try:
        print(f"对端: {HOST}:{PORT}（复用单条 TCP 连接）\n")

        # ---- 1) 每条命令的往返延迟 ----
        print("=== 1) 复用连接上每条命令的往返延迟（20 次）===")
        rtts = [cmd_over_master("echo x") for _ in range(20)]
        med = statistics.median(rtts)
        print(f"  中位 {med * 1000:.1f} ms   最小 {min(rtts) * 1000:.1f} ms   "
              f"最大 {max(rtts) * 1000:.1f} ms")
        # 本地进程启动开销也要扣掉，否则会把 ssh 客户端启动时间算进网络
        local = [time.perf_counter() - (lambda t: t)(time.perf_counter())
                 for _ in range(1)]
        base_local = []
        for _ in range(10):
            t0 = time.perf_counter()
            subprocess.run(["true"], capture_output=True)
            base_local.append(time.perf_counter() - t0)
        local_med = statistics.median(base_local)
        net_med = max(0.0, med - local_med)
        print(f"  扣掉本地 true 启动开销 {local_med * 1000:.1f} ms → 网络往返约 "
              f"{net_med * 1000:.1f} ms")

        # ---- 2) 传输时间 vs 载荷 ----
        print("\n=== 2) 传输耗时 vs 载荷（同一连接）===")
        print(f"{'载荷':>8} {'耗时(s)':>10} {'有效MiB/s':>12} {'含固定开销?':>12}")
        print("-" * 46)
        points = []
        rows = []
        for label, nbytes in SIZES:
            dt = send_over_master(nbytes)
            eff = (nbytes / (1 << 20)) / dt if dt > 0 else 0
            points.append((nbytes, dt))
            rows.append({"label": label, "bytes": nbytes, "seconds": round(dt, 4),
                         "effective_mib_s": round(eff, 1)})
            print(f"{label:>8} {dt:>10.3f} {eff:>12.1f} {'是' if nbytes < (4 << 20) else '较小':>12}")

        a, bw, cross_mib = robust_fit(rows, local_med)
        print(f"\n=== 3) 两参数估计 t = a + bytes/bw ===")
        print(f"  固定开销 a   = {a * 1000:.1f} ms   （小载荷平台段，已扣本地开销）")
        print(f"  带宽     bw  = {bw:,.1f} MiB/s   （最大载荷 {rows[-1]['label']}）")
        print(f"  交叉点       = {cross_mib:.2f} MiB  —— 低于它延迟主导，高于它带宽主导")

        # ---- 4) 换算成 KV 分块 ----
        print("\n=== 4) 换算：KV 分块传输时间（8B GQA，128 KiB/token）===")
        print(f"{'分块':>16} {'体积':>10} {'传输时间':>12} {'相对 21.18ms 步长':>18}")
        print("-" * 60)
        kv_rows = []
        for label, toks in (("128 token", 128), ("1024 token (1块)", 1024),
                            ("8192 token (整请求)", 8192)):
            mib = 128 * toks / 1024
            t = a + mib / bw if bw > 0 else 0
            kv_rows.append({"label": label, "tokens": toks, "mib": round(mib, 2),
                            "seconds": round(t, 4),
                            "x_decode_step": round(t / 0.02118, 2)})
            print(f"{label:>16} {mib:>9.1f}M {t:>11.3f}s {t / 0.02118:>17.1f}x")

        print(f"\n  结论：{cross_mib:.2f} MiB 以下由固定开销 a={a * 1000:.0f} ms 主导，"
              f"与体积几乎无关；")
        print(f"        吞吐量数字（{bw:.0f} MiB/s）完全体现不了这一段。")

        # ---- 5) 分块 vs 整块：为什么小分块会更差 ----
        print("\n=== 5) 分块传输的代价（同一块 1 GiB KV）===")
        print("  固定开销按**每块**支付，所以切得越碎越慢；只有并发在飞才能摊薄。")
        print(f"{'分块大小':>10} {'块数':>6} {'串行总耗时':>12} {'需并发数才能追平整块':>22}")
        print("-" * 56)
        one_shot = a + 1024 / bw
        shard_rows = []
        for chunk_mib in (1, 4, 16, 64, 256, 1024):
            nblk = 1024 // chunk_mib
            serial = nblk * (a + chunk_mib / bw)
            need = max(1, round(serial / one_shot))
            shard_rows.append({"chunk_mib": chunk_mib, "blocks": nblk,
                               "serial_seconds": round(serial, 2),
                               "concurrency_to_match_one_shot": need})
            print(f"{chunk_mib:>9.0f}M {nblk:>6} {serial:>11.2f}s {need:>21}")
        print(f"\n  整块一次发（1 GiB）: {one_shot:.2f}s")

        print("\n  边界：本测量经公网 SSH 网关，a 含 SSH 协议开销，bw 受网关限速；"
              "RDMA fabric 的 a 会小得多。")

        # ---- 写产物 ----
        import json
        doc = {
            "topology": f"{HOST}:{PORT} via public SSH gateway",
            "note": "容器内网 IP 跨机不可路由，因此经公网网关；这不是 RDMA fabric。",
            "rtt_ms_network": round(net_med * 1000, 2),
            "fixed_overhead_ms": round(a * 1000, 2),
            "bandwidth_mib_s": round(bw, 1),
            "crossover_mib": round(cross_mib, 3),
            "crossover_meaning": "低于它由固定开销主导，高于它由带宽主导",
            "sizes": rows,
            "kv_blocks": kv_rows,
            "sharding": shard_rows,
            "one_shot_1gib_s": round(one_shot, 2),
            "measurement_notes": [
                "载荷必须用随机数据：全零可压缩，曾把 16 MiB 测成 264 MiB/s 并带偏拟合。",
                "中间尺寸（16–64 MiB）存在网关缓冲导致的非单调噪声，稳态带宽取最大载荷。",
                "固定开销 a 取小载荷平台段中位耗时并扣除本地进程启动开销。",
            ],
        }
        with open("docs/results/crossnode_latency.json", "w", encoding="utf-8",
                  newline="\n") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        print("  written docs/results/crossnode_latency.json")
        return 0
    finally:
        close_master()


if __name__ == "__main__":
    raise SystemExit(main())
