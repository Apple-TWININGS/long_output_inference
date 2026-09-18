"""
experiments/measure_crossnode_link.py — measure the inter-node link that a
disaggregated prefill/decode deployment has to move KV over.

Why this exists: `compare_disaggregated.py` models the disaggregated case with an
assumed prefill cost of 200 ms and the note "slightly slower: KV crosses nodes".
That assumption was never quantified. A single 8192-token request on an 8B GQA model
carries **1.0 GiB** of KV, so the transfer time is entirely a property of the link —
and it is a *fixed* per-request cost that does not amortize the way decode does.

This script measures, between two hosts:
  1. connection round-trip time;
  2. achievable throughput in both directions;
  3. a cipher control, to separate "the link is slow" from "SSH encryption is slow".

Then it converts bandwidth into KV transfer time for representative models/sequence
lengths, and compares that against the decode time of the same request.

Run it from the host that will act as the prefill node, with passwordless SSH into the
decode node:

    python measure_crossnode_link.py --host <gateway> --port <decode-node-ssh-port>

Note on the measurement boundary: container IPs on this kind of platform are usually
not routable across hosts, so the path measured here goes through the provider's public
SSH gateway. Production disaggregation uses RDMA or a direct data path, which is faster.
Treat the result as an **upper bound on transfer time** for this topology, not as a
property of KV transfer in general.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time

# 128 KiB per token for an 8B GQA model (32 layers / 8 KV heads / head_dim 128 / fp16)
KV_MIB_PER_TOKEN = {"llama3-8b (GQA, 128 KiB/token)": 2 * 32 * 8 * 128 * 2 / 1024 / 1024,
                    "qwen2.5-1.5b (GQA, 24 KiB/token)": 2 * 28 * 2 * 128 * 2 / 1024 / 1024}
DECODE_STEP_S = 0.02118          # measured on A800, batch 1, ctx 2048


def ssh_base(host: str, port: str, cipher: str | None = None) -> list:
    cmd = ["ssh"]
    if cipher:
        cmd += ["-c", cipher]
    cmd += ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=15",
            "-p", port, f"root@{host}"]
    return cmd


def measure_rtt(base: list, n: int = 5) -> list:
    """Round-trip time of a connect + `echo` (includes the SSH handshake)."""
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        if subprocess.run(base + ["echo ok"], capture_output=True).returncode == 0:
            out.append(time.perf_counter() - t0)
    return out


def push_throughput(base: list, mib: int):
    """Local -> remote: generate mib MiB of zeros and pipe them over SSH, discarded."""
    t0 = time.perf_counter()
    src = subprocess.Popen(["dd", "if=/dev/zero", "bs=1M", f"count={mib}"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    dst = subprocess.Popen(base + ["cat > /dev/null"], stdin=src.stdout,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    src.stdout.close()
    dst.wait()
    src.wait()
    dt = time.perf_counter() - t0
    return dt, mib / dt


def pull_throughput(base: list, mib: int):
    """Remote -> local: the peer generates zeros, we count the bytes received."""
    t0 = time.perf_counter()
    p = subprocess.Popen(base + [f"dd if=/dev/zero bs=1M count={mib} 2>/dev/null"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    received = 0
    while True:
        chunk = p.stdout.read(1 << 20)
        if not chunk:
            break
        received += len(chunk)
    p.wait()
    dt = time.perf_counter() - t0
    return dt, received / (1 << 20) / dt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--host", required=True, help="SSH gateway host of the peer")
    ap.add_argument("--port", required=True, help="SSH port of the peer")
    ap.add_argument("--mib", type=int, default=512, help="payload per transfer")
    ap.add_argument("--out", default="crossnode_link.json")
    args = ap.parse_args(argv)

    base = ssh_base(args.host, args.port)
    print(f"peer: {args.host}:{args.port}   payload: {args.mib} MiB\n")

    rtts = measure_rtt(base)
    if not rtts:
        print("connection failed", file=sys.stderr)
        return 1
    print("=== 1) connect round-trip (5x) ===")
    for i, r in enumerate(rtts, 1):
        print(f"  {i}: {r * 1000:.0f} ms")
    rtt_med = statistics.median(rtts)
    print(f"  median: {rtt_med * 1000:.0f} ms")

    print(f"\n=== 2) throughput prefill-node -> decode-node ===")
    dt_push, bw_push = push_throughput(base, args.mib)
    print(f"  {args.mib} MiB in {dt_push:.2f}s -> {bw_push:.1f} MiB/s")

    print(f"\n=== 3) throughput decode-node -> prefill-node ===")
    dt_pull, bw_pull = pull_throughput(base, args.mib)
    print(f"  {args.mib} MiB in {dt_pull:.2f}s -> {bw_pull:.1f} MiB/s")

    print("\n=== 4) cipher control: link-bound or crypto-bound? ===")
    ciphers = {}
    for c in ("aes128-gcm@openssh.com", "chacha20-poly1305@openssh.com"):
        _, bw = push_throughput(ssh_base(args.host, args.port, c), max(128, args.mib // 2))
        ciphers[c] = round(bw, 1)
        print(f"  {c:32s} {bw:7.1f} MiB/s")
    vals = list(ciphers.values())
    spread = (max(vals) - min(vals)) / max(vals) if vals else 0.0
    print(f"  spread across ciphers: {spread * 100:.1f}%")

    bw = max(bw_push, bw_pull, max(vals))
    print(f"\n=== 5) KV transfer cost at {bw:.1f} MiB/s ===")
    rows = []
    for name, per_tok in KV_MIB_PER_TOKEN.items():
        for seq in (2048, 8192):
            kv = per_tok * seq
            t = kv / bw
            rows.append({"model": name, "seq": seq, "kv_mib": round(kv, 1),
                         "transfer_s": round(t, 2)})
            print(f"  {name:34s} seq={seq:5d}  KV={kv:7.1f} MiB  transfer {t:6.2f} s")

    decode_s = 8192 * DECODE_STEP_S
    kv8k = 1.0 * 1024
    print(f"\n  for reference, 8192 decode steps take {decode_s:.1f} s;")
    print(f"  transferring 1.0 GiB of KV ({kv8k:.0f} MiB) at {bw:.1f} MiB/s "
          f"costs {kv8k / bw:.1f} s = {kv8k / bw / decode_s:.1%} of that")
    print(f"  -> disaggregation must save more than {kv8k / bw / decode_s:.1%} "
          f"of decode time before the transfer pays for itself")

    out = {
        "peer": f"{args.host}:{args.port}",
        "payload_mib": args.mib,
        "rtt_ms_median": round(rtt_med * 1000, 1),
        "rtt_ms_all": [round(r * 1000, 1) for r in rtts],
        "push_mib_s": round(bw_push, 1),
        "pull_mib_s": round(bw_pull, 1),
        "cipher_mib_s": ciphers,
        "cipher_spread": round(spread, 3),
        "best_mib_s": round(bw, 1),
        "kv_transfer": rows,
        "overhead_fraction_of_decode": round(kv8k / bw / decode_s, 4),
        "path_note": "measured through the provider's public SSH gateway; "
                     "production disaggregation would use RDMA/direct, which is faster",
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
