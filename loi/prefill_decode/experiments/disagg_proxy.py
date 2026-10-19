"""
experiments/disagg_proxy.py — minimal prefill/decode disaggregation proxy (stdlib only).

vLLM's own example proxy (`benchmarks/disagg_benchmarks/disagg_prefill_proxy_server.py`)
needs `quart`, aiohttp, and two local helper modules. This is the same request flow in
~100 lines of standard library, so the disaggregated measurement can be reproduced without
pulling in a web framework:

    for each request:
        1. POST it to the PREFILL instance with max_tokens=1   (prefill runs, KV is exported)
        2. POST the original request to the DECODE instance    (KV is imported, decode runs)
        3. stream the decode response back to the caller

The two instances are started with complementary `--kv-transfer-config`:
    prefill: {"kv_connector":"P2pNcclConnector","kv_role":"kv_producer",
              "kv_rank":0,"kv_parallel_size":2}
    decode:  {"kv_connector":"P2pNcclConnector","kv_role":"kv_consumer",
              "kv_rank":1,"kv_parallel_size":2}

Usage:
    python disagg_proxy.py --port 8300 \
        --prefill-url http://127.0.0.1:8100/v1/completions \
        --decode-url  http://127.0.0.1:8200/v1/completions
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PREFILL_URL = ""
DECODE_URL = ""
TIMEOUT_S = 900


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode())


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode())


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):          # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            # answer from the decode instance so the benchmark can learn the model name
            try:
                base = DECODE_URL.split("/v1/")[0]
                self._send(200, json.dumps(get_json(f"{base}/v1/models")).encode())
            except Exception as exc:                     # noqa: BLE001
                self._send(500, json.dumps({"error": str(exc)}).encode())
        elif self.path.startswith("/health"):
            self._send(200, b'{"status":"ok"}')
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if not self.path.startswith("/v1/completions"):
            self._send(404, b'{"error":"not found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode())

            # --- stage 1: prefill only -------------------------------------
            prefill_req = dict(body)
            prefill_req["max_tokens"] = 1
            prefill_req["min_tokens"] = 0
            prefill_req.pop("ignore_eos", None)
            post_json(PREFILL_URL, prefill_req)

            # --- stage 2: decode, importing the KV just exported ------------
            out = post_json(DECODE_URL, body)
            self._send(200, json.dumps(out).encode())
        except Exception as exc:                         # noqa: BLE001
            self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode())


def main(argv=None) -> int:
    global PREFILL_URL, DECODE_URL, TIMEOUT_S
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--prefill-url", default="http://127.0.0.1:8100/v1/completions")
    ap.add_argument("--decode-url", default="http://127.0.0.1:8200/v1/completions")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args(argv)
    PREFILL_URL, DECODE_URL, TIMEOUT_S = args.prefill_url, args.decode_url, args.timeout

    print(f"proxy :{args.port}  prefill={PREFILL_URL}  decode={DECODE_URL}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
