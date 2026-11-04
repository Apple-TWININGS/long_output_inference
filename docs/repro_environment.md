# Reproducing the engine environment

Everything measured in `docs/PAPER.md` came from **one specific software combination** on
A800-class hardware. This file records that combination, why it is the one that works, and the
failure signatures of the alternatives — because the combination took several attempts to find and
every wrong turn fails in a way that looks like a code bug rather than a version mismatch.

Target reader: someone (or future-you) renting a fresh GPU container and wanting the engine
measurements to run on the first try.

---

## 1. Hardware baseline actually used

| Item | Value |
|:---|:---|
| GPUs | 2 × **NVIDIA A800 80 GB PCIe** (81920 MiB each), SM80, driver 590.48.01 |
| GPU interconnect | PCIe switch (`nvidia-smi topo -m` → `PXB`); **NVLink inactive on both cards** |
| CPU / RAM | 112 cores / ~991 GB |
| Disks | system `overlay` 30 GB; data disk `/dev/md127` 50 GB at `/root/autodl-tmp` |
| Base image python | 3.12.3 (conda at `/root/miniconda3`) |

The engine measurements need **one** GPU; the P/D-split and TP comparisons need **two on the same
host**. Disk: allow ~20 GB free on the data disk (venv ≈ 3 GB, Qwen2.5-1.5B ≈ 3 GB, Qwen2.5-7B ≈ 15 GB).

## 2. The combination that works

```
vLLM        0.10.2
torch       2.8.0+cu128      ← reused from the conda base image, NOT reinstalled
transformers 4.57.1          ← must be pinned in the venv; the base ships 5.x
Python      3.12.3
```

`vLLM 0.10.2` is chosen because it is the newest release line that matches the base image's
`torch 2.8.0` **and** still supports SM80. Matching torch matters twice: it keeps the CUDA 12.8
wheels consistent, and it lets `pip` skip an 865 MB torch download (§3).

## 3. Installing

The trick is a venv that **inherits** the base image's torch:

```bash
# 1) venv that reuses the base python's site-packages (torch, numpy, ... come for free)
/root/miniconda3/bin/python -m venv --system-site-packages /root/autodl-tmp/vllm2
V=/root/autodl-tmp/vllm2/bin/python

# 2) vLLM itself (mainland-CN mirror; the official index is usually unreachable there)
$V -m pip install -U pip -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
$V -m pip install "vllm==0.10.2" -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com

# 3) CRITICAL: pin transformers to 4.x inside the venv (see pitfall A)
$V -m pip install "transformers==4.57.1" -i http://mirrors.aliyun.com/pypi/simple --trusted-host mirrors.aliyun.com
```

Verify before running anything else:

```bash
$V - <<'PY'
import vllm, torch, transformers
print(vllm.__version__, torch.__version__, transformers.__version__,
      torch.cuda.is_available(), torch.cuda.device_count())
PY
# expected: 0.10.2 2.8.0+cu128 4.57.1 True 1   (or ... True 2)
```

Models (HF mirror required, §pitfall E):

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME=/root/autodl-tmp/hf
python - <<'PY'
from huggingface_hub import snapshot_download
for repo, local in (("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B-Instruct"),
                    ("Qwen/Qwen2.5-7B-Instruct",   "Qwen2.5-7B-Instruct")):
    snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt"],
                      local_dir=f"/root/autodl-tmp/models/{local}")
PY
```

## 4. Failure signatures — what each mistake looks like

Each entry is a real failure observed while building this, with the string to grep for.

**A. transformers 5.x breaks vLLM's tokenizer wrapper**

```
AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
```
The venv inherits a 5.x `transformers` from the base image and `pip` considers `>=4.55` satisfied,
so it never downgrades. Fix: `pip install "transformers==4.57.1"` **into the venv** (it shadows the
inherited copy).

**B. Running vLLM from a directory that shadows a stdlib module**

```
AttributeError: module 'inspect' has no attribute 'signature'
```
vLLM's model-architecture inspection runs in a subprocess with the **current directory** on
`sys.path`. A helper file named `inspect.py` (or `types.py`, …) in the cwd silently breaks it. Fix:
start `vllm serve` from a clean directory; do not leave ad-hoc scripts in it.

**C. Two half-servers sharing one torch-compile cache**

```
FileNotFoundError: .../torch_compile_cache/<hash>/rank_0_0/.../.<pid>.tmp -> ...
```
Prefill and decode instances launched from the same container race on Inductor artifact renames.
This only surfaces with larger models (more artifacts). Fix — give each instance its own cache root:

```bash
VLLM_CACHE_ROOT=/root/.cache/vllm_p CUDA_VISIBLE_DEVICES=0 vllm serve ...
VLLM_CACHE_ROOT=/root/.cache/vllm_d CUDA_VISIBLE_DEVICES=1 vllm serve ...
```

**D. `P2pNcclConnector` cannot co-locate two ranks on one host**

```
KeyError: 'http_port'                       # first attempt: extra config incomplete
RuntimeError: ... kv_role ...
zmq.error.ZMQError: Address already in use (addr='tcp://<container-ip>:14579')
```
Each engine **binds** `kv_port + rank_offset`, both ranks get offset 0, and the connector exposes no
extra-config key to move that port (`get_from_extra_config` accepts only `proxy_ip`, `proxy_port`,
`mem_pool_size_gb`, `send_type`, `nccl_num_channels`). Its documented examples assume one rank per
node. Fix used here: build the split on **`SharedStorageConnector` over `/dev/shm`** and drive it
with `loi/prefill_decode/experiments/disagg_proxy.py` (no sockets, no discovery):

```bash
--kv-transfer-config '{"kv_connector":"SharedStorageConnector","kv_role":"kv_producer",
                       "shared_storage_path":"/dev/shm/kv_shared"}'   # prefill
--kv-transfer-config '{"kv_connector":"SharedStorageConnector","kv_role":"kv_consumer",
                       "shared_storage_path":"/dev/shm/kv_shared"}'   # decode
```

**E. Hugging Face is unreachable; the Xet backend 401s through mirrors**

```
ProxyError / SSLError on huggingface.co
401 Unauthorized from cas-bridge.xethub.hf.co
```
Fix: `HF_ENDPOINT=https://hf-mirror.com` **and** `HF_HUB_DISABLE_XET=1`.

**F. A stale GPU allocation makes vLLM refuse to start**

```
AssertionError: Error in memory profiling. Initial free memory 74.35 GiB, current free memory
76.88 GiB. This happens when other processes sharing the same container release GPU memory ...
```
Somebody else's (or your own killed) process was releasing memory during profiling. The symptom is
intermittent and looks like a bug. Check first:

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```
A leftover allocation with **no** visible process usually means an orphan; `pkill -f 'vllm[ ]serve'`
and confirm both cards report `0 MiB` before retrying. This also silently corrupts benchmark numbers
if you skip it — one TP=2 measurement produced a 41% run-to-run spread purely from a co-tenant.

**G. vLLM 0.29 + CUDA 13 does not work on SM80** *(the reason this document exists)*

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
# root cause: vllm/v1/worker/gpu_model_runner.py ... compile_or_warm_up_model
```
vLLM 0.29 / torch 2.13 / CUDA 13 fails on Ampere at warm-up. Do not chase it; use the 0.9–0.10 line,
which still targets SM80.

**H. Chunked-prefill disaggregation is unavailable for 7B on 0.10.2**

With CUDA graphs:
```
RuntimeError: shape mismatch: value tensor of shape [2, 464, 256] cannot be broadcast to
indexing result of shape [2, 464, 512]
```
(256 = 2 KV heads × 128, 512 = 4 × 128 — the connector slices for the 1.5B head count.) With
`--enforce-eager` it becomes a different failure:
```
IndexError: index out of range in self    # gpu_model_runner._prepare_inputs
```
Two different failures in two modes ⇒ tooling defect, not configuration. The 7B P/D split is
therefore **not measurable** on this stack; the 7B TP=2 and colocated arms run fine.

## 5. Running the measurements

All scripts take `--out` and write JSON; all expect a server already running
(`vllm serve <model> --served-model-name qwen --max-model-len 12288 --max-num-seqs 6`).

```bash
V=/root/autodl-tmp/vllm2/bin/python

# scheduling: FCFS vs priority on the burst workload (§5.2)
$V loi/scheduler/benchmarks/compare_engine_scheduling.py \
   --port 8100 --label fcfs --priority none --out out/fcfs.json
$V loi/scheduler/benchmarks/compare_engine_scheduling.py \
   --port 8100 --label priority --priority by-length --out out/priority.json
#   (server must be started with --scheduling-policy priority for the second run)

# decode step vs batch, inside the engine (§3.2 batch caveat)
$V loi/prefill_decode/experiments/measure_decode_step_vs_batch.py \
   --port 8100 --batch 1 6 8 16 32 --out out/decode_vs_batch.json

# hardware calibration with random weights (§5.4)
$V loi/prefill_decode/experiments/profile_real_gpu.py --out docs/results/gpu_profile.json

# intra-host KV transfer (§5.3)
$V loi/prefill_decode/experiments/measure_p2p_kv_transfer.py --sweep --out out/p2p.json
```

For the same-host P/D split, launch both half-servers with `SharedStorageConnector` (pitfall D),
start `disagg_proxy.py --port 8300 --prefill-url ...:8100/... --decode-url ...:8200/...`, and point
`compare_engine_scheduling.py --port 8300` at the proxy.

**Timing hygiene.** Discard one warm-up run per arm: the first run after a cold start pays
torch.compile and CUDA-graph capture (TP=2 needed minutes, not seconds), and the split's first run
pays the tmpfs handoff warm-up. Every table in the paper with n > 2 discards a warm-up.

**Session hygiene.** Absolute seconds drift between GPU allocations (the 1.5B colocated baseline
moved 76.18 s → 80.80 s across one reallocation). Compare arms **within one session**, and say so
when quoting numbers.

## 6. What this document does *not* cover

- **NVLink**: these are A800 **PCIe** parts; `nvidia-smi nvlink -s` reports all links inactive. NVLink
  figures in the paper are datasheet arithmetic, labelled as such.
- **InfiniBand/RoCE**: container IPs are not routable across hosts, so cross-node measurements go
  through the provider's public SSH gateway. See `loi/prefill_decode/experiments/crossnode_latency.py`.
- **Multi-node disaggregation**, tensor/pipeline parallelism beyond `--tensor-parallel-size 2`, and
  any quantization path.
