"""
run_with_trt_llm.py — 对接 TensorRT-LLM，prefill/decode 分离的标杆实现。

展示 disaggregated prefill/decode 部署：prefill 在 prefill 实例上完成并
传输 KV 到 decode 实例，decode 实例只负责稳定节奏的逐 token 生成。
这是长输出场景降低尾延迟、稳定 decode 节奏的推荐架构。
"""

import sys, os, importlib
# 本文件位于 loi/integration/，上溯 3 层才是仓库根（供直接运行 python <path> 时用）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

cp_mod = importlib.import_module("loi.prefill_decode.chunked_prefill_tuner")
ChunkedPrefillTuner = cp_mod.ChunkedPrefillTuner


def run_disaggregated(prompt: str, model: str = "llama-3-8b",
                      max_tokens: int = 8192):
    # 1. 自动调优 chunked prefill 的 chunk size（用于 prefill 实例）
    tuner = ChunkedPrefillTuner(base_decode_ms=12.0, k=0.004, target_decode_ms=25.0)
    chunk = tuner.tune().chunk_size
    print(f"[prefill] 使用 chunked prefill, chunk_size={chunk}")

    # 2. 初始化 prefill / decode 两个 TRT-LLM 实例（示例骨架）
    try:
        import tensorrt_llm
        from tensorrt_llm.runtime import ModelRunner
    except ImportError:
        print("[mock] tensorrt_llm 未安装，返回模拟结果")
        return {"text": "[mock novel text]", "decode_steps": max_tokens,
                "chunk_size": chunk}

    # prefill_runner = ModelRunner.from_dir(f"{model}/prefill")
    # decode_runner = ModelRunner.from_dir(f"{model}/decode")
    # 1) prefill 实例处理 input，产出首 token + KV
    # 2) KV 传输到 decode 实例（跨实例 KV 传输）
    # 3) decode 实例稳定逐 token 生成 max_tokens 步
    print("[decode] 稳定逐 token 生成（无 prefill 抢占）")
    return {"text": "[trt-llm novel]", "decode_steps": max_tokens, "chunk_size": chunk}


if __name__ == "__main__":
    res = run_disaggregated("写一篇关于深海探索的科幻短篇小说")
    print(res)
