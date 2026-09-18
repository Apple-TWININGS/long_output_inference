"""
tests/test_integration.py — 端到端 pipeline 与框架对接骨架的回归测试。

覆盖的历史缺陷：
  - BudgetAction（Enum）与字符串比较 → 提前截断的死代码
  - hash() 生成 kv_ref → 结果不可复现
  - checkpoint 永远不触发（字符数当 token 数 + 要求整除）
  - 三级 KV 缓存在端到端里从未被写入，cache_stats 恒为 0
"""

from __future__ import annotations

import importlib
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

e2e = importlib.import_module("06_integration_examples.end_to_end_novel_generation")
vllm_skel = importlib.import_module("06_integration_examples.run_with_vllm")
sgl_skel = importlib.import_module("06_integration_examples.run_with_sglang")
trt_skel = importlib.import_module("06_integration_examples.run_with_trt_llm")

PROMPT = "写一篇关于深海探索的科幻短篇小说"


def test_pipeline_runs_all_chapters():
    pipe = e2e.NovelPipeline(max_tokens=8192)
    res = pipe.generate(PROMPT)
    # 5 章 × 1500 tokens ≈ 7500 tokens，不应在第 1 章就被误判退化截断
    assert res["tokens"] > 7000, f"pipeline 过早截断，只生成了 {res['tokens']} tokens"
    assert res["quality"]["degraded"] is False
    assert "第5章" in res["outline"]
    print("[PASS] test_pipeline_runs_all_chapters", res["tokens"], "tokens")


def test_pipeline_produces_checkpoints_and_kv_activity():
    res = e2e.NovelPipeline(max_tokens=8192).generate(PROMPT)
    assert res["checkpoints"] >= 5, f"checkpoint 未按预期触发: {res['checkpoints']}"
    assert res["checkpoint_steps"] == sorted(res["checkpoint_steps"])
    # 7500 tokens ≈ 7 个 1024-token block；GPU 只给 512MiB（4 块）→ 必然发生迁移
    assert res["migrated_blocks"] > 0, "三级缓存没有被真正使用"
    assert res["cache_stats"]["gpu_used_mb"] > 0
    assert res["revived_blocks"] > 0, "回访没有取回任何块"
    assert res["cache_stats"]["hit_rate"] == 1.0
    # 长上下文应触发 varlen 切换
    assert res["kernel_choices"].get("flash_attn_varlen", 0) >= 1
    # 水位线在最后一章越过 85% → 至少一次 swap，但不该 abort
    assert res["kv_budget_actions"]["swap"] == 1
    assert res["kv_budget_actions"]["abort"] == 0
    print("[PASS] test_pipeline_produces_checkpoints_and_kv_activity",
          res["checkpoints"], res["migrated_blocks"], res["cache_stats"]["hits"])


def test_pipeline_is_reproducible():
    """同样输入必须给出同样的 kv_ref / 文本（原实现用 hash() → 每次不同）。"""
    a = e2e.NovelPipeline(max_tokens=8192).generate(PROMPT)
    b = e2e.NovelPipeline(max_tokens=8192).generate(PROMPT)
    assert a["text"] == b["text"]
    assert a["cache_stats"] == b["cache_stats"]
    assert e2e.stable_ref("abc") == e2e.stable_ref("abc")
    print("[PASS] test_pipeline_is_reproducible")


def test_estimate_tokens_convention():
    assert e2e.estimate_tokens("a" * 2048) == 1024
    assert e2e.estimate_tokens("") == 0
    print("[PASS] test_estimate_tokens_convention")


def test_budget_abort_path_truncates():
    """预算过小 → 必须真的走到 abort 分支截断（原实现是 Enum==str 的死代码）。"""
    pipe = e2e.NovelPipeline(max_tokens=8192)
    pipe.budget.max_tokens = 2000          # 人为压小预算
    res = pipe.generate(PROMPT)
    assert res["kv_budget_actions"]["abort"] >= 1, "abort 分支没有生效"
    assert res["tokens"] < 7000
    print("[PASS] test_budget_abort_path_truncates", res["tokens"], "tokens")


def test_framework_skeletons_return_mock_without_deps():
    """三个对接骨架在未安装 vLLM/SGLang/TRT-LLM 时必须给出结构完整的 mock 结果。"""
    r = vllm_skel.generate_long(PROMPT)
    assert r["outline"].startswith("[") and r["finish_reason"] == "length"
    # mock 分支也要走完质量监控与 KV 预算，不能返回 None
    assert r["quality"] is not None and r["kv_action"] in ("allow", "swap", "abort")
    r2 = sgl_skel.generate_long(PROMPT)
    assert r2["text"]
    r3 = trt_skel.run_disaggregated(PROMPT)
    assert r3["decode_steps"] == 8192 and r3["chunk_size"] > 0
    print("[PASS] test_framework_skeletons_return_mock_without_deps")


if __name__ == "__main__":
    test_pipeline_runs_all_chapters()
    test_pipeline_produces_checkpoints_and_kv_activity()
    test_pipeline_is_reproducible()
    test_estimate_tokens_convention()
    test_budget_abort_path_truncates()
    test_framework_skeletons_return_mock_without_deps()
