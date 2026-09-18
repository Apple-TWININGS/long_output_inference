"""
run_with_vllm.py — 对接 vLLM 的长输出生成示例。

展示如何把本仓库的"长输出感知"组件（调度提示、KV 预算、质量监控）
与 vLLM 的 LLM 接口结合。实际部署时，调度层逻辑应放到 vLLM 的
Scheduler 扩展中；本文件给出端到端的调用骨架。
"""

import sys, os, importlib
# 本文件位于 loi/integration/，上溯 3 层才是仓库根（供直接运行 python <path> 时用）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

tfm = importlib.import_module("loi.taskflow.outline_generator")
qm_mod = importlib.import_module("loi.taskflow.quality_monitor")
be_mod = importlib.import_module("loi.kv.budget_enforcer")
OutlineGenerator = tfm.OutlineGenerator
QualityMonitor = qm_mod.QualityMonitor
BudgetEnforcer = be_mod.BudgetEnforcer
Budget = be_mod.Budget


def generate_long(prompt: str, model: str = "meta-llama/Llama-3-8B-Instruct",
                  max_tokens: int = 8192):
    # 1. 大纲生成（短推理）
    og = OutlineGenerator()
    outline = og.generate_outline(prompt, n_chapters=5)
    plan = outline.to_plan()

    # 2. 初始化 vLLM（示例；实际需 pip install vllm）
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        # 未安装 vllm 时也要把质量监控 / KV 预算这两步走完，
        # 否则 mock 分支打印 quality: None，看起来像功能没接上。
        print("[mock] vllm 未安装，返回模拟结果")
        text = "[mock novel text]"
        return _post_process(plan, text, max_tokens, finish_reason="length")

    llm = LLM(model=model, max_model_len=max_tokens + 2048)
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.8, top_p=0.95)

    # 3. 按章节计划分段续写（简化：一次生成长文本）
    outputs = llm.generate([prompt], sp)
    text = outputs[0].outputs[0].text

    return _post_process(plan, text, max_tokens, finish_reason="stop")


def _post_process(plan: str, text: str, max_tokens: int, finish_reason: str) -> dict:
    """4. 质量监控 + 5. KV 预算执行（mock 与真实分支共用，保证行为一致）。"""
    qm = QualityMonitor()
    report = qm.check(text)
    if report.degraded:
        print(f"[warn] 质量退化: {report.reason}")

    be = BudgetEnforcer(Budget(max_tokens=max_tokens))
    action = be.evaluate(used_tokens=len(text) // 2)   # 近似 token 数
    print(f"[kv] 预算动作: {action.value}（水位 {be.ratio(len(text) // 2):.1%}）")

    return {"outline": plan, "text": text, "finish_reason": finish_reason,
            "quality": report, "kv_action": action.value}


if __name__ == "__main__":
    res = generate_long("写一篇关于深海探索的科幻短篇小说")
    print("outline:", res.get("outline"))
    print("quality:", res.get("quality"))
    print("kv_action:", res.get("kv_action"))
