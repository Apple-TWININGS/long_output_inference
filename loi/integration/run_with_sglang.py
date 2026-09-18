"""
run_with_sglang.py — 对接 SGLang 的长输出生成示例。

SGLang 的 RadixAttention 适合前缀复用；本示例展示用 SGLang 的
`sgl.gen` 控制流实现"先大纲、再分段续写"的长任务流。
"""

import sys, os
# 本文件位于 loi/integration/，上溯 3 层才是仓库根（供直接运行 python <path> 时用）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))


def generate_long(prompt: str, model: str = "meta-llama/Llama-3-8B-Instruct"):
    try:
        import sglang as sgl
    except ImportError:
        print("[mock] sglang 未安装，返回模拟结果")
        return {"text": "[mock novel text]"}

    @sgl.function
    def novel(s, prompt):
        s += sgl.system("你是一位擅长长篇科幻创作的作家。")
        s += sgl.user(prompt)
        # 先生成大纲
        s += sgl.assistant(sgl.gen("outline", max_tokens=512, temperature=0.7))
        # 再基于大纲续写正文
        s += sgl.user("请根据以上大纲，扩写成一篇完整小说。")
        s += sgl.assistant(sgl.gen("novel", max_tokens=8192, temperature=0.8))

    s = sgl.Runtime(model=model)
    state = novel.run(prompt=prompt, runtime=s)
    return {"outline": state["outline"], "text": state["novel"]}


if __name__ == "__main__":
    res = generate_long("写一篇关于深海探索的科幻短篇小说")
    print(res)
