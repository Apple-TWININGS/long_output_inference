"""
fixes/force_flash_attn_patch.py — 强制使用 FlashAttention 的补丁（示例）。

在生产环境，若框架因某原因未自动选择 flash_attn，可通过设置环境变量
或 monkey-patch 注意力分发函数强制走 flash 路径。本文件为参考实现。
"""

import os


def apply(force_varlen: bool = False):
    """
    设置环境变量，引导下游框架（vLLM/SGLang/transformers）使用 flash attention。
    返回被设置的环境变量字典（便于日志/回滚）。
    """
    patch = {
        "USE_FLASH_ATTN": "1",
        "ATTN_BACKEND": "flash_attn_varlen" if force_varlen else "flash_attn",
    }
    os.environ.update(patch)
    return patch
