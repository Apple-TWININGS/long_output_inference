"""
pytest 根配置：把仓库根目录放进 sys.path。

这样测试可以直接 `from loi.scheduler.simulator import run`，
不必再依赖"用 importlib 把数字前缀目录当包导入"那套技巧。

（重构前各层目录名以数字开头，如 `01_batch_scheduler`，不是合法的 Python
标识符——`import 01_batch_scheduler` 是语法错误，pytest 默认的 prepend 导入
模式还会尝试把它们的 `__init__.py` 当顶层模块导入而直接 ImportError，
只能靠 `--import-mode=importlib` 绕开。现在是正常的包结构。）
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
