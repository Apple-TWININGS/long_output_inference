"""
loi.reporting.py — 实验输出排版工具（中文宽度对齐）。

中文字符在终端占 2 列，直接用 `str.ljust()` 排出来的表格必然是歪的
（本仓库原先的实验输出就是这样）。这里按 East Asian Width 计算真实宽度，
让表格在各平台终端里都能对齐，输出的数字也可以直接抄进 README。

同时提供 `to_markdown_table()`：实验数值直接生成对齐的 Markdown 表格，
避免"文档里的数字和实验跑出来的数字对不上"。
"""

from __future__ import annotations

import unicodedata
from typing import Iterable, Sequence


def char_width(ch: str) -> int:
    """单字符显示宽度：全角/宽字符算 2，其余算 1。"""
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def disp_width(text: str) -> int:
    return sum(char_width(c) for c in text)


def pad(text: str, width: int, align: str = "left") -> str:
    """按显示宽度补齐（不是按字符数）。"""
    text = str(text)
    space = max(0, width - disp_width(text))
    if align == "right":
        return " " * space + text
    if align == "center":
        left = space // 2
        return " " * left + text + " " * (space - left)
    return text + " " * space


def table(headers: Sequence[str], rows: Iterable[Sequence[object]],
          aligns: Sequence[str] | None = None, sep: str = "  ") -> str:
    """生成显示宽度对齐的纯文本表格。"""
    rows = [[str(c) for c in r] for r in rows]
    if aligns is None:
        aligns = ["left"] + ["right"] * (len(headers) - 1)
    widths = [disp_width(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], disp_width(c))
    out = [sep.join(pad(h, widths[i], "left") for i, h in enumerate(headers))]
    out.append(sep.join("-" * w for w in widths))
    for r in rows:
        out.append(sep.join(pad(c, widths[i], aligns[i]) for i, c in enumerate(r)))
    return "\n".join(out)


def to_markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]],
                      aligns: Sequence[str] | None = None) -> str:
    """生成 Markdown 表格，可直接粘进 README / docs。"""
    rows = [[str(c) for c in r] for r in rows]
    if aligns is None:
        aligns = ["left"] + ["right"] * (len(headers) - 1)
    marker = {"left": ":---", "right": "---:", "center": ":---:"}
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(marker[a] for a in aligns) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


__all__ = ["char_width", "disp_width", "pad", "table", "to_markdown_table"]
