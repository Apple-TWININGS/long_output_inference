"""
outline_generator.py — 先生成大纲（短推理），再分段续写。

核心理念：超长生成不是一次推理，而是一段需要被管理的"长任务流"。
先把 8K 小说拆成可管理的章节大纲（短推理，~500 tokens），再逐段续写，
既降低单次生成的 KV 压力，也便于在段落边界做质量监控与 checkpoint。
"""

import json
from dataclasses import dataclass, field
from typing import List


@dataclass
class Chapter:
    title: str
    outline: str
    target_tokens: int = 1500


@dataclass
class Outline:
    title: str
    chapters: List[Chapter] = field(default_factory=list)

    def to_plan(self) -> str:
        return json.dumps([{"title": c.title, "target": c.target_tokens}
                           for c in self.chapters], ensure_ascii=False)


class OutlineGenerator:
    """
    给定主题/提示，生成结构化大纲。generate_outline 为接口占位，
    实际可对接 LLM（短 max_tokens）。plan_chapters 将大纲展开为章节计划。
    """

    def generate_outline(self, prompt: str, n_chapters: int = 5) -> Outline:
        # 占位实现：按主题生成固定结构大纲；实际部署替换为 LLM 调用
        title = prompt.strip().splitlines()[0][:40]
        outline = Outline(title=title)
        for i in range(1, n_chapters + 1):
            outline.chapters.append(Chapter(
                title=f"第{i}章",
                outline=f"围绕「{title}」展开第{i}章情节",
                target_tokens=1500,
            ))
        return outline

    def plan_chapters(self, outline: Outline) -> List[dict]:
        return [{"title": c.title, "target": c.target_tokens} for c in outline.chapters]
