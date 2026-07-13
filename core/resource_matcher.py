"""
资源匹配与内容生成模块
=====================
将学习路径节点匹配到多模态资源，并使用 LLM 生成个性化学习内容。
"""
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import random

from .llm_client import LLMClient, LLMMessage, get_client
from .knowledge_graph import KnowledgeNode
from .student_profile import StudentProfile


# ============================================================
# 资源数据结构
# ============================================================

@dataclass
class Resource:
    """学习资源"""
    id: str
    title: str
    type: str                # "document" | "video" | "exercise" | "code" | "mindmap" | "extended"
    node_id: str             # 关联知识点
    difficulty: int          # 1-5
    format: str              # "markdown" | "mp4" | "notebook" | "pdf" | "svg"
    url: str = ""
    content: str = ""        # 文本内容或路径
    estimated_minutes: int = 30

    def to_dict(self) -> dict:
        return {
            "id": self.id, "title": self.title, "type": self.type,
            "node_id": self.node_id, "difficulty": self.difficulty,
            "format": self.format, "url": self.url,
            "estimated_minutes": self.estimated_minutes,
        }


# ============================================================
# 内容类型模板
# ============================================================

CONTENT_TEMPLATES = {
    "document": """你是一位{style_title}的大学讲师。请为 "{topic}" 撰写一份个性化学习讲义。

**学生画像**：
- 认知风格: {cognitive_style}
- 学习节奏: {learning_pace}
- 目标导向: {goal_orientation}
- 难度偏好: {difficulty}/5

**要求**：
1. 使用 Markdown 格式
2. 包含学习目标、核心概念、详细讲解、小结
3. 根据学生认知风格调整表达方式（视觉型配文字描述图表，动手型配代码示例等）
4. 预估阅读时间: {time} 分钟
5. {extra}""",

    "exercises": """你是一位{style_title}的课程助教。请为 "{topic}" 生成一套练习题。

**学生画像**：
- 认知风格: {cognitive_style}
- 学习节奏: {learning_pace}
- 薄弱模式: {weakness_pattern}
- 难度: {difficulty}/5

**要求**：
1. 包含 3 道选择题、2 道简答题、1 道编程题
2. 每道题附带详细解析和评分标准
3. 针对性覆盖学生的薄弱环节
4. {extra}""",

    "video_script": """你是一位教育视频制作人。请为 "{topic}" 撰写一个教学视频脚本。

**受众**：{cognitive_style}型学习者，学习节奏{learning_pace}
**时长**：约{time}分钟
**难度**：{difficulty}/5

**要求**：
1. 包含开场引入、核心讲解、案例演示、总结回顾
2. 标注画面切换和动画提示
3. {extra}""",

    "mindmap": """你是一位知识架构师。请为 "{topic}" 设计一个知识点思维导图。

**学生背景**：{cognitive_style}型学习者
**难度**：{difficulty}/5

**要求**：
1. 使用 Mermaid mindmap 语法
2. 层次清晰，逻辑连贯
3. 标注重点和难点
4. {extra}""",

    "lab": """你是一位编程导师。请为 "{topic}" 设计一个代码实操案例。

**学生背景**：{cognitive_style}型学习者，{learning_pace}节奏
**难度**：{difficulty}/5

**要求**：
1. 使用 Python 和 Jupyter Notebook 风格
2. 包含背景说明、代码实现、运行结果分析、思考题
3. 注释详细，适合动手实践
4. {extra}""",

    "extended": """你是一位学术导师。请为 "{topic}" 推荐拓展阅读材料。

**学生兴趣**: {interests}

**要求**：
1. 推荐 3-5 篇相关论文/博客/教程
2. 每篇说明推荐理由和与当前知识点的关系
3. 标注难度和预估阅读时间
4. {extra}"""
}


class ResourceMatcher:
    """资源匹配器 — 为学习路径节点匹配/生成资源"""

    TYPE_ICONS = {
        "document": "📄", "exercises": "✏️", "video_script": "🎬",
        "mindmap": "🧠", "lab": "💻", "extended": "📖",
    }

    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or get_client()

    def match(self, node: KnowledgeNode, profile: StudentProfile,
              resource_types: List[str] = None) -> Dict[str, Any]:
        """为单个知识节点匹配最适合的资源类型"""
        # 根据认知风格推荐资源类型
        style_resource_map = {
            "视觉型": ["mindmap", "document", "video_script"],
            "听觉型": ["video_script", "document", "extended"],
            "动手型": ["lab", "exercises", "document"],
            "阅读型": ["document", "extended", "exercises"],
        }

        types = resource_types or style_resource_map.get(
            profile.cognitive_style, ["document", "exercises", "mindmap"])

        # 匹配难度
        matched_diff = node.difficulty
        if profile.learning_pace == "快速":
            matched_diff = min(5, matched_diff + 1)
        elif profile.learning_pace in ("细致深入", "细致"):
            matched_diff = max(1, matched_diff - 1)

        est_minutes = int(node.estimated_hours * 60)

        resources = []
        for i, rtype in enumerate(types):
            resources.append(Resource(
                id=f"{node.id}_{rtype}",
                title=f"{node.name} - {self._type_name(rtype)}",
                type=rtype,
                node_id=node.id,
                difficulty=matched_diff,
                format=self._format_for_type(rtype),
                estimated_minutes=est_minutes // len(types),
            ))

        return {
            "node_id": node.id,
            "node_name": node.name,
            "resources": [r.to_dict() for r in resources],
            "total": len(resources),
        }

    def match_path(self, node_ids: List[str],
                   kg_nodes: Dict[str, KnowledgeNode],
                   profile: StudentProfile) -> Dict[str, Any]:
        """为整个学习路径匹配资源"""
        results = []
        for nid in node_ids:
            node = kg_nodes.get(nid)
            if node:
                results.append(self.match(node, profile))
        return {
            "resources_by_node": results,
            "total": sum(r["total"] for r in results),
        }

    def _type_name(self, rtype: str) -> str:
        names = {
            "document": "课程讲义", "exercises": "练习题",
            "video_script": "视频脚本", "mindmap": "思维导图",
            "lab": "代码实操", "extended": "拓展阅读",
        }
        return names.get(rtype, rtype)

    def _format_for_type(self, rtype: str) -> str:
        formats = {
            "document": "markdown", "exercises": "markdown",
            "video_script": "markdown", "mindmap": "svg",
            "lab": "notebook", "extended": "markdown",
        }
        return formats.get(rtype, "markdown")


class ContentGenerator:
    """使用 LLM 生成个性化学习内容"""

    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or get_client()

    def generate(self, content_type: str, topic: str,
                 node_description: str, difficulty: int,
                 profile: dict = None,
                 extra: str = "",
                 rag_context: str = "") -> str:
        """生成指定类型的学习内容"""
        profile = profile or {}
        template = CONTENT_TEMPLATES.get(content_type, CONTENT_TEMPLATES["document"])

        cognitive = profile.get("cognitive_style", "视觉型")
        style_titles = {
            "视觉型": "擅长用图表和可视化讲解", "听觉型": "擅长用生动语言讲解",
            "动手型": "擅长通过实践项目引导", "阅读型": "擅长用结构化文档讲解",
        }
        style_title = style_titles.get(cognitive, "专业")

        est_time = {
            "document": 15, "exercises": 20, "video_script": 8,
            "mindmap": 10, "lab": 30, "extended": 15,
        }.get(content_type, 15)

        prompt = template.format(
            style_title=style_title,
            topic=topic,
            cognitive_style=cognitive,
            learning_pace=profile.get("learning_pace", "中等"),
            goal_orientation=profile.get("goal_orientation", "综合提升"),
            weakness_pattern=", ".join(profile.get("weakness_pattern", ["概念理解"])),
            interests=", ".join(profile.get("interests", ["人工智能"])),
            difficulty=difficulty,
            time=est_time,
            extra=extra or "无额外要求",
        )
        if rag_context:
            prompt += (
                "\n\n---\n"
                "【知识库参考资料】\n"
                "请优先依据以下资料组织内容；若资料与题目不完全相关，请明确说明并只使用相关部分。\n"
                f"{rag_context}\n"
                "---"
            )

        messages = [LLMMessage(role="user", content=prompt)]
        return self.llm.chat(messages, temperature=0.7, max_tokens=3000)
