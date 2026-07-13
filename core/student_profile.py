"""
学生画像模块
===========
对话式学习画像构建器 — 通过多轮自然语言对话自动抽取 8 维学生特征。
"""
from typing import List, Optional, Dict, Any
from dataclasses import MISSING, dataclass, field, fields
import json

from .llm_client import LLMClient, LLMMessage, get_client


# ============================================================
# 学生画像数据结构
# ============================================================

@dataclass
class StudentProfile:
    """8维动态学生画像"""
    student_id: str = ""
    name: str = ""
    major: str = ""                       # 专业
    grade: str = ""                       # 年级
    cognitive_style: str = "未评估"        # 认知风格: 视觉型/听觉型/动手型/阅读型
    learning_pace: str = "中等"           # 学习节奏: 快速/中等/细致
    goal_orientation: str = "综合提升"     # 目标导向: 考试/就业/兴趣/综合
    attention_span: int = 45              # 注意力持续时间 (分钟)
    preferred_format: List[str] = field(default_factory=list)  # 偏好格式: 文档/视频/代码/互动
    interests: List[str] = field(default_factory=list)         # 兴趣方向
    weakness_pattern: List[str] = field(default_factory=list)  # 易错模式
    knowledge_basis: Dict[str, float] = field(default_factory=dict)  # 知识点掌握度 {"K01": 0.8}
    completed_nodes: List[str] = field(default_factory=list)   # 已完成的知识节点
    weak_points: List[str] = field(default_factory=list)       # 薄弱知识点
    available_hours_per_week: int = 10    # 每周可用学习时间

    def to_dict(self) -> dict:
        return {
            "student_id": self.student_id,
            "name": self.name,
            "major": self.major,
            "grade": self.grade,
            "cognitive_style": self.cognitive_style,
            "learning_pace": self.learning_pace,
            "goal_orientation": self.goal_orientation,
            "attention_span": self.attention_span,
            "preferred_format": self.preferred_format,
            "interests": self.interests,
            "weakness_pattern": self.weakness_pattern,
            "knowledge_basis": self.knowledge_basis,
            "completed_nodes": self.completed_nodes,
            "weak_points": self.weak_points,
            "available_hours_per_week": self.available_hours_per_week,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StudentProfile":
        values = {}
        data = data or {}
        for profile_field in fields(cls):
            if profile_field.name in data:
                values[profile_field.name] = data[profile_field.name]
            elif profile_field.default is not MISSING:
                values[profile_field.name] = profile_field.default
            elif profile_field.default_factory is not MISSING:
                values[profile_field.name] = profile_field.default_factory()
        return cls(**values)

    def get_summary(self) -> str:
        """画像摘要"""
        return (
            f"**{self.name or '学生'}** · {self.major} {self.grade}\n"
            f"- 认知风格: {self.cognitive_style}\n"
            f"- 学习节奏: {self.learning_pace}\n"
            f"- 目标导向: {self.goal_orientation}\n"
            f"- 注意力: {self.attention_span} 分钟\n"
            f"- 偏好格式: {', '.join(self.preferred_format) or '未指定'}\n"
            f"- 兴趣: {', '.join(self.interests) or '未指定'}\n"
            f"- 薄弱模式: {', '.join(self.weakness_pattern) or '未识别'}\n"
            f"- 周学时: {self.available_hours_per_week} 小时"
        )


# ============================================================
# 对话提示词模板
# ============================================================

PROFILE_SYSTEM_PROMPT = """你是一位专业的AI教育顾问，正在通过自然对话了解一位学生的学习情况，构建个性化学习画像。

你需要收集以下 8 个维度的信息：
1. **认知风格**：视觉型(喜欢图表)/听觉型(喜欢讲解)/动手型(喜欢实践)/阅读型(喜欢文字)
2. **学习节奏**：快速推进/中等节奏/细致深入
3. **目标导向**：通过考试/就业求职/兴趣驱动/综合提升
4. **注意力特征**：单次可专注学习的分钟数
5. **偏好内容格式**：文档/视频/交互代码/思维导图/练习题
6. **兴趣方向**：对AI中哪些子领域感兴趣(如CV/NLP/RL/LLM等)
7. **易错模式**：常犯的错误类型(概念混淆/计算错误/忽略细节/理解偏差)
8. **每周可用学习时间**

对话规则：
- 采用轻松自然的聊天方式，不要像在填问卷
- 每轮对话只聚焦 1-2 个维度，不要一次性问太多
- 根据学生回答灵活追问，深挖细节
- 总共对话不超过 6 轮
- 当所有维度都收集到足够信息后，给出画像总结

请用友好的口吻回复学生。"""

STAGE_PROMPTS = {
    0: "现在开始对话。首先友好地打个招呼，然后自然地了解学生的专业、年级和大致的学习目标。",
    1: "了解学生的认知风格偏好（喜欢看图表/听讲解/动手实践/阅读文档）和平时学习的节奏。",
    2: "了解学生的兴趣方向（对AI中哪些子领域感兴趣）和注意力持续时间。",
    3: "了解学生偏好什么格式的学习内容（视频/文档/代码/互动练习等）和每周可用学习时间。",
    4: "了解学生在学习中容易犯什么类型的错误（概念混淆/计算错误/忽略细节等），以及之前的AI/编程基础。",
    5: "所有维度已基本覆盖。请给出完整的画像总结，包含对这8个维度的评估，格式要结构化。",
}


# ============================================================
# 对话式画像构建器
# ============================================================

class ProfileBuilder:
    """通过多轮对话构建学生画像"""

    def __init__(self, llm_client: LLMClient = None,
                 student_id: str = "", name: str = "",
                 major: str = "", grade: str = "",
                 rag_context: str = ""):
        self.llm = llm_client or get_client()
        self.rag_context = rag_context
        self.profile = StudentProfile(
            student_id=student_id, name=name,
            major=major, grade=grade,
        )
        self.stage = 0
        self.total_stages = 6
        self.chat_history: List[LLMMessage] = []
        self._current_stage_data: Dict[str, Any] = {}
        self._profile_complete = False

    def start(self) -> str:
        """开始第一轮对话，返回 system 的开场白"""
        self.stage = 0
        self.chat_history = [
            LLMMessage(role="system", content=PROFILE_SYSTEM_PROMPT),
            LLMMessage(role="user", content=STAGE_PROMPTS[0]),
        ]
        if self.rag_context:
            self.chat_history.append(LLMMessage(
                role="system",
                content=f"以下是用户上传知识库中与画像构建相关的资料。请仅将其作为理解学习背景和课程目标的参考，不要把资料内容误当作学生个人经历。\n\n{self.rag_context}",
            ))
        reply = self.llm.chat(self.chat_history, temperature=0.8, max_tokens=500)
        self.chat_history.append(LLMMessage(role="assistant", content=reply))
        return reply

    def respond(self, user_message: str) -> Dict[str, Any]:
        """处理学生回复，返回 AI 回应 + 状态"""
        self.chat_history.append(LLMMessage(role="user", content=user_message))

        # 每轮先从当前消息中提取画像信息
        self._extract_profile_info(user_message)

        # 判断是否进入下一阶段
        if self.stage < self.total_stages - 1:
            self.stage += 1
            stage_instruction = STAGE_PROMPTS[self.stage]
            self.chat_history.append(LLMMessage(
                role="user",
                content=f"[系统指令] {stage_instruction}\n\n请根据以上对话历史，自然地继续对话。"
            ))
        else:
            # 最后一轮：要求总结
            self.chat_history.append(LLMMessage(
                role="user",
                content="[系统指令] 现在请给出最终的画像总结，以JSON格式输出：\n"
                        "{\"cognitive_style\": \"...\", \"learning_pace\": \"...\", "
                        "\"goal_orientation\": \"...\", \"attention_span\": 数字, "
                        "\"preferred_format\": [...], \"interests\": [...], "
                        "\"weakness_pattern\": [...], \"available_hours_per_week\": 数字, "
                        "\"summary\": \"一段个性化总结\"}"
            ))

        reply = self.llm.chat(self.chat_history, temperature=0.8, max_tokens=800)
        self.chat_history.append(LLMMessage(role="assistant", content=reply))

        # 最后一轮尝试解析 JSON
        if self.stage >= self.total_stages - 1:
            parsed = self._parse_profile_json(reply)
            self._apply_parsed_data(parsed)
            self._profile_complete = True

        return {
            "bot_reply": reply,
            "stage": self.stage + 1,
            "total_stages": self.total_stages,
            "is_complete": self._profile_complete,
            "profile": self.profile.to_dict() if self._profile_complete else None,
        }

    def _extract_profile_info(self, message: str):
        """从消息中提取关键词信息作为 JSON 解析的补充"""
        # 专业识别
        majors_keywords = ["计算机", "软件工程", "人工智能", "电子", "通信", "自动化",
                           "大数据", "数学", "物理", "统计"]
        for m in majors_keywords:
            if m in message and not self.profile.major:
                self.profile.major = m
                break

        # 学习节奏
        if "快速" in message or "快点" in message or "偏快" in message:
            self.profile.learning_pace = "快速"
        elif "仔细" in message or "慢" in message or "深入" in message or "细致" in message:
            self.profile.learning_pace = "细致深入"

        # 认知风格简单识别
        if not self.profile.cognitive_style or self.profile.cognitive_style == "未评估":
            if "图" in message or "视" in message or "看" in message:
                self.profile.cognitive_style = "视觉型"
            elif "听" in message or "讲" in message:
                self.profile.cognitive_style = "听觉型"
            elif "动手" in message or "实践" in message or "代码" in message or "操作" in message:
                self.profile.cognitive_style = "动手型"
            elif "读" in message or "文档" in message or "文字" in message:
                self.profile.cognitive_style = "阅读型"

        # 兴趣提取
        interest_keywords = {
            "深度学习": ["深度学习", "神经网络", "CNN", "RNN", "Transformer"],
            "计算机视觉": ["计算机视觉", "CV", "图像", "视觉", "目标检测"],
            "自然语言处理": ["自然语言处理", "NLP", "语言", "文本", "大模型", "LLM"],
            "强化学习": ["强化学习", "RL", "决策"],
            "机器学习": ["机器学习", "ML", "算法"],
        }
        for interest, keywords in interest_keywords.items():
            if any(k in message for k in keywords):
                if interest not in self.profile.interests:
                    self.profile.interests.append(interest)

    def _parse_profile_json(self, text: str) -> dict:
        """尝试从 LLM 回复中解析 JSON 画像（多策略解析）"""
        candidates = []
        # 策略1: ```json ... ``` 代码块
        if "```json" in text:
            try:
                start = text.index("```json") + 7
                end = text.index("```", start)
                candidates.append(text[start:end].strip())
            except ValueError:
                pass
        # 策略2: ``` ... ``` 代码块
        if "```" in text:
            try:
                start = text.index("```") + 3
                end = text.index("```", start)
                candidates.append(text[start:end].strip())
            except ValueError:
                pass
        # 策略3: 直接找 { ... } 块
        if "{" in text:
            try:
                start = text.index("{")
                end = text.rindex("}") + 1
                candidates.append(text[start:end])
            except ValueError:
                pass
        # 策略4: 整段文本尝试
        candidates.append(text.strip())

        for cand in candidates:
            try:
                result = json.loads(cand)
                if isinstance(result, dict) and len(result) > 0:
                    return result
            except (json.JSONDecodeError, ValueError):
                # 尝试修复常见 JSON 问题：单引号、尾逗号
                try:
                    fixed = cand.replace("'", '"')
                    import re
                    fixed = re.sub(r',\s*}', '}', fixed)
                    fixed = re.sub(r',\s*]', ']', fixed)
                    result = json.loads(fixed)
                    if isinstance(result, dict) and len(result) > 0:
                        return result
                except (json.JSONDecodeError, ValueError):
                    continue
        return {}

    def _apply_parsed_data(self, data: dict):
        """将解析后的数据应用到画像"""
        str_fields = ["cognitive_style", "learning_pace", "goal_orientation",
                      "name", "major", "grade"]
        list_fields = ["preferred_format", "interests", "weakness_pattern"]
        int_fields = ["attention_span", "available_hours_per_week"]

        for f in str_fields:
            if data.get(f):
                setattr(self.profile, f, data[f])
        for f in list_fields:
            if data.get(f) and isinstance(data[f], list):
                setattr(self.profile, f, data[f])
        for f in int_fields:
            if data.get(f) and isinstance(data[f], (int, float)):
                setattr(self.profile, f, int(data[f]))

    def get_profile(self) -> StudentProfile:
        return self.profile
