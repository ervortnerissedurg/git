"""
学习路径规划器
============
基于知识图谱 + 学生画像，使用拓扑排序 + 加权评分生成个性化学习路径。
"""
from typing import List, Optional, Dict, Set, Tuple
from dataclasses import dataclass, field
from collections import deque

from .llm_client import LLMClient, LLMMessage, get_client
from .knowledge_graph import KnowledgeGraph, KnowledgeNode
from .student_profile import StudentProfile


@dataclass
class PathStep:
    """学习路径中的一个步骤"""
    step: int                          # 步骤序号
    node_id: str                       # 知识节点 ID
    name: str                          # 知识点名称
    category: str                      # 分类
    difficulty: int                    # 难度 1-5
    estimated_hours: float             # 预估时间
    score: int                         # 综合评分 (越高越优先)
    stage: str                         # 学习阶段: "基础" | "核心" | "进阶" | "应用"
    reasons: List[str] = field(default_factory=list)  # 推荐理由

    def to_dict(self) -> dict:
        return {
            "step": self.step, "node_id": self.node_id, "name": self.name,
            "category": self.category, "difficulty": self.difficulty,
            "estimated_hours": self.estimated_hours, "score": self.score,
            "stage": self.stage, "reasons": self.reasons,
        }


@dataclass
class PathPlan:
    """完整学习路径方案"""
    steps: List[PathStep]
    total_hours: float
    total_steps: int
    stage_breakdown: Dict[str, int]     # 阶段 → 步骤数
    student_profile: StudentProfile
    llm_review: Optional[dict] = None   # LLM 审核意见

    def to_dict(self) -> dict:
        return {
            "learning_path": {
                "steps": [s.to_dict() for s in self.steps],
                "total_hours": round(self.total_hours, 1),
                "total_steps": self.total_steps,
                "stage_breakdown": self.stage_breakdown,
            },
            "llm_review": self.llm_review,
        }


class PathPlanner:
    """学习路径规划器"""

    # 认知风格 → 推荐的资源 + 难度调整
    COGNITIVE_STYLE_MODIFIERS = {
        "视觉型": {"difficulty_bonus": -0.5, "prefer_theory": False},
        "听觉型": {"difficulty_bonus": 0, "prefer_theory": True},
        "动手型": {"difficulty_bonus": 0.5, "prefer_theory": False},
        "阅读型": {"difficulty_bonus": -0.5, "prefer_theory": True},
    }

    # 学习节奏 → 推荐路径节点数
    PACE_NODE_LIMITS = {
        "快速": 10,
        "快速推进": 10,
        "中等": 6,
        "中等节奏": 6,
        "细致深入": 4,
        "细致": 4,
    }

    # 目标导向 → 分类权重
    GOAL_CATEGORY_WEIGHTS = {
        "考试": {"基础": 1.5, "核心": 1.2, "应用": 0.8, "进阶": 0.5},
        "就业": {"基础": 0.8, "核心": 1.2, "应用": 1.5, "进阶": 1.0},
        "兴趣": {"基础": 0.6, "核心": 0.9, "应用": 1.2, "进阶": 1.5},
        "综合提升": {"基础": 1.0, "核心": 1.0, "应用": 1.0, "进阶": 1.0},
    }

    def __init__(self, kg: KnowledgeGraph, llm_client: LLMClient = None):
        self.kg = kg
        self.llm = llm_client or get_client()

    # ========== 路径生成 ==========

    def plan(self, profile: StudentProfile,
             completed_nodes: Set[str] = None,
             use_llm_review: bool = True) -> PathPlan:
        """生成个性化学习路径

        Args:
            profile: 学生画像
            completed_nodes: 已完成的知识节点
            use_llm_review: 是否使用 LLM 审核（流式场景下建议关闭避免阻塞）
        """
        completed = completed_nodes or set(profile.completed_nodes or [])
        topo_order = self.kg.topological_sort()

        # 获取修饰符
        style_mod = self.COGNITIVE_STYLE_MODIFIERS.get(
            profile.cognitive_style, {"difficulty_bonus": 0, "prefer_theory": False})
        pace_limit = self.PACE_NODE_LIMITS.get(profile.learning_pace, 6)
        goal_weights = self.GOAL_CATEGORY_WEIGHTS.get(
            profile.goal_orientation,
            self.GOAL_CATEGORY_WEIGHTS["综合提升"])

        # 对每个未完成节点评分
        scored = []
        for nid in topo_order:
            if nid in completed:
                continue
            node = self.kg.get_node(nid)
            if not node:
                continue

            score = self._score_node(
                node=node,
                profile=profile,
                style_mod=style_mod,
                goal_weights=goal_weights,
                completed=completed,
            )
            scored.append((node, score))

        # 按评分排序，取 top-n
        availability = self._get_available_order(scored, completed)
        total_limit = min(len(availability), pace_limit, 20)  # 最多 20 步，且受学习节奏约束
        chosen = availability[:total_limit]

        # 构建步骤
        steps = []
        stage_counts: Dict[str, int] = {}
        for i, (node, score) in enumerate(chosen, 1):
            reasons = self._generate_reasons(node, score, profile, style_mod, goal_weights)
            stage = self._classify_stage(node, profile)

            steps.append(PathStep(
                step=i, node_id=node.id, name=node.name,
                category=node.category, difficulty=node.difficulty,
                estimated_hours=node.estimated_hours, score=score,
                stage=stage, reasons=reasons,
            ))
            stage_counts[stage] = stage_counts.get(stage, 0) + 1

        total_hours = sum(s.estimated_hours for s in steps)
        plan = PathPlan(
            steps=steps, total_hours=total_hours,
            total_steps=len(steps), stage_breakdown=stage_counts,
            student_profile=profile,
        )

        # LLM 审核（仅在非流式场景下使用，避免阻塞事件循环）
        if use_llm_review:
            try:
                plan.llm_review = self._llm_review(plan)
            except Exception:
                plan.llm_review = None

        return plan

    # ========== 评分算法 ==========

    def _score_node(
        self, node: KnowledgeNode, profile: StudentProfile,
        style_mod: dict, goal_weights: dict, completed: Set[str],
    ) -> int:
        """综合评分：难度适配(30) + 分类权重(30) + 依赖完成度(20) + 兴趣匹配(20) = 满分100"""
        score = 0

        # 1. 难度适配 (0-30)
        ideal_diff = profile.attention_span // 15  # 注意力越久越能接受高难度
        ideal_diff = max(1, min(5, ideal_diff + style_mod["difficulty_bonus"]))
        diff_gap = abs(node.difficulty - ideal_diff)
        score += max(0, 30 - diff_gap * 8)

        # 2. 分类权重 (0-30)
        cat_weight = goal_weights.get(node.category, 1.0)
        score += int(20 * cat_weight)

        # 3. 依赖完成度 (0-20)
        prereqs_done = [pid for pid in node.prerequisites if pid in completed]
        if node.prerequisites:
            score += int(20 * len(prereqs_done) / len(node.prerequisites))
        else:
            score += 20

        # 4. 兴趣匹配 (0-20)
        if profile.interests and node.keywords:
            matches = sum(1 for kw in node.keywords
                          if any(interest.lower() in kw.lower()
                                 for interest in profile.interests))
            score += min(20, matches * 10)

        # 薄弱点惩罚
        if node.id in (profile.weak_points or []):
            score = max(0, score - 15)

        return score

    def _get_available_order(self, scored_nodes: List[Tuple[KnowledgeNode, int]],
                              completed: Set[str]) -> List[Tuple[KnowledgeNode, int]]:
        """按依赖可用 + 评分排序"""
        # 先按前置依赖满足度排，再按评分排
        result = []
        remaining = scored_nodes.copy()
        comp = set(completed)

        while remaining:
            available = []
            for node, score in remaining:
                if all(pid in comp for pid in node.prerequisites):
                    available.append((node, score))
            if not available:
                # 没有完全满足前置的，放最宽
                break
            available.sort(key=lambda x: -x[1])  # 按评分降序
            chosen = available[0]
            result.append(chosen)
            comp.add(chosen[0].id)
            remaining = [(n, s) for n, s in remaining if n.id != chosen[0].id]

        return result

    def _classify_stage(self, node: KnowledgeNode, profile: StudentProfile) -> str:
        """归类学习阶段"""
        cat = node.category
        return {
            "基础": "基础构建",
            "核心": "核心能力",
            "应用": "实战应用",
            "进阶": "前沿探索",
        }.get(cat, cat)

    def _generate_reasons(self, node: KnowledgeNode, score: int,
                          profile: StudentProfile, style_mod: dict,
                          goal_weights: dict) -> List[str]:
        """生成推荐理由"""
        reasons = []
        if node.category == "基础" and not node.prerequisites:
            reasons.append("入门基础，适合先行掌握")
        if score >= 85:
            reasons.append(f"高度匹配你的{profile.cognitive_style}学习风格")
        if profile.interests:
            matched = [kw for kw in node.keywords
                       if any(i.lower() in kw.lower() for i in profile.interests)]
            if matched:
                reasons.append(f"覆盖你感兴趣的领域: {', '.join(matched[:2])}")
        if goal_weights.get(node.category, 1.0) > 1.2:
            reasons.append(f"与你'{profile.goal_orientation}'的目标高度相关")
        if not reasons:
            reasons.append("知识体系中的关键环节")
        return reasons

    # ========== LLM 审核 ==========

    REVIEW_PROMPT = """你是一位教育专家，请审核以下学习路径方案：

**学生画像**：{profile_summary}

**学习路径**（共 {total_steps} 步，{total_hours} 小时）：
{path_outline}

请从以下维度评审并给出 JSON 格式输出：
{{
    "overall_assessment": "总体评价",
    "score": 1-10 的评分,
    "issues": ["问题1", "问题2"],
    "suggestions": ["建议1", "建议2"],
    "strengths": ["优点1", "优点2"]
}}"""

    def _llm_review(self, plan: PathPlan) -> Optional[dict]:
        """LLM 审核学习路径"""
        outline = "\n".join(
            f"{s.step}. [{s.category}] {s.name} (难度{s.difficulty}, {s.estimated_hours}h, 评分{s.score})"
            for s in plan.steps
        )
        prompt = self.REVIEW_PROMPT.format(
            profile_summary=plan.student_profile.get_summary(),
            total_steps=plan.total_steps,
            total_hours=round(plan.total_hours, 1),
            path_outline=outline,
        )
        messages = [LLMMessage(role="user", content=prompt)]
        reply = self.llm.chat(messages, temperature=0.3, max_tokens=1000)
        # 尝试解析 JSON
        try:
            import json
            if "```json" in reply:
                start = reply.index("```json") + 7
                end = reply.index("```", start)
                reply = reply[start:end]
            elif "{" in reply:
                start = reply.index("{")
                end = reply.rindex("}") + 1
                reply = reply[start:end]
            return json.loads(reply)
        except (json.JSONDecodeError, ValueError):
            return {"overall_assessment": reply, "score": None}
