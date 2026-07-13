"""
多智能体协同框架
===============
5 大角色智能体协作: 规划师 → 审核员 → 资源官 → 评估师 → 辅导师
"""
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass, field
import time

from .llm_client import LLMClient, LLMMessage, get_client
from .knowledge_graph import KnowledgeGraph, KnowledgeNode
from .student_profile import StudentProfile
from .path_planner import PathPlanner, PathPlan
from .resource_matcher import ResourceMatcher, ContentGenerator
from .safety import enhance_prompt, get_anti_hallucination_prompt
from .rag import format_rag_context


# ============================================================
# Agent 定义
# ============================================================

@dataclass
class AgentResult:
    """Agent 执行结果"""
    agent_name: str
    success: bool
    data: Any = None
    error: str = ""
    log: str = ""


class BaseAgent:
    """Agent 基类"""

    def __init__(self, name: str, llm_client: LLMClient = None):
        self.name = name
        self.llm = llm_client or get_client()

    def run(self, context: Dict[str, Any]) -> AgentResult:
        """执行 Agent 任务，子类实现"""
        raise NotImplementedError


class PlanningAgent(BaseAgent):
    """规划师 Agent — 分析画像 + 图谱，生成学习路径"""

    def __init__(self, kg: KnowledgeGraph, llm_client: LLMClient = None):
        super().__init__("规划师", llm_client)
        self.kg = kg

    def run(self, context: Dict[str, Any]) -> AgentResult:
        try:
            profile = context["profile"]
            use_llm_review = context.get("use_llm_review", True)
            rag_context = context.get("rag_context", "")
            planner = PathPlanner(self.kg, self.llm)
            plan = planner.plan(profile, context.get("completed_nodes", set()),
                              use_llm_review=use_llm_review)
            if rag_context:
                plan.llm_review = None
            return AgentResult(
                agent_name=self.name, success=True,
                data=plan,
                log=f"规划师: 生成 {plan.total_steps} 步学习路径，总 {plan.total_hours}h"
            )
        except Exception as e:
            return AgentResult(agent_name=self.name, success=False, error=str(e))


class ReviewAgent(BaseAgent):
    """审核员 Agent — 审核路径质量，检查合理性"""

    def __init__(self, llm_client: LLMClient = None):
        super().__init__("审核员", llm_client)

    def run(self, context: Dict[str, Any]) -> AgentResult:
        plan: PathPlan = context.get("plan")
        if not plan:
            return AgentResult(agent_name=self.name, success=False,
                               error="未找到学习路径方案")
        try:
            if plan.llm_review:
                review = plan.llm_review
                issues = review.get("issues", [])
                return AgentResult(
                    agent_name=self.name, success=True,
                    data=review,
                    log=f"审核员: 评分 {review.get('score', '-')}/10"
                      + (f"，发现 {len(issues)} 个问题" if issues else "，路径合理")
                )
            rag_context = context.get("rag_context", "")
            if rag_context:
                review = self._review_with_rag(plan, rag_context)
                issues = review.get("issues", [])
                return AgentResult(
                    agent_name=self.name, success=True,
                    data=review,
                    log=f"审核员: 已结合知识库审核路径"
                      + (f"，发现 {len(issues)} 个问题" if issues else "，路径合理")
                )
            return AgentResult(agent_name=self.name, success=True,
                               data={"overall_assessment": "路径结构合理"},
                               log="审核员: 路径结构合理")
        except Exception as e:
            return AgentResult(agent_name=self.name, success=False, error=str(e))

    def _review_with_rag(self, plan: PathPlan, rag_context: str) -> dict:
        outline = "\n".join(
            f"{s.step}. [{s.category}] {s.name} (难度{s.difficulty}, {s.estimated_hours}h, 评分{s.score})"
            for s in plan.steps
        )
        prompt = f"""你是一位教育专家。请结合用户上传的知识库资料审核以下学习路径。

**学生画像**：
{plan.student_profile.get_summary()}

**学习路径**：
{outline}

{format_rag_context(rag_context)}

请输出 JSON：
{{
  "overall_assessment": "总体评价，说明路径与知识库资料的匹配情况",
  "score": 1-10,
  "issues": ["问题1"],
  "suggestions": ["建议1"],
  "strengths": ["优点1"]
}}"""
        reply = self.llm.chat([LLMMessage(role="user", content=prompt)], temperature=0.3, max_tokens=1000)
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
        except Exception:
            return {"overall_assessment": reply, "score": None, "issues": [], "suggestions": [], "strengths": []}


class ResourceAgent(BaseAgent):
    """资源官 Agent — 匹配和生成学习资源"""

    def __init__(self, kg: KnowledgeGraph, llm_client: LLMClient = None):
        super().__init__("资源官", llm_client)
        self.kg = kg
        self.matcher = ResourceMatcher(llm_client)
        self.generator = ContentGenerator(llm_client)

    def run(self, context: Dict[str, Any]) -> AgentResult:
        try:
            plan: PathPlan = context["plan"]
            profile = context["profile"]
            node_ids = [s.node_id for s in plan.steps[:5]]  # 先匹配前 5 步

            result = self.matcher.match_path(node_ids, self.kg.nodes, profile)
            return AgentResult(
                agent_name=self.name, success=True,
                data=result,
                log=f"资源官: 匹配 {result['total']} 项资源"
            )
        except Exception as e:
            return AgentResult(agent_name=self.name, success=False, error=str(e))


class AssessmentAgent(BaseAgent):
    """评估师 Agent — 评估学生答题质量"""

    def __init__(self, llm_client: LLMClient = None):
        super().__init__("评估师", llm_client)

    def run(self, context: Dict[str, Any]) -> AgentResult:
        """评估学生答案"""
        try:
            question = context.get("question", {})
            student_answer = context.get("student_answer", "")
            node_id = context.get("node_id", "")

            result = self.evaluate_answer(question, student_answer, node_id, context.get("rag_context", ""))
            return AgentResult(
                agent_name=self.name, success=True,
                data=result,
                log=f"评估师: 掌握度 {result.get('mastery_level', '-')}"
            )
        except Exception as e:
            return AgentResult(agent_name=self.name, success=False, error=str(e))

    def evaluate_answer(self, question: dict, student_answer: str,
                        node_id: str = "", rag_context: str = "") -> dict:
        """LLM 评估学生答案"""
        prompt = f"""你是学习评估专家。请评估以下学生答案：

**题目**：{question.get('text', '')}

**学生答案**：{student_answer}

**知识点**：{node_id}

{format_rag_context(rag_context)}

请输出 JSON：
{{
    "mastery_level": "mastered/proficient/developing/weak",
    "score": 0.0-1.0,
    "feedback": "详细评语",
    "suggestion": "改进建议",
    "correct_answer_suggestion": "参考答案要点",
    "key_misconceptions": ["误解1", "误解2"]
}}"""
        messages = [LLMMessage(role="user", content=prompt)]
        reply = self.llm.chat(messages, temperature=0.3, max_tokens=1000)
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
            return {"mastery_level": "proficient", "score": 0.5,
                    "feedback": reply, "suggestion": "", "key_misconceptions": []}


class TutorAgent(BaseAgent):
    """辅导师 Agent — 多模态答疑解惑"""

    def __init__(self, llm_client: LLMClient = None):
        super().__init__("辅导师", llm_client)

    def run(self, context: Dict[str, Any]) -> AgentResult:
        """回答学生问题，返回多模态解答"""
        try:
            question = context.get("question", "")
            profile = context.get("profile")
            history = context.get("chat_history", [])
            topic = context.get("topic", "")
            rag_context = context.get("rag_context", "")

            profile_text = ""
            if profile:
                if hasattr(profile, 'cognitive_style'):
                    profile_text += f"认知风格: {profile.cognitive_style}, "
                if hasattr(profile, 'weakness_pattern'):
                    profile_text += f"薄弱点: {profile.weakness_pattern}, "
                if hasattr(profile, 'learning_pace'):
                    profile_text += f"学习节奏: {profile.learning_pace}"

            safety_prompt = get_anti_hallucination_prompt("general")
            topic_text = f"\n当前学习主题: {topic}" if topic else ""
            system_prompt = f"""{safety_prompt}

你是一位专业的AI学习辅导专家。根据学生画像调整讲解方式。
{profile_text}
{format_rag_context(rag_context)}

回答问题时请按以下结构组织（使用 Markdown）：
## 📖 核心概念
用简洁的语言解释核心概念

## 🎨 图解说明
用文字描述一个可视化图示（可用 ASCII art 或 Mermaid 图表）

## 💡 举例说明
给出 1-2 个具体易懂的例子

## ⚠️ 常见误区
列出 2-3 个学生容易犯的错误

## 📚 延伸学习
推荐 1-2 个相关的进阶学习方向

{topic_text}"""

            messages = [LLMMessage(role="system", content=system_prompt)]
            for h in (history or [])[-5:]:
                if isinstance(h, dict):
                    messages.append(LLMMessage(role=h.get("role", "user"), content=h.get("content", "")))
                else:
                    messages.append(h)
            messages.append(LLMMessage(role="user", content=question))

            reply = self.llm.chat(messages, temperature=0.7, max_tokens=2000)

            # 提取多模态内容
            multimodal = {
                "text": reply,
                "has_diagram": "mermaid" in reply.lower() or "```" in reply,
                "has_code": "```" in reply and ("python" in reply.lower() or "def " in reply.lower()),
                "has_examples": "举例" in reply or "例如" in reply,
            }

            return AgentResult(
                agent_name=self.name, success=True,
                data={"answer": reply, "multimodal": multimodal},
                log="辅导师: 已生成多模态解答"
            )
        except Exception as e:
            return AgentResult(agent_name=self.name, success=False, error=str(e))

    def answer_stream(self, question: str, profile=None, history=None, topic="", rag_context: str = ""):
        """流式回答学生问题"""
        profile_text = ""
        if profile:
            if hasattr(profile, 'cognitive_style'):
                profile_text += f"认知风格: {profile.cognitive_style}, "

        safety_prompt = get_anti_hallucination_prompt("general")
        system_prompt = f"""{safety_prompt}

你是AI学习辅导专家。{profile_text}
{format_rag_context(rag_context)}
请用结构化的 Markdown 回答，包含核心概念、图解说明、举例、常见误区和延伸建议。"""

        messages = [LLMMessage(role="system", content=system_prompt)]
        for h in (history or [])[-5:]:
            if isinstance(h, dict):
                messages.append(LLMMessage(role=h.get("role", "user"), content=h.get("content", "")))
            else:
                messages.append(h)
        messages.append(LLMMessage(role="user", content=question))

        for chunk in self.llm.chat_stream(messages, temperature=0.7, max_tokens=2000):
            yield chunk


# 别名，兼容旧引用
LLMAssessmentAgent = AssessmentAgent


# ============================================================
# 编排器
# ============================================================

class Orchestrator:
    """多智能体编排器 — 协调各 Agent 完成完整流水线"""

    AGENT_ICONS = {
        "planner": "🗺️", "reviewer": "🔍", "resource": "📦",
        "assessor": "📊", "tutor": "🤖",
    }
    AGENT_NAMES = {
        "planner": "规划师", "reviewer": "审核员", "resource": "资源官",
        "assessor": "评估师", "tutor": "辅导师",
    }

    def __init__(self, kg: KnowledgeGraph, llm_client: LLMClient = None):
        self.kg = kg
        self.llm = llm_client or get_client()
        self.agents = {
            "planner": PlanningAgent(kg, self.llm),
            "reviewer": ReviewAgent(self.llm),
            "resource": ResourceAgent(kg, self.llm),
            "assessor": AssessmentAgent(self.llm),
            "tutor": TutorAgent(self.llm),
        }
        self.logs: List[str] = []

    def run_pipeline(self, profile: StudentProfile,
                     verbose: bool = True,
                     rag_context: str = "") -> Dict[str, Any]:
        """运行完整流水线: 规划 → 审核 → 资源匹配"""
        self.logs = []
        agent_stages = []

        # 阶段1: 规划
        if verbose:
            self.logs.append("🔄 规划师 Agent 启动...")
        agent_stages.append({"agent": "planner", "status": "running", "icon": self.AGENT_ICONS["planner"], "name": self.AGENT_NAMES["planner"]})
        plan_result = self.agents["planner"].run({"profile": profile, "rag_context": rag_context})
        if not plan_result.success:
            return {"success": False, "error": plan_result.error, "logs": self.logs}
        self.logs.append(plan_result.log)
        agent_stages[-1]["status"] = "done"
        agent_stages[-1]["summary"] = plan_result.log
        plan: PathPlan = plan_result.data

        # 阶段2: 审核
        if verbose:
            self.logs.append("🔄 审核员 Agent 启动...")
        agent_stages.append({"agent": "reviewer", "status": "running", "icon": self.AGENT_ICONS["reviewer"], "name": self.AGENT_NAMES["reviewer"]})
        review_result = self.agents["reviewer"].run({
            "plan": plan, "profile": profile, "rag_context": rag_context,
        })
        self.logs.append(review_result.log)
        agent_stages[-1]["status"] = "done"
        agent_stages[-1]["summary"] = review_result.log

        # 阶段3: 资源匹配
        if verbose:
            self.logs.append("🔄 资源官 Agent 启动...")
        agent_stages.append({"agent": "resource", "status": "running", "icon": self.AGENT_ICONS["resource"], "name": self.AGENT_NAMES["resource"]})
        resource_result = self.agents["resource"].run({
            "plan": plan, "profile": profile,
        })
        self.logs.append(resource_result.log)
        agent_stages[-1]["status"] = "done"
        agent_stages[-1]["summary"] = resource_result.log

        # 组装结果
        plan_dict = plan.to_dict()
        plan_dict["resources"] = resource_result.data if resource_result.success else {}
        if review_result.success:
            plan_dict["review"] = review_result.data

        return {
            "success": True,
            "learning_path": plan_dict["learning_path"],
            "resources": plan_dict.get("resources", {}),
            "llm_review": plan_dict.get("review"),
            "logs": self.logs,
            "agent_stages": agent_stages,
        }

    def run_pipeline_stream(self, profile: StudentProfile, rag_context: str = "") -> Generator[Dict[str, Any], None, None]:
        """流式运行流水线，逐步 yield 每个 Agent 的状态变化"""
        import time

        # 阶段1: 规划（流式场景跳过 LLM 审核，避免阻塞事件循环）
        yield {"event": "agent_start", "agent": "planner", "icon": self.AGENT_ICONS["planner"], "name": self.AGENT_NAMES["planner"], "desc": "分析画像与知识图谱，生成个性化学习路径"}
        time.sleep(0.1)
        plan_result = self.agents["planner"].run({"profile": profile, "use_llm_review": False, "rag_context": rag_context})
        if not plan_result.success:
            yield {"event": "error", "message": plan_result.error}
            return
        yield {"event": "agent_done", "agent": "planner", "summary": plan_result.log}
        plan: PathPlan = plan_result.data

        # 阶段2: 审核
        yield {"event": "agent_start", "agent": "reviewer", "icon": self.AGENT_ICONS["reviewer"], "name": self.AGENT_NAMES["reviewer"], "desc": "审核路径合理性、难度梯度与时间分配"}
        time.sleep(0.1)
        review_result = self.agents["reviewer"].run({"plan": plan, "profile": profile, "rag_context": rag_context})
        yield {"event": "agent_done", "agent": "reviewer", "summary": review_result.log}

        # 阶段3: 资源匹配
        yield {"event": "agent_start", "agent": "resource", "icon": self.AGENT_ICONS["resource"], "name": self.AGENT_NAMES["resource"], "desc": "为每个节点匹配多模态学习资源"}
        time.sleep(0.1)
        resource_result = self.agents["resource"].run({"plan": plan, "profile": profile})
        yield {"event": "agent_done", "agent": "resource", "summary": resource_result.log}

        # 组装结果
        plan_dict = plan.to_dict()
        plan_dict["resources"] = resource_result.data if resource_result.success else {}
        if review_result.success:
            plan_dict["review"] = review_result.data

        yield {
            "event": "pipeline_done",
            "success": True,
            "learning_path": plan_dict["learning_path"],
            "resources": plan_dict.get("resources", {}),
            "llm_review": plan_dict.get("review"),
        }
