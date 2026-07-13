"""
FastAPI 后端 — 个性化学习智能体系统
===================================
SSE 流式输出 · 双 AI 后端 · RESTful API
"""
import json
import asyncio
import time
import logging
import tempfile
from pathlib import Path
from typing import Optional, AsyncGenerator
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse
from pydantic import BaseModel

from core.llm_client import (
    init_client, get_client, is_client_ready,
    test_api_key, get_available_models, get_config, LLMMessage,
)
from core.knowledge_graph import build_ai_intro_graph
from core.student_profile import ProfileBuilder, StudentProfile
from core.path_planner import PathPlanner
from core.resource_matcher import ContentGenerator, CONTENT_TEMPLATES
from core.multi_agent import Orchestrator, TutorAgent
from core.safety import check_content_safety, validate_educational_content, enhance_prompt
from core.paths import resource_path, user_data_dir
from core.rag import RagOptions, get_kb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="学习智能体", version="2.0")

# 配置文件路径
DATA_DIR = user_data_dir()
PROFILE_FILE = DATA_DIR / "profile.json"

# 全局状态
_profile_builder: Optional[ProfileBuilder] = None
_built_profile: Optional[dict] = None
_kg = build_ai_intro_graph()


def _save_profile_to_disk(profile: dict) -> None:
    """将画像持久化到磁盘，防止服务器重启丢失"""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(PROFILE_FILE, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
        logger.info("画像已保存到磁盘")
    except Exception as e:
        logger.warning(f"保存画像失败: {e}")


def _load_profile_from_disk() -> Optional[dict]:
    """从磁盘加载上次保存的画像"""
    try:
        if PROFILE_FILE.exists():
            with open(PROFILE_FILE, "r", encoding="utf-8") as f:
                profile = json.load(f)
            logger.info(f"已从磁盘恢复画像: {profile.get('name', '未知')}")
            return profile
    except Exception as e:
        logger.warning(f"加载画像失败: {e}")
    return None


# 启动时尝试恢复画像
_built_profile = _load_profile_from_disk()


def require_client():
    """返回已连接的模型客户端；未配置时给出清晰错误。"""
    if not is_client_ready():
        raise HTTPException(400, "请先连接模型")
    return get_client()

# ====== 模型 ======

class APIKeyRequest(BaseModel):
    provider: str = "xinghuo"
    api_key: str

class GenerateContentRequest(BaseModel):
    content_type: str = "document"
    topic: str = "神经网络基础"
    difficulty: int = 3
    extra: str = ""
    rag_options: Optional[dict] = None

class AssessmentRequest(BaseModel):
    question: str = "什么是反向传播算法？"
    answer: str = ""
    node_id: str = "K10"
    rag_options: Optional[dict] = None

class TutorRequest(BaseModel):
    question: str = ""
    topic: str = ""
    history: list = []
    rag_options: Optional[dict] = None

class AnalyticsRequest(BaseModel):
    assessment_history: list = []
    profile: Optional[dict] = None


def _rag_options(data: Optional[dict] = None) -> RagOptions:
    if isinstance(data, BaseModel):
        if hasattr(data, "model_dump"):
            data = data.model_dump()
        else:
            data = data.dict()
    return RagOptions.from_dict((data or {}).get("rag_options"))


def _rag_context(module: str, query: str, options: RagOptions) -> str:
    try:
        return get_kb().build_context(query=query, module=module, options=options)
    except Exception as e:
        logger.warning(f"知识库检索失败: {e}")
        return ""


def _inject_frontend_assets(index_file: Path) -> HTMLResponse:
    html = index_file.read_text(encoding="utf-8")
    css = '<link rel="stylesheet" href="/static/rag-overlay.css">'
    js = '<script src="/static/rag-overlay.js"></script>'
    if "/static/rag-overlay.css" not in html:
        html = html.replace("</head>", f"{css}\n</head>")
    if "/static/rag-overlay.js" not in html:
        html = html.replace("</body>", f"{js}\n</body>")
    return HTMLResponse(html)


# ====== API ======

@app.get("/api/status")
def status():
    """获取连接状态"""
    ready = is_client_ready()
    cfg = get_config()
    return {
        "connected": ready,
        "model": get_client().model if ready else "",
        "provider": cfg.active_provider if ready else "",
    }

@app.post("/api/connect")
def connect(req: APIKeyRequest):
    """验证并连接 AI 后端"""
    api_key = req.api_key.strip()
    if not api_key:
        return {"success": False, "message": "请输入 API Key"}
    result = test_api_key(api_key, provider=req.provider)
    if result["valid"]:
        init_client(provider=req.provider, api_key=api_key)
        return {"success": True, "model": result["model"]}
    return {"success": False, "message": result["message"]}

@app.get("/api/models")
def models(provider: str = "xinghuo"):
    """获取可用模型列表"""
    return {"models": get_available_models(provider)}

# ── 画像构建 ──

@app.post("/api/profile/start")
def profile_start(data: Optional[dict] = None):
    """开始对话构建画像"""
    global _profile_builder, _built_profile
    rag_options = _rag_options(data)
    rag_context = _rag_context("profile", "学生画像构建 课程背景 学习目标", rag_options)
    _profile_builder = ProfileBuilder(require_client(), student_id="web_user", rag_context=rag_context)
    _built_profile = None
    reply = _profile_builder.start()
    return {"reply": reply, "stage": 1, "total": 6, "done": False}

@app.post("/api/profile/respond")
def profile_respond(data: dict):
    """回复对话消息"""
    global _profile_builder, _built_profile
    if not _profile_builder:
        raise HTTPException(400, "请先调用 /api/profile/start")
    result = _profile_builder.respond(data.get("message", ""))
    if result["is_complete"] and result["profile"]:
        _built_profile = result["profile"]
        _save_profile_to_disk(_built_profile)
    return result

@app.get("/api/profile/current")
def profile_current():
    """获取当前画像"""
    return {"profile": _built_profile}

# ── 辅助函数 ──

def _build_profile_from_dict(data: dict) -> StudentProfile:
    """从画像字典构建 StudentProfile 对象"""
    return StudentProfile(
        student_id=data.get("student_id", "web"),
        name=data.get("name", "学生"),
        major=data.get("major", ""),
        grade=data.get("grade", ""),
        cognitive_style=data.get("cognitive_style", "视觉型"),
        learning_pace=data.get("learning_pace", "中等"),
        goal_orientation=data.get("goal_orientation", "综合提升"),
        attention_span=data.get("attention_span", 45),
        preferred_format=data.get("preferred_format", []),
        interests=data.get("interests", []),
        completed_nodes=data.get("completed_nodes", []),
        weak_points=data.get("weak_points", []),
        weakness_pattern=data.get("weakness_pattern", []),
        knowledge_basis=data.get("knowledge_basis", {}),
        available_hours_per_week=data.get("available_hours_per_week", 10),
    )


# ── 学习路径 ──

@app.post("/api/path/generate")
def path_generate(data: Optional[dict] = None):
    """根据已构建画像生成学习路径"""
    global _built_profile
    if not _built_profile:
        raise HTTPException(400, "请先完成学习画像构建")
    try:
        profile = _build_profile_from_dict(_built_profile)
        kg = build_ai_intro_graph()
        orch = Orchestrator(kg, require_client())
        rag_options = _rag_options(data)
        rag_query = f"{profile.major} {profile.goal_orientation} {profile.cognitive_style} 学习路径 人工智能导论"
        rag_context = _rag_context("path", rag_query, rag_options)
        result = orch.run_pipeline(profile, rag_context=rag_context)
        if not result.get("success"):
            logger.error(f"路径生成失败: {result.get('error')}")
            raise HTTPException(500, result.get("error", "路径生成失败"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("路径生成异常")
        raise HTTPException(500, f"路径生成失败: {str(e)}")

# ── 内容生成 ──

@app.post("/api/content/generate")
def content_generate(req: GenerateContentRequest):
    """生成学习内容"""
    gen = ContentGenerator(require_client())
    profile = _built_profile or {}
    rag_context = _rag_context("content", f"{req.topic} {req.extra}", _rag_options(req))
    content = gen.generate(req.content_type, req.topic, "", req.difficulty, profile, req.extra, rag_context=rag_context)
    return {"content": content}

# ── 智能评估 ──

@app.post("/api/assessment/evaluate")
def assessment_evaluate(req: AssessmentRequest):
    """评估学生答案"""
    from core.multi_agent import LLMAssessmentAgent as LA
    agent = LA(require_client())
    rag_context = _rag_context("assessment", f"{req.question}\n{req.answer}\n{req.node_id}", _rag_options(req))
    result = agent.evaluate_answer(
        question={"text": req.question, "type": "open_ended"},
        student_answer=req.answer,
        node_id=req.node_id,
        rag_context=rag_context,
    )
    score = int((result.get("score", 0) or 0) * 100)
    result["score_percent"] = score
    return result

# ── SSE 流式内容生成 ──

@app.post("/api/content/generate-stream")
async def content_generate_stream(req: GenerateContentRequest):
    """流式生成学习内容 (SSE)"""
    client = require_client()

    async def event_stream() -> AsyncGenerator[str, None]:
        yield "data: " + json.dumps({"event": "start", "type": req.content_type, "topic": req.topic}, ensure_ascii=False) + "\n\n"

        try:
            gen = ContentGenerator(client)
            profile = _built_profile or {}
            template = CONTENT_TEMPLATES.get(req.content_type, CONTENT_TEMPLATES["document"])
            rag_context = _rag_context("content", f"{req.topic} {req.extra}", _rag_options(req))

            cognitive = profile.get("cognitive_style", "视觉型")
            style_titles = {
                "视觉型": "擅长用图表和可视化讲解", "听觉型": "擅长用生动语言讲解",
                "动手型": "擅长通过实践项目引导", "阅读型": "擅长用结构化文档讲解",
            }
            style_title = style_titles.get(cognitive, "专业")
            est_time = {
                "document": 15, "exercises": 20, "video_script": 8,
                "mindmap": 10, "lab": 30, "extended": 15,
            }.get(req.content_type, 15)

            prompt = template.format(
                style_title=style_title, topic=req.topic,
                cognitive_style=cognitive,
                learning_pace=profile.get("learning_pace", "中等"),
                goal_orientation=profile.get("goal_orientation", "综合提升"),
                weakness_pattern=", ".join(profile.get("weakness_pattern", ["概念理解"])),
                interests=", ".join(profile.get("interests", ["人工智能"])),
                difficulty=req.difficulty,
                time=est_time,
                extra=req.extra or "无额外要求",
            )

            # 使用防幻觉增强
            prompt = enhance_prompt(prompt, req.content_type)
            if rag_context:
                prompt += (
                    "\n\n---\n【知识库参考资料】\n"
                    "请优先依据以下资料组织内容；若资料不足，请明确说明并只使用相关部分。\n"
                    f"{rag_context}\n---"
                )
            messages = [LLMMessage(role="user", content=prompt)]

            full_text = ""
            for chunk in client.chat_stream(messages, temperature=0.7, max_tokens=3000):
                full_text += chunk
                yield "data: " + json.dumps({"event": "token", "text": chunk}, ensure_ascii=False) + "\n\n"

            # 安全检查
            safety = validate_educational_content(full_text)
            yield "data: " + json.dumps({
                "event": "done",
                "full_text": full_text,
                "safety": safety,
            }, ensure_ascii=False) + "\n\n"

        except Exception as e:
            yield "data: " + json.dumps({"event": "error", "message": str(e)}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── 流式学习路径生成 ──

@app.post("/api/path/generate-stream")
async def path_generate_stream(data: Optional[dict] = None):
    """流式生成学习路径 (SSE)，展示多智能体协作过程"""
    global _built_profile

    async def event_stream():
        if not _built_profile:
            yield "data: " + json.dumps({
                "event": "error",
                "message": "请先完成学习画像构建",
                "error_type": "profile_missing",
                "error_detail": "请先在「学习画像」页面完成6轮对话，系统将自动分析您的学习风格与目标。",
            }, ensure_ascii=False) + "\n\n"
            return

        profile = _build_profile_from_dict(_built_profile)
        kg = build_ai_intro_graph()
        orch = Orchestrator(kg, require_client())
        rag_options = _rag_options(data)
        rag_query = f"{profile.major} {profile.goal_orientation} {profile.cognitive_style} 学习路径 人工智能导论"
        rag_context = _rag_context("path", rag_query, rag_options)

        try:
            for event in orch.run_pipeline_stream(profile, rag_context=rag_context):
                yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                await asyncio.sleep(0.05)
        except Exception as e:
            logger.exception("流式路径生成异常")
            yield "data: " + json.dumps({
                "event": "error",
                "message": f"路径生成失败: {str(e)}",
                "error_type": "server_error",
            }, ensure_ascii=False) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── 智能辅导 ──

@app.post("/api/tutor/ask")
def tutor_ask(req: TutorRequest):
    """智能辅导 — 同步回答"""
    agent = TutorAgent(require_client())
    profile = None
    if _built_profile:
        profile = StudentProfile(
            student_id=_built_profile.get("student_id", "web"),
            name=_built_profile.get("name", "学生"),
            major=_built_profile.get("major", ""),
            grade=_built_profile.get("grade", ""),
            cognitive_style=_built_profile.get("cognitive_style", "视觉型"),
            learning_pace=_built_profile.get("learning_pace", "中等"),
            goal_orientation=_built_profile.get("goal_orientation", "综合提升"),
            weakness_pattern=_built_profile.get("weakness_pattern", []),
        )

    history = req.history or []
    formatted_history = [
        LLMMessage(role=h.get("role", "user"), content=h.get("content", ""))
        for h in history
    ]

    result = agent.run({
        "question": req.question,
        "profile": profile,
        "chat_history": formatted_history,
        "topic": req.topic,
        "rag_context": _rag_context("tutor", f"{req.topic}\n{req.question}", _rag_options(req)),
    })

    return {
        "success": result.success,
        "answer": result.data.get("answer", "") if result.success else "",
        "multimodal": result.data.get("multimodal", {}) if result.success else {},
        "error": result.error if not result.success else "",
    }


@app.post("/api/tutor/stream")
async def tutor_stream(req: TutorRequest):
    """智能辅导 — 流式回答 (SSE)"""
    global _built_profile
    agent = TutorAgent(require_client())

    profile = None
    if _built_profile:
        profile = StudentProfile(
            student_id=_built_profile.get("student_id", "web"),
            name=_built_profile.get("name", "学生"),
            major=_built_profile.get("major", ""),
            grade=_built_profile.get("grade", ""),
            cognitive_style=_built_profile.get("cognitive_style", "视觉型"),
            learning_pace=_built_profile.get("learning_pace", "中等"),
            goal_orientation=_built_profile.get("goal_orientation", "综合提升"),
            weakness_pattern=_built_profile.get("weakness_pattern", []),
        )

    history = req.history or []
    formatted_history = [
        LLMMessage(role=h.get("role", "user"), content=h.get("content", ""))
        for h in history
    ]

    async def event_stream():
        yield "data: " + json.dumps({"event": "start"}, ensure_ascii=False) + "\n\n"
        try:
            full = ""
            rag_context = _rag_context("tutor", f"{req.topic}\n{req.question}", _rag_options(req))
            for chunk in agent.answer_stream(req.question, profile, formatted_history, req.topic, rag_context=rag_context):
                full += chunk
                yield "data: " + json.dumps({"event": "token", "text": chunk}, ensure_ascii=False) + "\n\n"

            safety = check_content_safety(full)
            yield "data: " + json.dumps({
                "event": "done",
                "full_text": full,
                "safe": safety["safe"],
            }, ensure_ascii=False) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"event": "error", "message": str(e)}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── 学习分析 ──

@app.post("/api/analytics")
def get_analytics(req: AnalyticsRequest):
    """生成学习分析报告"""
    global _built_profile
    profile_data = req.profile or _built_profile or {}
    history = req.assessment_history or []

    # 计算掌握度趋势
    scores = [h.get("score", 0) for h in history if "score" in h]
    score_trend = {
        "latest": scores[0] if scores else 0,
        "average": round(sum(scores) / len(scores), 1) if scores else 0,
        "trend": "up" if len(scores) >= 2 and scores[0] > scores[-1] else (
            "down" if len(scores) >= 2 and scores[0] < scores[-1] else "stable"
        ),
        "count": len(scores),
    }

    # 维度掌握度（雷达图数据）
    kg = build_ai_intro_graph()
    categories = set(n.category for n in kg.get_all_nodes())
    radar_data = []
    for cat in categories:
        cat_nodes = [n for n in kg.get_all_nodes() if n.category == cat]
        completed = [n.id for n in cat_nodes if n.id in profile_data.get("completed_nodes", [])]
        radar_data.append({
            "dimension": {"基础": "基础知识", "核心": "核心算法", "应用": "应用实践", "进阶": "前沿探索"}.get(cat, cat),
            "total": len(cat_nodes),
            "completed": len(completed),
            "mastery": round(len(completed) / len(cat_nodes) * 100) if cat_nodes else 0,
        })

    # 薄弱点分析
    weak_points = profile_data.get("weak_points", [])
    weakness_detail = []
    for wp in weak_points[:5]:
        node = kg.get_node(wp)
        weakness_detail.append({
            "id": wp,
            "name": node.name if node else wp,
            "suggested_resources": ["document", "exercises"] if node else [],
        })

    # 学习建议
    suggestions = _generate_suggestions(profile_data, score_trend)

    return {
        "score_trend": score_trend,
        "radar_data": radar_data,
        "weakness_detail": weakness_detail,
        "suggestions": suggestions,
        "total_nodes": len(kg.nodes),
        "completed_nodes": len(profile_data.get("completed_nodes", [])),
        "profile_dimensions": {
            "cognitive_style": profile_data.get("cognitive_style", ""),
            "learning_pace": profile_data.get("learning_pace", ""),
            "goal_orientation": profile_data.get("goal_orientation", ""),
        },
    }


def _generate_suggestions(profile: dict, score_trend: dict) -> list:
    """根据画像和评估数据生成学习建议"""
    suggestions = []
    pace = profile.get("learning_pace", "中等")

    if score_trend.get("trend") == "down":
        suggestions.append("近期掌握度有所下降，建议放慢节奏，巩固基础知识")
    elif score_trend.get("trend") == "up":
        suggestions.append("学习进展良好！可以适当挑战更高难度的内容")

    if profile.get("cognitive_style") == "视觉型":
        suggestions.append("你是视觉型学习者，推荐使用思维导图和视频资源辅助理解")
    elif profile.get("cognitive_style") == "动手型":
        suggestions.append("你是动手型学习者，多完成代码实操项目效果更好")

    if profile.get("weak_points"):
        suggestions.append(f"重点关注薄弱知识点的练习：{', '.join(profile['weak_points'][:3])}")

    if not suggestions:
        suggestions.append("保持当前学习节奏，定期使用评估功能检验掌握程度")
    return suggestions


# ── 内容安全检查 ──

@app.post("/api/safety/check")
def safety_check(data: dict):
    """检查文本内容安全性"""
    text = data.get("text", "")
    return validate_educational_content(text)


# ── 知识库 / RAG ──

@app.get("/api/kb/status")
def kb_status():
    """获取本地知识库状态"""
    return get_kb().status()


@app.post("/api/kb/upload")
async def kb_upload(files: list[UploadFile] = File(...)):
    """上传文件并加入本地知识库"""
    results = []
    for upload in files:
        suffix = Path(upload.filename or "").suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(await upload.read())
        try:
            results.append(get_kb().add_file(tmp_path, upload.filename or "uploaded"))
        except ValueError as e:
            results.append({"file": {"filename": upload.filename, "status": "error", "error": str(e)}, "chunks": 0})
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    return {"results": results, "status": get_kb().status()}


@app.delete("/api/kb/files/{file_id}")
def kb_delete_file(file_id: str):
    """删除知识库中的单个文件"""
    if not get_kb().delete_file(file_id):
        raise HTTPException(404, "文件不存在")
    return {"success": True, "status": get_kb().status()}


@app.post("/api/kb/clear")
def kb_clear():
    """清空知识库"""
    get_kb().clear()
    return {"success": True, "status": get_kb().status()}


@app.post("/api/kb/search")
def kb_search(data: dict):
    """调试/预览知识库检索结果"""
    query = data.get("query", "")
    top_k = int(data.get("top_k", 4))
    return {"results": get_kb().retrieve(query, top_k=top_k)}


# ── 静态文件 ──

DIST_DIR = resource_path("frontend", "dist")
LEGACY_STATIC_DIR = resource_path("static")

app.mount("/static", StaticFiles(directory=str(LEGACY_STATIC_DIR)), name="static")

if DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

@app.get("/")
def index():
    index_file = DIST_DIR / "index.html"
    if index_file.exists():
        return _inject_frontend_assets(index_file)
    return _inject_frontend_assets(LEGACY_STATIC_DIR / "index.html")


@app.get("/{asset_name:path}")
def frontend_asset(asset_name: str):
    if DIST_DIR.exists() and asset_name in {"favicon.svg", "icons.svg"}:
        asset_file = DIST_DIR / asset_name
        if asset_file.exists():
            return FileResponse(asset_file)
    raise HTTPException(404, "资源不存在")


def _port_is_open(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _open_browser_later(url: str) -> None:
    import os
    import threading
    import webbrowser

    if os.environ.get("INKSTONE_NO_AUTO_OPEN") == "1":
        return
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()


if __name__ == "__main__":
    import time
    import webbrowser
    import uvicorn

    host = "127.0.0.1"
    port = 8080
    url = f"http://{host}:{port}"
    if _port_is_open(host, port):
        print(f"INKSTONE is already running at {url}")
        webbrowser.open(url)
        time.sleep(2)
    else:
        print(f"Starting INKSTONE at {url}")
        _open_browser_later(url)
        uvicorn.run(app, host=host, port=port)
