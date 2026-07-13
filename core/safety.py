"""
内容安全与防幻觉模块
==================
Prompt增强 · 输出过滤 · 事实性校验
"""
import re
from typing import Dict, Any, List, Optional

# 敏感词清单（教育场景）
SENSITIVE_PATTERNS = [
    r'(违法|犯罪|暴力|色情|赌博|毒品|诈骗)',
    r'(黑客|攻击|入侵|病毒|木马|破解)',
    r'(反动|颠覆|煽动|暴乱)',
]

# 幻觉特征模式（常见的LLM编造痕迹）
HALLUCINATION_PATTERNS = [
    r'根据.{0,20}(?:研究|论文|报告).{0,30}显示',
    r'\d{4}年.{0,20}(?:发表|提出|发现)',
    r'\[来源请求\]|\[citation needed\]',
]


def get_anti_hallucination_prompt(content_type: str = "general") -> str:
    """返回防幻觉系统提示词，注入到 LLM 请求中"""
    base = (
        "【内容规范】\n"
        "1. 所有学术概念和定义必须准确，不确定的内容请明确标注\"推测\"或\"待验证\"\n"
        "2. 不要编造论文名称、作者、引用数据或具体年份\n"
        "3. 对于数学公式和代码，请确保语法正确、逻辑无误\n"
        "4. 如涉及日期、版本号、最新进展，请注明知识截止日期\n"
        "5. 不要生成任何涉及违法、暴力、色情、政治敏感的内容\n"
        "6. 如用户问题超出知识范围，请诚实地表示无法回答"
    )
    if content_type == "exercises":
        base += "\n7. 练习题答案必须经过验证，附带详细解析"
    elif content_type == "document":
        base += "\n7. 讲义内容应标注学习目标和关键概念，区分事实与观点"
    elif content_type == "lab":
        base += "\n7. 代码必须可运行，标注环境要求和预期输出"
    return base


def check_content_safety(text: str) -> Dict[str, Any]:
    """检查输出内容安全性"""
    issues = []

    for pattern in SENSITIVE_PATTERNS:
        matches = re.findall(pattern, text)
        if matches:
            issues.append({"type": "sensitive", "pattern": pattern, "matches": matches})

    return {
        "safe": len(issues) == 0,
        "issues": issues,
        "filtered": _filter_sensitive(text) if issues else text,
    }


def check_hallucination_risk(text: str) -> Dict[str, Any]:
    """检测可能的幻觉内容"""
    flags = []
    for pattern in HALLUCINATION_PATTERNS:
        matches = re.findall(pattern, text)
        if matches:
            flags.append({"pattern": pattern, "matches": matches})

    return {
        "hallucination_risk": "high" if len(flags) >= 3 else ("medium" if flags else "low"),
        "flags": flags,
    }


def _filter_sensitive(text: str) -> str:
    """过滤敏感词，用 ** 替代"""
    for pattern in SENSITIVE_PATTERNS:
        text = re.sub(pattern, "**", text)
    return text


def enhance_prompt(original_prompt: str, content_type: str = "general") -> str:
    """增强 Prompt：注入防幻觉 + 安全指令"""
    anti_hallucination = get_anti_hallucination_prompt(content_type)
    return f"{anti_hallucination}\n\n---\n\n{original_prompt}"


def validate_educational_content(content: str) -> Dict[str, Any]:
    """综合验证教育内容质量"""
    safety = check_content_safety(content)
    hallucination = check_hallucination_risk(content)

    # 基础质量检查
    quality_checks = {
        "has_content": len(content.strip()) > 50,
        "has_structure": bool(re.search(r'(#|##|###|\d\.|-\s)', content)),
        "excessive_repetition": _check_repetition(content),
    }
    quality_score = sum(1 for v in quality_checks.values() if v)

    return {
        "safe": safety["safe"],
        "hallucination_risk": hallucination["hallucination_risk"],
        "quality_score": quality_score,
        "quality_checks": quality_checks,
        "safety_issues": safety["issues"],
        "hallucination_flags": hallucination["flags"],
    }


def _check_repetition(text: str, threshold: float = 0.3) -> bool:
    """检查是否存在过度重复"""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) < 3:
        return False
    unique = len(set(lines))
    return (unique / len(lines)) < threshold
