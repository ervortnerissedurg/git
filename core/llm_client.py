"""
统一 LLM 客户端抽象层
=====================
支持 DeepSeek 和 科大讯飞星火双后端，通过统一接口切换。
"""
from abc import ABC, abstractmethod
from typing import Generator, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import json
import yaml
from pathlib import Path
from core.paths import seed_user_data_file, user_data_path


SENSITIVE_CONFIG_KEYS = {"deepseek_api_key", "xinghuo_api_key", "xinghuo_api_secret"}


class Provider(Enum):
    DEEPSEEK = "deepseek"
    XINGHUO = "xinghuo"


@dataclass
class LLMMessage:
    """统一消息格式"""
    role: str          # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMConfig:
    """LLM 全局配置，持久化到 data/config.yaml"""
    active_provider: str = "deepseek"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    xinghuo_api_key: str = ""
    xinghuo_api_secret: str = ""
    xinghuo_model: str = "spark-lite"
    xinghuo_base_url: str = "https://spark-api-open.xf-yun.com/v1"

    def save(self, path: Optional[str] = None, persist_secrets: bool = False):
        p = Path(path) if path else user_data_path("config.yaml")
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.__dict__.copy()
        if not persist_secrets:
            for key in SENSITIVE_CONFIG_KEYS:
                data[key] = ""
        with open(p, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "LLMConfig":
        p = Path(path) if path else seed_user_data_file("config.yaml")
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            cfg = cls()
            for k, v in data.items():
                if k in SENSITIVE_CONFIG_KEYS:
                    continue
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
            return cfg
        return cls()

    def get_active_credentials(self) -> Dict[str, str]:
        """获取当前活跃 provider 的凭证"""
        if self.active_provider == "deepseek":
            return {"api_key": self.deepseek_api_key, "model": self.deepseek_model,
                    "base_url": self.deepseek_base_url}
        else:
            return {"api_key": self.xinghuo_api_key, "api_secret": self.xinghuo_api_secret,
                    "model": self.xinghuo_model, "base_url": self.xinghuo_base_url}


# ============================================================
# 抽象基类
# ============================================================

class LLMClient(ABC):
    """统一 LLM 客户端接口"""

    def __init__(self, model: str = ""):
        self.model = model

    @abstractmethod
    def chat(self, messages: list, **kwargs) -> str:
        """同步对话，返回完整回复"""
        ...

    @abstractmethod
    def chat_stream(self, messages: list, **kwargs) -> Generator[str, None, None]:
        """流式对话，逐步 yield 文本片段"""
        ...

    @abstractmethod
    def test_connection(self) -> Dict[str, Any]:
        """测试连接，返回 {"valid": bool, "message": str, "model": str}"""
        ...


# ============================================================
# DeepSeek 客户端 (OpenAI 兼容协议)
# ============================================================

class DeepSeekClient(LLMClient):
    """DeepSeek API 客户端，使用 OpenAI 兼容 SDK"""

    def __init__(self, api_key: str, model: str = "deepseek-chat",
                 base_url: str = "https://api.deepseek.com/v1"):
        super().__init__(model=model)
        self.api_key = api_key
        self.base_url = base_url
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def chat(self, messages: list, temperature: float = 0.7,
             max_tokens: int = 4096, **kwargs) -> str:
        """同步对话"""
        formatted = self._format_messages(messages)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=formatted,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        return resp.choices[0].message.content or ""

    def chat_stream(self, messages: list, temperature: float = 0.7,
                    max_tokens: int = 4096, **kwargs) -> Generator[str, None, None]:
        """流式对话"""
        formatted = self._format_messages(messages)
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=formatted,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    def test_connection(self) -> Dict[str, Any]:
        """测试 API Key 是否有效"""
        try:
            resp = self.chat([LLMMessage(role="user", content="你好，请回复'连接成功'")],
                             max_tokens=10)
            return {"valid": True, "message": "DeepSeek 连接成功", "model": self.model}
        except Exception as e:
            msg = str(e)
            if "401" in msg or "Unauthorized" in msg:
                return {"valid": False, "message": "API Key 无效，请检查", "model": self.model}
            if "timeout" in msg.lower():
                return {"valid": False, "message": "连接超时，请检查网络", "model": self.model}
            return {"valid": False, "message": f"连接失败: {msg[:100]}", "model": self.model}

    def _format_messages(self, messages: list) -> list:
        """将 LLMMessage 或 dict 转为 OpenAI 格式"""
        result = []
        for m in messages:
            if isinstance(m, LLMMessage):
                result.append({"role": m.role, "content": m.content})
            elif isinstance(m, dict):
                result.append({"role": m.get("role", "user"),
                               "content": m.get("content", "")})
        return result


# ============================================================
# 讯飞星火客户端 (Spark API)
# ============================================================

class XinghuoClient(LLMClient):
    """科大讯飞星火大模型客户端"""

    def __init__(self, api_key: str, api_secret: str = "",
                 model: str = "spark-lite",
                 base_url: str = "https://spark-api-open.xf-yun.com/v1"):
        super().__init__(model=model)
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url

    def _get_headers(self) -> dict:
        """构建请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def chat(self, messages: list, temperature: float = 0.7,
             max_tokens: int = 4096, **kwargs) -> str:
        """同步对话"""
        import requests
        formatted = self._format_messages(messages)
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": formatted,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = requests.post(url, headers=self._get_headers(),
                             json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"] or ""

    def chat_stream(self, messages: list, temperature: float = 0.7,
                    max_tokens: int = 4096, **kwargs) -> Generator[str, None, None]:
        """流式对话"""
        import requests
        formatted = self._format_messages(messages)
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": formatted,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        resp = requests.post(url, headers=self._get_headers(),
                             json=payload, timeout=120, stream=True)
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                line = line.decode("utf-8").strip()
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta:
                            yield delta["content"]
                    except json.JSONDecodeError:
                        continue

    def test_connection(self) -> Dict[str, Any]:
        """测试星火 API 连接"""
        try:
            resp = self.chat([LLMMessage(role="user", content="你好，请回复'连接成功'")],
                             max_tokens=10)
            return {"valid": True, "message": "讯飞星火连接成功", "model": self.model}
        except Exception as e:
            msg = str(e)
            if "401" in msg or "403" in msg:
                return {"valid": False, "message": "API Key 或 Secret 无效", "model": self.model}
            if "timeout" in msg.lower():
                return {"valid": False, "message": "连接超时，请检查网络", "model": self.model}
            return {"valid": False, "message": f"连接失败: {msg[:100]}", "model": self.model}

    def _format_messages(self, messages: list) -> list:
        """消息格式转换"""
        result = []
        for m in messages:
            if isinstance(m, LLMMessage):
                result.append({"role": m.role, "content": m.content})
            elif isinstance(m, dict):
                result.append({"role": m.get("role", "user"),
                               "content": m.get("content", "")})
        return result


# ============================================================
# 工厂函数 & 全局单例
# ============================================================

_global_config: Optional[LLMConfig] = None
_global_client: Optional[LLMClient] = None


def get_config() -> LLMConfig:
    """获取全局配置"""
    global _global_config
    if _global_config is None:
        _global_config = LLMConfig.load()
    return _global_config


def init_client(provider: str = "", api_key: str = "",
                api_secret: str = "", **kwargs) -> LLMClient:
    """初始化/切换 LLM 客户端"""
    global _global_client, _global_config
    cfg = get_config()

    if provider:
        cfg.active_provider = provider
    if api_key:
        if cfg.active_provider == "deepseek":
            cfg.deepseek_api_key = api_key
        else:
            cfg.xinghuo_api_key = api_key
    if api_secret:
        cfg.xinghuo_api_secret = api_secret

    for k, v in kwargs.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    cfg.save()

    _global_client = _create_client(cfg)
    return _global_client


def _create_client(cfg: LLMConfig) -> LLMClient:
    """根据配置创建对应客户端"""
    if cfg.active_provider == "deepseek":
        return DeepSeekClient(
            api_key=cfg.deepseek_api_key,
            model=cfg.deepseek_model,
            base_url=cfg.deepseek_base_url,
        )
    else:
        return XinghuoClient(
            api_key=cfg.xinghuo_api_key,
            api_secret=cfg.xinghuo_api_secret,
            model=cfg.xinghuo_model,
            base_url=cfg.xinghuo_base_url,
        )


def get_client() -> LLMClient:
    """获取当前活跃的 LLM 客户端"""
    global _global_client
    if _global_client is None:
        _global_client = _create_client(get_config())
    return _global_client


def reset_client():
    """重置客户端"""
    global _global_client
    _global_client = None


def is_client_ready() -> bool:
    """检查是否有可用的 API Key"""
    cfg = get_config()
    if cfg.active_provider == "deepseek":
        return bool(cfg.deepseek_api_key)
    return bool(cfg.xinghuo_api_key)


def test_api_key(api_key: str, provider: str = "deepseek",
                 api_secret: str = "") -> Dict[str, Any]:
    """测试 API Key 是否有效"""
    if provider == "deepseek":
        client = DeepSeekClient(api_key=api_key)
    else:
        client = XinghuoClient(api_key=api_key, api_secret=api_secret)
    return client.test_connection()


def get_available_models(provider: str) -> list:
    """获取指定 provider 的可用模型列表"""
    models = {
        "deepseek": ["deepseek-chat", "deepseek-reasoner"],
        "xinghuo": ["spark-lite", "spark-pro", "spark-max", "spark-4.0-ultra"],
    }
    return models.get(provider, [])
