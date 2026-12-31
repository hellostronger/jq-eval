"""LLM 协议端点与请求头（单一事实来源）

背景：出站代理（outbound_client）与直连适配器（direct_llm_adapter）都要拼上游 URL。
两处各写一份的后果是——代理支持 Anthropic 协议，直连却只会拼 OpenAI 的
/chat/completions，于是同一个 Anthropic 模型「代理能调、压测调不通」，
而且这个分叉只有等真跑一次压测才会暴露。协议差异收敛到这里，两个调用方都从这里取。
"""
from typing import Dict

# Anthropic API 版本头（Messages API 必带）
ANTHROPIC_VERSION = "2023-06-01"


def anthropic_messages_url(endpoint: str) -> str:
    """Anthropic Messages API URL：endpoint 已含 /v1 时智能拼接"""
    endpoint = (endpoint or "").rstrip("/")
    if endpoint.endswith("/v1"):
        return f"{endpoint}/messages"
    return f"{endpoint}/v1/messages"


def anthropic_headers(api_key: str) -> Dict[str, str]:
    """Anthropic 请求头：x-api-key + 版本头"""
    return {
        "Content-Type": "application/json",
        "x-api-key": api_key or "",
        "anthropic-version": ANTHROPIC_VERSION,
    }


def openai_chat_url(endpoint: str, model_name: str, provider: str = "openai") -> str:
    """OpenAI 兼容 Chat Completions URL（Azure 走 deployments 路径）"""
    endpoint = (endpoint or "").rstrip("/")
    if provider == "azure":
        return f"{endpoint}/deployments/{model_name}/chat/completions?api-version=2024-02-01"
    return f"{endpoint}/chat/completions"


def openai_headers(api_key: str, provider: str = "openai") -> Dict[str, str]:
    """OpenAI 兼容请求头（Azure 用 api-key，其余用 Bearer）"""
    headers = {"Content-Type": "application/json"}
    if provider == "azure":
        headers["api-key"] = api_key or ""
    else:
        headers["Authorization"] = f"Bearer {api_key or ''}"
    return headers
