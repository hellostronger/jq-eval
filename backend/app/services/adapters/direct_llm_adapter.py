# 直连LLM适配器 - 直接调用LLM（OpenAI 兼容 / Anthropic 双协议）
import httpx
import time
import json
from typing import Optional, List, Dict, Any
from .base import BaseRAGAdapter, RAGResponse
from ..llm.endpoints import (
    anthropic_headers,
    anthropic_messages_url,
    openai_chat_url,
    openai_headers,
)


class DirectLLMAdapter(BaseRAGAdapter):
    """直连LLM适配器 - 直接调用LLM（OpenAI 兼容 / Anthropic Messages）"""

    system_type = "direct_llm"
    display_name = "直连LLM"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # 从配置获取LLM连接信息
        self.api_endpoint = config.get("api_endpoint", "")
        self.api_key = config.get("api_key", "")
        self.model_name = config.get("model_name", "")
        # 可选参数
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens", 2048)
        self.provider = config.get("provider", "openai")  # openai/azure/anthropic/zhipuai等
        # 额外请求参数，顶层透传给LLM API（如关闭思考）
        self.extra_params = dict(config.get("extra_params") or {})

    def _is_anthropic(self) -> bool:
        """是否走 Anthropic Messages 协议"""
        return (self.provider or "").lower() == "anthropic"

    def _get_chat_url(self) -> str:
        """获取上游 API URL（协议差异统一收敛到 endpoints 模块）"""
        if self._is_anthropic():
            return anthropic_messages_url(self.api_endpoint)
        return openai_chat_url(self.api_endpoint, self.model_name, self.provider)

    def _get_headers(self) -> Dict[str, str]:
        """获取请求头"""
        if self._is_anthropic():
            return anthropic_headers(self.api_key)
        return openai_headers(self.api_key, self.provider)

    def _build_request_body(self, messages: List[Dict[str, str]], stream: bool) -> Dict[str, Any]:
        """按协议构造请求体"""
        if self._is_anthropic():
            system_text = next((m["content"] for m in messages if m.get("role") == "system"), None)
            chat = [m for m in messages if m.get("role") != "system"]
            body: Dict[str, Any] = {
                "model": self.model_name,
                "messages": chat,
                "max_tokens": self.max_tokens,
            }
            if system_text:
                body["system"] = system_text
            if self.temperature is not None:
                body["temperature"] = self.temperature
            if stream:
                body["stream"] = True
            body.update(self.extra_params)
            return body

        body = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_params,
        }
        if stream:
            body["stream"] = True
        return body

    @staticmethod
    def _extract_anthropic_text(data: Dict[str, Any]) -> str:
        """从 Anthropic 响应里取正文（跳过 thinking 块，只留 text/tool_use 之外的可见文本）"""
        parts: List[str] = []
        for block in data.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)

    @staticmethod
    def _extract_anthropic_usage(data: Dict[str, Any]) -> Optional[Dict[str, int]]:
        usage = data.get("usage") or {}
        if not usage:
            return None
        prompt = usage.get("input_tokens", 0) or 0
        completion = usage.get("output_tokens", 0) or 0
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    def _build_messages(self, question: str, contexts: Optional[List[str]]) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if contexts:
            context_text = "\n\n".join(contexts)
            messages.append({
                "role": "system",
                "content": f"请根据以下上下文信息回答问题：\n\n{context_text}"
            })
        messages.append({"role": "user", "content": question})
        return messages

    def _missing_key_error(self) -> str:
        return (
            f"API Key 未配置：模型「{self.model_name or '未命名'}」"
            f"（{self.api_endpoint or '未配置地址'}）缺少 API Key，"
            "请在「模型配置」中补全后重试。"
        )

    async def query(
        self,
        question: str,
        contexts: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        **kwargs
    ) -> RAGResponse:
        """查询LLM"""
        start_time = time.time()

        # 空 Key 会拼出 `Authorization: Bearer `，httpx 抛的是
        # "Illegal header value b'Bearer '"，完全看不出该去改哪个模型配置。
        # 提前拦截并给出可定位的提示。
        if not (self.api_key or "").strip():
            return RAGResponse(
                answer="",
                contexts=contexts or [],
                response_time=time.time() - start_time,
                error=self._missing_key_error(),
                success=False,
            )

        try:
            messages = self._build_messages(question, contexts)
            request_body = self._build_request_body(messages, stream=False)

            async with httpx.AsyncClient(timeout=self.llm_timeout) as client:
                response = await client.post(
                    self._get_chat_url(),
                    headers=self._get_headers(),
                    json=request_body
                )
                response.raise_for_status()
                data = response.json()

            response_time = time.time() - start_time

            # 解析响应
            answer = ""
            token_usage = None
            finish_reason = None

            if self._is_anthropic():
                answer = self._extract_anthropic_text(data)
                finish_reason = data.get("stop_reason")
                token_usage = self._extract_anthropic_usage(data)
            elif "choices" in data and len(data["choices"]) > 0:
                choice = data["choices"][0]
                finish_reason = choice.get("finish_reason")
                # 思考型模型（reasoning_content）会把 max_tokens 全部耗在思考上，
                # 此时 finish_reason='length' 且 content 为 None——并非真实答案。
                # 若照单全收就返回空答案 success=True，污染调用结果与评估数据。
                answer = choice.get("message", {}).get("content") or ""

            if not answer.strip():
                return RAGResponse(
                    answer="",
                    contexts=contexts or [],
                    response_time=response_time,
                    error=(
                        f"模型未返回答案内容（finish_reason={finish_reason}）。"
                        "思考型模型的 reasoning_content 可能耗尽了 max_tokens，"
                        "请调大 max_tokens 或改用非思考模型。"
                    ),
                    success=False,
                )

            if token_usage is None and "usage" in data:
                token_usage = {
                    "prompt_tokens": data["usage"].get("prompt_tokens", 0),
                    "completion_tokens": data["usage"].get("completion_tokens", 0),
                    "total_tokens": data["usage"].get("total_tokens", 0)
                }

            return RAGResponse(
                answer=answer,
                contexts=contexts or [],
                response_time=response_time,
                token_usage=token_usage,
                metadata={"model": self.model_name, "provider": self.provider},
                success=True
            )

        except Exception as e:
            response_time = time.time() - start_time
            return RAGResponse(
                answer="",
                response_time=response_time,
                error=self.error_message(e),
                success=False
            )

    async def query_stream(
        self,
        question: str,
        contexts: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        **kwargs
    ) -> RAGResponse:
        """流式查询LLM，返回首token延迟"""
        start_time = time.time()
        first_token_time = None

        if not (self.api_key or "").strip():
            return RAGResponse(
                answer="",
                contexts=contexts or [],
                response_time=time.time() - start_time,
                error=self._missing_key_error(),
                success=False,
            )

        try:
            messages = self._build_messages(question, contexts)
            request_body = self._build_request_body(messages, stream=True)

            answer_chunks: List[str] = []

            async with httpx.AsyncClient(timeout=self.llm_timeout) as client:
                async with client.stream(
                    "POST",
                    self._get_chat_url(),
                    headers=self._get_headers(),
                    json=request_body
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if not line.strip() or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()  # 去掉 "data:" 前缀
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        content = ""
                        if self._is_anthropic():
                            # Anthropic SSE：content_block_delta / delta.type=text_delta
                            delta = data.get("delta") or {}
                            if delta.get("type") == "text_delta":
                                content = delta.get("text", "")
                        elif "choices" in data and len(data["choices"]) > 0:
                            delta = data["choices"][0].get("delta", {})
                            content = delta.get("content", "") or ""

                        if content:
                            if first_token_time is None:
                                first_token_time = time.time() - start_time
                            answer_chunks.append(content)

            response_time = time.time() - start_time
            answer = "".join(answer_chunks)

            if not answer.strip():
                return RAGResponse(
                    answer="",
                    contexts=contexts or [],
                    response_time=response_time,
                    first_token_latency=first_token_time,
                    error="流式响应未产出任何答案内容，思考型模型可能耗尽了 max_tokens。",
                    success=False,
                )

            return RAGResponse(
                answer=answer,
                contexts=contexts or [],
                response_time=response_time,
                first_token_latency=first_token_time,
                metadata={"model": self.model_name, "provider": self.provider, "streaming": True},
                success=True
            )

        except Exception as e:
            response_time = time.time() - start_time
            return RAGResponse(
                answer="",
                response_time=response_time,
                first_token_latency=first_token_time,
                error=self.error_message(e),
                success=False
            )

    async def health_check(self) -> bool:
        """健康检查 - 发送简单测试请求"""
        try:
            request_body = self._build_request_body(
                [{"role": "user", "content": "Hello"}], stream=False
            )
            if not self._is_anthropic():
                request_body.pop("temperature", None)

            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    self._get_chat_url(),
                    headers=self._get_headers(),
                    json=request_body
                )
                return response.status_code == 200
        except Exception:
            return False
