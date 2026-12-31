# Coze 适配器
import asyncio
import httpx
import time
import json
import logging
from typing import Optional, List, Dict, Any
from .base import BaseRAGAdapter, RAGResponse
from app.core.exceptions import format_error

logger = logging.getLogger(__name__)


class CozeAdapter(BaseRAGAdapter):
    """Coze RAG系统适配器 (字节跳动)"""

    system_type = "coze"
    display_name = "Coze"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # 支持 api_endpoint 或 api_url
        self.api_url = (config.get("api_endpoint") or config.get("api_url", "https://api.coze.cn/v3")).rstrip("/")
        self.access_token = config.get("access_token", "")
        self.bot_id = config.get("bot_id", "")

    async def query(
        self,
        question: str,
        contexts: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        **kwargs
    ) -> RAGResponse:
        """查询Coze Bot

        Coze v3 的非流式 /chat 只返回 chat 元数据，回答要再调
        /chat/retrieve 轮询到 completed，然后 /chat/message/list 取 answer。
        直接读 data.messages 会永远拿到空回答。
        """
        start_time = time.time()

        try:
            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json",
                # 网关按字符串解析大整数，避免 chat_id 精度丢失
                "Agw-Js-Conv": "str",
            }

            payload = {
                "bot_id": self.bot_id,
                "user_id": kwargs.get("user_id", "eval-user"),
                "stream": False,
                "auto_save_history": True,
                "additional_messages": [
                    {
                        "role": "user",
                        "content": question,
                        "content_type": "text"
                    }
                ]
            }
            if conversation_id:
                payload["conversation_id"] = conversation_id

            async with httpx.AsyncClient(timeout=self.llm_timeout) as client:
                response = await client.post(
                    f"{self.api_url}/chat",
                    headers=headers,
                    params={"conversation_id": conversation_id} if conversation_id else None,
                    json=payload
                )
                response.raise_for_status()
                data = response.json()

                if data.get("code") not in (None, 0):
                    raise RuntimeError(f"Coze 返回 code={data.get('code')}: {data.get('msg')}")

                chat_data = data.get("data", {}) or {}
                chat_id = chat_data.get("id")
                conv_id = chat_data.get("conversation_id") or conversation_id
                status = str(chat_data.get("status") or "").lower()

                deadline = time.time() + float(self.config.get("poll_timeout") or 180.0)
                while chat_id and status not in ("completed", "failed", "canceled", "required_action"):
                    if time.time() >= deadline:
                        raise TimeoutError(
                            f"Coze 对话轮询超时，最后状态: {status or 'unknown'}"
                        )
                    await asyncio.sleep(float(self.config.get("poll_interval") or 1.0))
                    retrieved = await client.get(
                        f"{self.api_url}/chat/retrieve",
                        headers=headers,
                        params={"conversation_id": conv_id, "chat_id": chat_id},
                    )
                    retrieved.raise_for_status()
                    status = str(
                        (retrieved.json().get("data") or {}).get("status") or status
                    ).lower()

                messages: List[Dict[str, Any]] = []
                if chat_id:
                    listed = await client.get(
                        f"{self.api_url}/chat/message/list",
                        headers=headers,
                        params={"conversation_id": conv_id, "chat_id": chat_id},
                    )
                    listed.raise_for_status()
                    messages = listed.json().get("data") or []

            response_time = time.time() - start_time
            answer = ""
            ref_contexts: List[str] = []
            for message in messages:
                if message.get("type") == "answer" and message.get("content"):
                    answer = message["content"]
                elif message.get("type") == "knowledge" and message.get("content"):
                    ref_contexts.append(message["content"])

            return RAGResponse(
                answer=answer,
                contexts=ref_contexts,
                response_time=response_time,
                metadata={"status": status, "messages": messages},
                success=status not in ("failed", "canceled"),
                error=(
                    None
                    if status not in ("failed", "canceled")
                    else f"Coze 对话状态: {status}"
                ),
            )

        except Exception as e:
            response_time = time.time() - start_time
            return RAGResponse(
                answer="",
                response_time=response_time,
                error=format_error(e),
                success=False
            )

    async def query_stream(
        self,
        question: str,
        contexts: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        **kwargs
    ) -> RAGResponse:
        """流式查询Coze Bot，返回首token延迟"""
        start_time = time.time()
        first_token_time = None

        try:
            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json"
            }

            payload = {
                "bot_id": self.bot_id,
                "user_id": kwargs.get("user_id", "eval-user"),
                "stream": True,
                "auto_save_history": True,
                "additional_messages": [
                    {
                        "role": "user",
                        "content": question,
                        "content_type": "text"
                    }
                ]
            }

            if conversation_id:
                payload["conversation_id"] = conversation_id

            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream("POST", f"{self.api_url}/chat", headers=headers, json=payload) as response:
                    response.raise_for_status()
                    answer_chunks = []
                    contexts = []

                    async for line in response.aiter_lines():
                        # 标准 SSE 帧为 "data:{...}"，必须先剥前缀再解析；
                        # 直接 json.loads(整行) 必然抛错被吞，答案恒为空
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            data = json.loads(payload_str)
                            # Coze流式响应处理
                            event = data.get("event")
                            if event == "message":
                                msg_data = data.get("data", {})
                                if msg_data.get("type") == "answer":
                                    content = msg_data.get("content", "")
                                    if content:
                                        if first_token_time is None:
                                            first_token_time = time.time() - start_time
                                        answer_chunks.append(content)
                            elif event == "done":
                                break
                        except json.JSONDecodeError:
                            continue

                    response_time = time.time() - start_time
                    answer = "".join(answer_chunks)

                    return RAGResponse(
                        answer=answer,
                        contexts=contexts,
                        response_time=response_time,
                        first_token_latency=first_token_time,
                        metadata={"streaming": True},
                        success=True
                    )

        except Exception as e:
            response_time = time.time() - start_time
            return RAGResponse(
                answer="",
                response_time=response_time,
                first_token_latency=first_token_time,
                error=format_error(e),
                success=False
            )

    async def health_check(self) -> bool:
        """健康检查"""
        return await self._http_health_check(
            "GET", f"{self.api_url}/bots/{self.bot_id}",
            headers={"Authorization": f"Bearer {self.access_token}"},
        )

    async def get_conversations(
        self,
        page: int = 1,
        page_size: int = 20
    ) -> List[Dict[str, Any]]:
        """获取对话列表"""
        try:
            headers = {
                "Authorization": f"Bearer {self.access_token}",
                "Content-Type": "application/json"
            }

            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(
                    f"{self.api_url}/conversations",
                    headers=headers,
                    params={
                        "bot_id": self.bot_id,
                        "page": page,
                        "page_size": page_size
                    }
                )
                response.raise_for_status()
                data = response.json()

                return data.get("data", {}).get("conversations", [])
        except Exception as e:
            logger.warning(f"获取 Coze 会话列表失败: {e}")
            return []