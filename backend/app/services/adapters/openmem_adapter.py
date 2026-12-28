# 开源记忆框架适配器（mem0 / mem0-hybrid / langmem / 词面基线）
#
# 为什么要它：jq-eval 要能在同一套指标下比较「不同记忆框架」，
# 但 jq-eval 的 Python venv 里没有 mem0 / qdrant-client，
# 且 mem0 1.0.0 与 2.2.1 的依赖互不冲突（后者装在独立 venv）。
# 所以框架侧放在 jq-memory 仓库里（benchmarks/openmem-bridge.mjs），
# 这里只做一个 HTTP 客户端。
#
# 公平性口径（与 jq_memory 适配器完全对齐）：
#   1. 同一个 reader LLM：同一份 llm_model_id、同一 temperature/max_tokens；
#   2. 同一段 system prompt：与 jq_memory 适配器逐字相同；
#   3. 同一块渲染：桥接服务用 @jq-memory/core 的 renderMemoryBlock（lean 样式），
#      预算裁剪也用 core 的 estimateTokens(content)+16 口径；
#   4. 同一份向量：桥接服务与 jq-memory 服务端指向同一个嵌入端点；
#   5. retrieval_ids 用 source_event（dia_id / session_id），
#      与数据集的 target_chunk_ids 对齐，检索层指标口径一致。
import time
from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx

from .base import BaseRAGAdapter, RAGResponse
from .jq_memory_adapter import (
    DEFAULT_SYSTEM_PROMPT,
    _answerer_settings,
    _chat_url,
)


def _normalize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(config or {})
    cfg["base_url"] = str(
        cfg.get("base_url") or cfg.get("api_endpoint") or "http://127.0.0.1:8792"
    ).rstrip("/")
    cfg["system"] = str(cfg.get("system") or cfg.get("framework") or "lexical-baseline")
    cfg["scope"] = cfg.get("scope") or "project:jq-memory"
    cfg["top_k"] = int(cfg.get("top_k") or 12)
    cfg["budget_tokens"] = int(cfg.get("budget_tokens") or 1600)
    cfg["pool"] = int(cfg.get("pool") or max(cfg["top_k"] * 4, 64))
    # 闭卷兜底：与 jq_memory 适配器同口径（无召回时仍然让 reader 作答）
    cfg["closed_book_fallback"] = bool(cfg.get("closed_book_fallback"))
    return cfg


async def prepare_openmem_config(
    connection_config: Dict[str, Any],
    db,
) -> Dict[str, Any]:
    """把 connection_config 里的 llm_model_id 解析成答题 LLM 的连接信息。

    与 direct_llm / jq_memory 同一套约定：模型密钥只存在 jq-eval 的 Model 表里，
    connection_config 不保存明文 Key。
    """
    cfg = _normalize_config(connection_config)
    llm_model_id = cfg.get("llm_model_id")
    if not llm_model_id:
        return cfg

    try:
        from sqlalchemy import select
        from app.models import Model

        result = await db.execute(select(Model).where(Model.id == UUID(str(llm_model_id))))
        model = result.scalar_one_or_none()
        if not model:
            return cfg

        params = model.params or {}
        cfg["answer_base_url"] = model.endpoint or cfg.get("answer_base_url") or ""
        cfg["answer_api_key"] = model.api_key_encrypted or cfg.get("answer_api_key") or ""
        cfg["answer_model"] = model.model_name or model.name
        cfg["answer_provider"] = model.provider or cfg.get("answer_provider") or "openai"
        cfg["answer_temperature"] = (
            cfg.get("temperature") if cfg.get("temperature") is not None else params.get("temperature", 0)
        )
        cfg["answer_max_tokens"] = (
            cfg.get("max_tokens") if cfg.get("max_tokens") is not None else params.get("max_tokens", 1024)
        )
    except Exception:
        # 解析失败保留原配置，由调用方在 query 时给出可读错误
        pass
    return cfg


class OpenMemAdapter(BaseRAGAdapter):
    """开源记忆框架适配器（经桥接服务）"""

    system_type = "openmem"
    display_name = "开源记忆框架（mem0 / langmem / 词面基线）"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.cfg = _normalize_config(config)

    async def _setup(self, scope: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        payload = {
            "system": self.cfg["system"],
            "scope": scope,
            "items": items,
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            resp = await client.post(self.cfg["base_url"] + "/v1/setup", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def _recall(self, question: str, scope: Optional[str] = None) -> Dict[str, Any]:
        payload = {
            "system": self.cfg["system"],
            "scope": scope or self.cfg["scope"],
            "query": question,
            "top_k": self.cfg["top_k"],
            "budget_tokens": self.cfg["budget_tokens"],
            "pool": self.cfg["pool"],
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(min(self.llm_timeout, 120.0), connect=10.0)) as client:
            resp = await client.post(self.cfg["base_url"] + "/v1/recall", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def _answer(self, question: str, block: str) -> Dict[str, Any]:
        """答题路径与 jq_memory 适配器逐字一致：同模型、同 prompt、同参数。"""
        settings = _answerer_settings(self.cfg)
        if not settings["base_url"] or not settings["model"]:
            raise ValueError(
                "开源框架适配器缺少答题 LLM 配置：请在连接配置里选择 LLM 模型（llm_model_id）"
            )
        if not settings["api_key"]:
            raise ValueError(
                f"答题 LLM「{settings['model']}」缺少 API Key，请在「模型配置」中补全后重试"
            )
        system_prompt = str(self.cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
        messages = [{"role": "system", "content": system_prompt}]
        if block:
            messages.append({"role": "user", "content": f"{block}\n\n问题：{question}"})
        else:
            messages.append({"role": "user", "content": f"记忆里没有任何相关内容。\n\n问题：{question}"})
        body: Dict[str, Any] = {
            "model": settings["model"],
            "messages": messages,
            "temperature": settings["temperature"],
            "max_tokens": settings["max_tokens"],
        }
        headers = {"content-type": "application/json"}
        if settings["provider"] == "azure":
            headers["api-key"] = settings["api_key"]
        else:
            headers["authorization"] = f"Bearer {settings['api_key']}"
        async with httpx.AsyncClient(timeout=httpx.Timeout(self.llm_timeout, connect=10.0)) as client:
            url = _chat_url(settings["base_url"], settings["provider"], settings["model"])
            resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        answer = ""
        if choices:
            answer = (choices[0].get("message") or {}).get("content") or ""
        raw_usage = data.get("usage") or {}
        usage = {
            key: int(raw_usage[key])
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(raw_usage.get(key), (int, float)) and not isinstance(raw_usage.get(key), bool)
        }
        return {"answer": answer.strip(), "usage": usage or None}

    async def query(
        self,
        question: str,
        contexts: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        **kwargs: Any,
    ) -> RAGResponse:
        start_time = time.time()
        try:
            scope = kwargs.get("scope") or self.cfg["scope"]
            recall_data = await self._recall(question, scope=scope)
            entries = recall_data.get("entries") or []
            contexts_out: List[str] = [str(e.get("content") or "") for e in entries]
            retrieval_ids: List[str] = []
            scores: List[Dict[str, Any]] = []
            for entry in entries:
                rid = entry.get("sourceEvent") or entry.get("source_event") or entry.get("id")
                if rid is not None:
                    retrieval_ids.append(str(rid))
                scores.append(
                    {
                        "id": entry.get("id"),
                        "score": entry.get("score"),
                        "scope": entry.get("scope"),
                    }
                )
            seen = set()
            retrieval_ids = [x for x in retrieval_ids if not (x in seen or seen.add(x))]

            answer_error: Optional[str] = None
            usage = None
            if not entries and not self.cfg.get("closed_book_fallback"):
                answer = str(self.cfg.get("empty_answer") or "No information available.")
            else:
                block = recall_data.get("block") or (
                    "\n".join(f"- {c}" for c in contexts_out) if entries else ""
                )
                try:
                    answered = await self._answer(question, block)
                    answer = answered["answer"]
                    usage = answered.get("usage")
                except Exception as exc:
                    answer = ""
                    answer_error = self.error_message(exc)

            trace = {
                "source": "openmem",
                "system": self.cfg["system"],
                "scores": scores,
                "used_tokens": recall_data.get("used_tokens"),
                "budget_tokens": recall_data.get("budget_tokens"),
                "truncated": recall_data.get("truncated"),
                "candidates": recall_data.get("candidates"),
                "scope": scope,
            }
            return RAGResponse(
                answer=answer,
                contexts=contexts_out,
                retrieval_ids=retrieval_ids,
                metadata={"scope": scope, "usage": usage, "system": self.cfg["system"]},
                trace=trace,
                response_time=time.time() - start_time,
                token_usage=usage,
                success=answer_error is None,
                error=answer_error,
            )
        except Exception as exc:
            return RAGResponse(
                answer="",
                response_time=time.time() - start_time,
                error=self.error_message(exc),
                success=False,
            )

    async def query_stream(
        self,
        question: str,
        contexts: Optional[List[str]] = None,
        conversation_id: Optional[str] = None,
        **kwargs: Any,
    ) -> RAGResponse:
        response = await self.query(question, contexts, conversation_id, **kwargs)
        response.first_token_latency = response.response_time
        return response

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(self.cfg["base_url"] + "/v1/health")
                return resp.status_code == 200
        except Exception:
            return False


async def ingest_openmem_seed(
    config: Dict[str, Any],
    items: List[Dict[str, Any]],
    *,
    scope: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """把一批记忆种子写入开源框架（经桥接服务 setup）。

    item 字段：content（必填）、source_event（用于对齐 target_chunk_ids）。
    """
    cfg = _normalize_config(config)
    if not items:
        return {"written": 0, "failed": 0, "errors": []}

    payload_items = []
    errors: List[str] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or not str(item.get("content") or "").strip():
            errors.append(f"item[{idx}] 缺少 content")
            continue
        payload_items.append(
            {
                "id": str(item.get("id") or item.get("source_event") or f"item-{idx}"),
                "content": str(item["content"]),
                "source_event": item.get("source_event") or item.get("sourceEvent"),
                # 条目自带 scope 优先，与 jq_memory 适配器同一条优先级口径
                "scope": item.get("scope"),
            }
        )
    if not payload_items:
        return {"written": 0, "failed": len(items), "errors": errors[:10]}

    body = {
        "system": cfg["system"],
        "scope": scope or cfg["scope"],
        "items": payload_items,
    }

    own_client = client is None
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
    try:
        resp = await http.post(cfg["base_url"] + "/v1/setup", json=body)
        if resp.status_code == 200:
            data = resp.json()
            return {"written": data.get("written", len(payload_items)), "failed": 0, "errors": []}
        return {
            "written": 0,
            "failed": len(payload_items),
            "errors": [f"HTTP {resp.status_code}: {resp.text[:200]}"],
        }
    except Exception as exc:
        return {
            "written": 0,
            "failed": len(payload_items),
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    finally:
        if own_client:
            await http.aclose()
