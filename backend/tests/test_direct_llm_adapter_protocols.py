# 直连适配器的双协议回归测试
#
# 真实缺陷（2026-12-31 压测时暴露）：直连适配器只会拼 OpenAI 的 /chat/completions，
# provider=anthropic 的模型压测时全部 404：
#   "404 for url 'https://api.minimax.cn/anthropic/chat/completions'"
# 根因是协议拼法写了两份（代理一份、直连一份），代理支持 Anthropic 而直连不支持。
# 修复：协议差异收敛到 app/services/llm/endpoints.py，两边共用。
import pytest

from app.services.adapters import direct_llm_adapter
from app.services.adapters.direct_llm_adapter import DirectLLMAdapter


class _FakeResponse:
    def __init__(self, payload=None, lines=None):
        self._payload = payload if payload is not None else {}
        self._lines = lines or []
        self.status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeStreamCtx:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return False


class _FakeClient:
    """替换 httpx.AsyncClient：记录请求，返回预设响应"""

    def __init__(self, response, *args, **kwargs):
        self.response = response
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers or {}, "json": json or {}})
        return self.response

    def stream(self, method, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers or {}, "json": json or {}})
        return _FakeStreamCtx(self.response)


def _install(monkeypatch, response):
    created = []

    class _Client(_FakeClient):
        def __init__(self, *args, **kwargs):
            super().__init__(response, *args, **kwargs)
            created.append(self)

    monkeypatch.setattr(direct_llm_adapter.httpx, "AsyncClient", _Client)
    return created


def _anthropic_adapter(**kw):
    cfg = {
        "api_endpoint": "https://api.minimax.cn/anthropic",
        "api_key": "sk-test",
        "model_name": "MiniMax-M4",
        "provider": "anthropic",
        "max_tokens": 512,
    }
    cfg.update(kw)
    return DirectLLMAdapter(cfg)


@pytest.mark.asyncio
async def test_anthropic_uses_messages_api(monkeypatch):
    """anthropic provider 必须打 /v1/messages，且带 x-api-key + 版本头"""
    created = _install(monkeypatch, _FakeResponse({
        "content": [{"type": "text", "text": "ok"}],
        "usage": {"input_tokens": 3, "output_tokens": 2},
        "stop_reason": "end_turn",
    }))
    resp = await _anthropic_adapter().query("hi")
    assert resp.success is True
    assert resp.answer == "ok"

    call = created[0].calls[0]
    assert call["url"] == "https://api.minimax.cn/anthropic/v1/messages"
    assert call["headers"]["x-api-key"] == "sk-test"
    assert call["headers"]["anthropic-version"] == "2023-06-01"
    assert call["json"]["model"] == "MiniMax-M4"
    assert call["json"]["max_tokens"] == 512
    assert call["json"]["messages"] == [{"role": "user", "content": "hi"}]
    # usage 口径对齐 OpenAI 侧
    assert resp.token_usage == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


@pytest.mark.asyncio
async def test_anthropic_endpoint_with_v1_suffix(monkeypatch):
    """endpoint 已含 /v1 时不重复拼 /v1"""
    created = _install(monkeypatch, _FakeResponse({"content": [{"type": "text", "text": "ok"}]}))
    await _anthropic_adapter(api_endpoint="https://example.com/v1").query("hi")
    assert created[0].calls[0]["url"] == "https://example.com/v1/messages"


@pytest.mark.asyncio
async def test_anthropic_system_prompt_moves_to_top_level(monkeypatch):
    """Anthropic 的 system 是顶层字段，不能塞进 messages 里"""
    created = _install(monkeypatch, _FakeResponse({"content": [{"type": "text", "text": "ok"}]}))
    await _anthropic_adapter().query("hi", contexts=["ctx1"])
    body = created[0].calls[0]["json"]
    assert body["system"] == "请根据以下上下文信息回答问题：\n\nctx1"
    assert all(m["role"] != "system" for m in body["messages"])


@pytest.mark.asyncio
async def test_anthropic_thinking_only_block_is_not_success(monkeypatch):
    """只有 thinking 块（思考耗尽 max_tokens）时不得判成功，否则污染评估数据"""
    _install(monkeypatch, _FakeResponse({
        "content": [{"type": "thinking", "thinking": "..."}],
        "stop_reason": "max_tokens",
    }))
    resp = await _anthropic_adapter().query("hi")
    assert resp.success is False
    assert "finish_reason" in resp.error


@pytest.mark.asyncio
async def test_openai_path_unchanged(monkeypatch):
    """OpenAI 兼容路径行为不变（不能为了修 anthropic 弄坏既有链路）"""
    created = _install(monkeypatch, _FakeResponse({
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }))
    resp = await DirectLLMAdapter({
        "api_endpoint": "https://api.example.com/v1",
        "api_key": "sk-openai",
        "model_name": "gpt-4o",
        "provider": "openai",
    }).query("hi")
    assert resp.success is True
    call = created[0].calls[0]
    assert call["url"] == "https://api.example.com/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-openai"
    assert call["json"]["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_anthropic_stream_parses_text_delta(monkeypatch):
    """Anthropic SSE：content_block_delta / text_delta 增量解析"""
    _install(monkeypatch, _FakeResponse(lines=[
        'event: message_start',
        'data: {"type": "message_start"}',
        'event: content_block_delta',
        'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "he"}}',
        'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "llo"}}',
    ]))
    resp = await _anthropic_adapter().query_stream("hi")
    assert resp.success is True
    assert resp.answer == "hello"
    assert resp.first_token_latency is not None


def test_shared_endpoints_module_is_single_source():
    """协议拼法只在 endpoints 模块定义一次，代理与直连共用"""
    from app.services.llm import endpoints
    from app.services.llm import outbound_client
    assert outbound_client._anthropic_messages_url(
        type("M", (), {"endpoint": "https://x.com/anthropic", "model_name": "m"})()
    ) == endpoints.anthropic_messages_url("https://x.com/anthropic")
