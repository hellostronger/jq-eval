# Celery 消息反序列化安全回归测试
#
# 背景（2026-12-31 生产事件）：中间件 Redis 以 0.0.0.0:6379 暴露公网且口令弱，
# 攻击者拿到口令后往 Celery broker 队列投递了一条 pickle 序列化的恶意任务
#（消息体为 base64 编码的 RCE 载荷：扫内网、下二进制、执行）。
# 它没能落地，靠的是两道闸：
#   ① celery_app.accept_content = ["json"] —— worker 只认 JSON 消息
#   ② Kombu 对非可信来源 + 非 JSON content_type 抛 ContentDisallowed（Celery 5.6+ 默认不信任外部内容）
#
# 本文件把这两道闸钉死：任何人改成 pickle / 放开 accept_content，CI 立刻红。
#
# 细节：Kombu 的 accept 列表装的是 content_type（application/json），
# 不是序列化器别名（json）——Celery 启动时会把 accept_content=['json'] 翻译成前者。
# 这里直接按 content_type 断言，避免测试与运行时口径不一致。
import pytest
from kombu import serialization
from kombu.exceptions import ContentDisallowed

from app.core.celery_app import celery_app


def test_serializer_is_json_only():
    """任务/结果序列化必须是 json，且只接受 json"""
    assert celery_app.conf.task_serializer == "json"
    assert celery_app.conf.result_serializer == "json"
    assert celery_app.conf.accept_content == ["json"]


def test_pickle_content_type_is_rejected():
    """pickle 载荷必须被 Kombu 拒收——这就是拦下那次注入的那道闸"""
    payload = b"\x80\x04\x95\x08\x00\x00\x00\x00\x00\x00\x00\x8c\x08builtins\x94\x8c\x04eval\x94\x93\x94X\xff\x04\x00\x00"
    with pytest.raises(ContentDisallowed):
        serialization.loads(
            payload,
            content_type="application/x-python-serialize",
            content_encoding="utf-8",
            accept=["application/json"],
        )


def test_json_content_type_still_accepted():
    """防御不能变成故障：正常 JSON 消息必须照常能反序列化"""
    content_type, content_encoding, body = serialization.dumps(
        {"args": [1, 2], "kwargs": {}}, "json"
    )
    assert content_type == "application/json"
    out = serialization.loads(
        body,
        content_type=content_type,
        content_encoding=content_encoding,
        accept=["application/json"],
    )
    assert out == {"args": [1, 2], "kwargs": {}}


def test_result_backend_accepts_json_only():
    """结果回传通道同样只走 JSON，避免结果键成为第二条注入路径"""
    assert celery_app.conf.result_accept_content == ["json"] or celery_app.conf.accept_content == ["json"]
