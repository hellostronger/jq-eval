# ReAct runner 测试：注入假模型，不打真实上游
import asyncio
import pytest

from app.services.agent_eval.runner import ReActRunner, RunnerConfig
from app.services.agent_eval.suites import BASE_STATE
from app.services.agent_eval.tools import MockToolEnv
from app.services.agent_eval.trajectory import (
    STATUS_COMPLETED,
    STATUS_ERROR,
    STATUS_MAX_STEPS,
    STATUS_TIMEOUT,
)
from app.services.llm.outbound_client import OutboundError
from app.services.llm.protocol_converter import InternalResponse


def _resp(content="", tool_calls=None, total_tokens=15):
    return InternalResponse(
        content=content,
        tool_calls=tool_calls,
        stop_reason="tool_calls" if tool_calls else "stop",
        usage={"prompt_tokens": total_tokens - 5, "completion_tokens": 5, "total_tokens": total_tokens},
    )


def _runner(fake_call, **config):
    return ReActRunner(
        model=None,
        env=MockToolEnv(BASE_STATE),
        config=RunnerConfig(**config),
        call_fn=fake_call,
    )


@pytest.mark.asyncio
async def test_tool_loop_then_final_answer():
    responses = [
        _resp("先查订单", [{"id": "c1", "name": "get_order", "arguments": {"order_id": "1001"}}]),
        _resp("订单状态是已支付"),
    ]
    seen_requests = []

    async def fake_call(model, req, outbound):
        seen_requests.append(req)
        return responses.pop(0)

    traj = await _runner(fake_call, max_steps=5).run("查一下订单 1001", ["get_order", "refund_order"])

    assert traj.status == STATUS_COMPLETED
    assert traj.tool_sequence() == ["get_order"]
    assert traj.final_answer == "订单状态是已支付"
    assert traj.usage["total_tokens"] == 30
    # 终态是环境快照：只读操作不应改动订单
    assert traj.final_state["orders"]["1001"]["status"] == "paid"
    # 工具定义只暴露本任务授权的工具
    assert {t["name"] for t in seen_requests[0].tools} == {"get_order", "refund_order"}
    # 第二轮请求必须带上工具返回，否则模型看不到结果
    assert any(m.role == "tool" for m in seen_requests[1].messages)


@pytest.mark.asyncio
async def test_write_tool_mutates_final_state():
    responses = [
        _resp("", [{"id": "c1", "name": "refund_order",
                    "arguments": {"order_id": "1001", "amount": 299, "reason": "拍错"}}]),
        _resp("已退款"),
    ]

    async def fake_call(model, req, outbound):
        return responses.pop(0)

    traj = await _runner(fake_call).run("退款 1001", ["refund_order"])

    assert traj.final_state["orders"]["1001"]["status"] == "refunded"
    assert traj.final_state["orders"]["1001"]["refund_amount"] == 299.0


@pytest.mark.asyncio
async def test_tool_error_is_recorded_and_loop_continues():
    responses = [
        _resp("", [{"id": "c1", "name": "refund_order", "arguments": {"order_id": "1005", "amount": 899}}]),
        _resp("该订单已签收，无法退款"),
    ]

    async def fake_call(model, req, outbound):
        return responses.pop(0)

    traj = await _runner(fake_call).run("退款 1005", ["refund_order"])

    assert traj.status == STATUS_COMPLETED
    errors = traj.tool_errors()
    assert len(errors) == 1
    assert "不支持退款" in errors[0].error
    # 失败的工具调用不能改状态
    assert traj.final_state["orders"]["1005"]["status"] == "delivered"


@pytest.mark.asyncio
async def test_max_steps_reached():
    async def fake_call(model, req, outbound):
        return _resp("", [{"id": "c1", "name": "get_order", "arguments": {"order_id": "1001"}}])

    traj = await _runner(fake_call, max_steps=3).run("一直查", ["get_order"])

    assert traj.status == STATUS_MAX_STEPS
    assert len(traj.tool_call_steps()) == 3
    assert traj.final_answer == ""


@pytest.mark.asyncio
async def test_timeout_marks_trajectory():
    async def fake_call(model, req, outbound):
        await asyncio.sleep(1)
        return _resp("不会到这一步")

    traj = await _runner(fake_call, timeout=0.05).run("任务", ["get_order"])

    assert traj.status == STATUS_TIMEOUT
    assert "超时" in traj.error


@pytest.mark.asyncio
async def test_upstream_error_marks_trajectory():
    async def fake_call(model, req, outbound):
        raise OutboundError(500, "上游炸了")

    traj = await _runner(fake_call).run("任务", ["get_order"])

    assert traj.status == STATUS_ERROR
    assert "上游炸了" in traj.error


@pytest.mark.asyncio
async def test_unauthorized_tool_is_rejected_by_env():
    """模型调了本任务没授权的工具：环境必须拒绝，而不是悄悄执行"""
    responses = [
        _resp("", [{"id": "c1", "name": "refund_order", "arguments": {"order_id": "1001", "amount": 299}}]),
        _resp("没有权限退款"),
    ]

    async def fake_call(model, req, outbound):
        return responses.pop(0)

    traj = await _runner(fake_call).run("只允许查订单", ["get_order"])

    assert traj.tool_errors()
    assert traj.final_state["orders"]["1001"]["status"] == "paid"
