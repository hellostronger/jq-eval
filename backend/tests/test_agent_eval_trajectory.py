# Agent 轨迹规范化测试
import pytest

from app.services.agent_eval.trajectory import (
    STEP_FINAL,
    STEP_THOUGHT,
    STEP_TOOL_CALL,
    STEP_TOOL_RESULT,
    from_actions,
    from_function_calls,
    from_record,
    from_steps,
    normalize_anthropic_messages,
    normalize_messages,
    normalize_openai_messages,
)


def test_openai_messages_to_steps():
    messages = [
        {"role": "user", "content": "帮我退款"},
        {"role": "assistant", "content": "先查订单",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "get_order", "arguments": '{"order_id": "1001"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_order", "content": '{"status": "paid"}'},
        {"role": "assistant", "content": "已退款"},
    ]
    traj = normalize_openai_messages(messages)

    assert [s.step_type for s in traj.steps] == [
        STEP_THOUGHT, STEP_TOOL_CALL, STEP_TOOL_RESULT, STEP_FINAL
    ]
    assert traj.tool_sequence() == ["get_order"]
    assert traj.steps[1].tool_args == {"order_id": "1001"}
    assert traj.steps[2].tool_result == {"status": "paid"}
    assert traj.final_answer == "已退款"


def test_openai_tool_args_invalid_json_kept_raw():
    messages = [
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "calculate", "arguments": "1+1"}}]},
    ]
    traj = normalize_openai_messages(messages)
    assert traj.steps[0].tool_args == {"_raw": "1+1"}


def test_anthropic_messages_to_steps():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "查订单"}]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "好的"},
            {"type": "tool_use", "id": "t1", "name": "get_order", "input": {"order_id": "1001"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": '{"status": "paid"}'}]},
        ]},
    ]
    traj = normalize_anthropic_messages(messages)

    assert traj.tool_sequence() == ["get_order"]
    pairs = traj.paired_tool_calls()
    assert len(pairs) == 1
    call, result = pairs[0]
    assert call.tool_name == "get_order"
    assert result is not None and result.tool_result == {"status": "paid"}


def test_normalize_messages_autodetects_protocol():
    anthropic = [{"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "get_order", "input": {}}]}]
    openai = [{"role": "assistant", "tool_calls": [
        {"id": "c1", "function": {"name": "get_order", "arguments": "{}"}}]}]

    assert normalize_messages(anthropic).tool_sequence() == ["get_order"]
    assert normalize_messages(openai).tool_sequence() == ["get_order"]


def test_tool_errors_detects_error_payload():
    traj = from_steps([
        {"idx": 0, "step_type": "tool_call", "tool_name": "refund_order", "tool_args": {}},
        {"idx": 1, "step_type": "tool_result", "tool_name": "refund_order",
         "tool_result": {"error": "订单状态为 delivered，不支持退款"}},
    ])
    errors = traj.tool_errors()
    assert len(errors) == 1
    assert "不支持退款" in errors[0].tool_result["error"]


def test_from_actions_tau_bench_style():
    traj = from_actions(
        [{"name": "get_order", "kwargs": {"order_id": "1001"}}],
        [{"status": "paid"}],
    )
    assert traj.tool_sequence() == ["get_order"]
    assert traj.steps[1].tool_result == {"status": "paid"}


def test_from_function_calls_bfcl_style():
    traj = from_function_calls([
        {"name": "get_order", "arguments": {"order_id": "1001"}},
        {"function": {"name": "refund_order", "arguments": '{"order_id": "1001"}'}},
    ])
    assert traj.tool_sequence() == ["get_order", "refund_order"]


def test_from_record_dispatch_and_metadata():
    record = {
        "messages": [{"role": "assistant", "content": "完成"}],
        "final_state": {"orders": {}},
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
        "status": "completed",
    }
    traj = from_record(record)
    assert traj.final_answer == "完成"
    assert traj.usage["total_tokens"] == 15
    assert traj.final_state == {"orders": {}}


def test_from_record_rejects_unknown_shape():
    with pytest.raises(ValueError):
        from_record({"foo": "bar"})


def test_paired_tool_calls_falls_back_to_order():
    """外部日志常缺 tool_call_id，应按顺序配对而不是配不上"""
    traj = from_steps([
        {"idx": 0, "step_type": "tool_call", "tool_name": "a"},
        {"idx": 1, "step_type": "tool_call", "tool_name": "b"},
        {"idx": 2, "step_type": "tool_result", "tool_name": "a", "tool_result": {"r": 1}},
        {"idx": 3, "step_type": "tool_result", "tool_name": "b", "tool_result": {"r": 2}},
    ])
    pairs = traj.paired_tool_calls()
    assert pairs[0][1].tool_result == {"r": 1}
    assert pairs[1][1].tool_result == {"r": 2}
