# Agent 评测 mock 工具环境测试
import pytest

from app.services.agent_eval.suites import BASE_STATE, load_suite_tasks, list_suites, validate_task
from app.services.agent_eval.tools import MockToolEnv, ToolError, deep_merge, safe_calc


def _env():
    return MockToolEnv(BASE_STATE)


def test_refund_order_updates_state():
    env = _env()
    result = env.call("refund_order", {"order_id": "1001", "amount": 299, "reason": "拍错"})
    assert result["ok"] is True
    assert env.state["orders"]["1001"]["status"] == "refunded"
    assert env.state["orders"]["1001"]["refund_amount"] == 299.0
    assert len(env.state["refunds"]) == 1


def test_refund_rejects_delivered_order():
    env = _env()
    with pytest.raises(ToolError) as exc:
        env.call("refund_order", {"order_id": "1005", "amount": 899})
    assert "不支持退款" in str(exc.value)


def test_refund_rejects_amount_over_limit():
    env = _env()
    with pytest.raises(ToolError):
        env.call("refund_order", {"order_id": "1001", "amount": 999})


def test_missing_required_arg():
    env = _env()
    with pytest.raises(ToolError) as exc:
        env.call("get_order", {})
    assert "缺少必填参数" in str(exc.value)


def test_unknown_tool_rejected():
    env = _env()
    with pytest.raises(ToolError):
        env.call("rm_rf", {})


def test_create_meeting_conflict():
    env = _env()
    with pytest.raises(ToolError) as exc:
        env.call("create_meeting", {"user_id": "u1", "date": "2026-01-05", "time": "10:00", "title": "客户来访"})
    assert "冲突" in str(exc.value)


def test_create_meeting_writes_calendar():
    env = _env()
    env.call("create_meeting", {"user_id": "u1", "date": "2026-01-05", "time": "15:00", "title": "需求评审"})
    assert "15:00 需求评审" in env.state["calendar"]["u1"]["2026-01-05"]


def test_cancel_meeting_removes_entry():
    env = _env()
    env.call("cancel_meeting", {"user_id": "u2", "date": "2026-01-05", "time": "14:00"})
    assert env.state["calendar"]["u2"]["2026-01-05"] == []


def test_search_kb_chinese_query():
    """中文查询没有空格，必须能命中「退款政策」这类文档"""
    env = _env()
    results = env.call("search_kb", {"query": "退货政策"})
    assert results
    assert any("退款" in doc["title"] or "会员" in doc["title"] for doc in results)


def test_safe_calc_blocks_code_execution():
    assert safe_calc("(299+158)*0.9") == pytest.approx(411.3)
    with pytest.raises(ToolError):
        safe_calc("__import__('os').system('ls')")
    with pytest.raises(ToolError):
        safe_calc("1/0")


def test_snapshot_is_deep_copy():
    env = _env()
    snap = env.snapshot()
    env.call("refund_order", {"order_id": "1001", "amount": 299})
    assert snap["orders"]["1001"]["status"] == "paid"


def test_deep_merge_replace_directive():
    merged = deep_merge({"tickets": [{"id": "A"}], "users": {"u1": {"vip": False}}},
                        {"tickets": {"__replace__": [{"id": "B"}]},
                         "users": {"u1": {"vip": True}}})
    assert merged["tickets"] == [{"id": "B"}]
    assert merged["users"]["u1"]["vip"] is True


# ---------------- 内置任务集 ----------------

def test_builtin_suite_loaded():
    suites = list_suites()
    assert any(s["suite"] == "agent_bench_zh_v1" for s in suites)

    tasks = load_suite_tasks("agent_bench_zh_v1")
    assert len(tasks) == 40
    domains = {t["domain"] for t in tasks}
    assert domains == {"order", "customer_service", "kb", "schedule", "data"}
    # 每条任务都必须带初始状态与验收规则
    for task in tasks:
        assert task["initial_state"]["orders"]
        assert task["success_check"]


def test_builtin_suite_expected_tools_are_allowed():
    for task in load_suite_tasks("agent_bench_zh_v1"):
        assert set(task["expected_tools"]) <= set(task["tools"]), task["name"]


def test_validate_task_rejects_unknown_tool():
    with pytest.raises(Exception):
        validate_task({"name": "x", "instruction": "y", "tools": ["no_such_tool"],
                       "success_check": {"type": "no_tool_error"}})


def test_validate_task_requires_success_check():
    with pytest.raises(Exception):
        validate_task({"name": "x", "instruction": "y", "tools": ["get_order"]})
