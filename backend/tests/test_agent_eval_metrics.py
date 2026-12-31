# Agent 评测指标测试
from app.services.agent_eval.metrics import (
    FAILURE_MODEL_REASONING,
    FAILURE_TIMEOUT,
    FAILURE_TOOL_ERROR,
    aggregate,
    args_match_scores,
    check_success,
    classify_failure,
    evaluate_trajectory,
    parse_attribution,
    step_efficiency,
    tool_selection_scores,
    trajectory_match_scores,
)
from app.services.agent_eval.trajectory import (
    STATUS_TIMEOUT,
    from_steps,
)


def _traj(tool_names, final_state=None, final_answer="", status="completed"):
    steps = []
    for i, name in enumerate(tool_names):
        steps.append({"idx": len(steps), "step_type": "tool_call", "tool_name": name, "tool_args": {}})
        steps.append({"idx": len(steps), "step_type": "tool_result", "tool_name": name, "tool_result": {"ok": True}})
    traj = from_steps(steps)
    traj.final_state = final_state or {}
    traj.final_answer = final_answer
    traj.status = status
    return traj


# ---------------- 成功判定 ----------------

def test_check_success_state_equals():
    traj = _traj([], final_state={"orders": {"1001": {"status": "refunded"}}})
    ok, details = check_success(
        {"type": "state_equals", "path": "orders.1001.status", "value": "refunded"}, traj
    )
    assert ok is True
    assert details[0]["passed"] is True


def test_check_success_numeric_loose_equal():
    """299.0 与 299 必须相等，否则金额类断言会误判"""
    traj = _traj([], final_state={"orders": {"1001": {"refund_amount": 299.0}}})
    ok, _ = check_success(
        {"type": "state_equals", "path": "orders.1001.refund_amount", "value": 299}, traj
    )
    assert ok is True


def test_check_success_all_and_any():
    traj = _traj(["search_kb"], final_answer="30 天无理由退货")
    ok, _ = check_success({"all": [
        {"type": "tool_called", "tool": "search_kb"},
        {"type": "answer_contains", "value": "30"},
    ]}, traj)
    assert ok is True

    ok, _ = check_success({"any": [
        {"type": "answer_contains", "value": "不存在的内容"},
        {"type": "answer_regex", "pattern": r"30\s*天"},
    ]}, traj)
    assert ok is True


def test_check_success_missing_path_fails():
    traj = _traj([], final_state={})
    ok, details = check_success({"type": "state_equals", "path": "orders.9999.status", "value": "paid"}, traj)
    assert ok is False
    assert "path=" in details[0]["detail"]


def test_check_success_unknown_rule_does_not_raise():
    """坏规则只判不通过，不能让整批评测崩掉"""
    traj = _traj([])
    ok, details = check_success({"type": "no_such_rule"}, traj)
    assert ok is False
    assert "未知" in details[0]["detail"]


def test_check_success_no_tool_error():
    traj = from_steps([
        {"idx": 0, "step_type": "tool_call", "tool_name": "refund_order"},
        {"idx": 1, "step_type": "tool_result", "tool_name": "refund_order", "tool_result": {"error": "失败"}},
    ])
    ok, _ = check_success({"type": "no_tool_error"}, traj)
    assert ok is False


# ---------------- 轨迹指标 ----------------

def test_tool_selection_scores():
    assert tool_selection_scores(["a", "b"], ["a", "b"])["f1"] == 1.0
    partial = tool_selection_scores(["a", "b"], ["a", "c"])
    assert partial["precision"] == 0.5
    assert partial["recall"] == 0.5
    # 不该调工具却调了：全算误报
    assert tool_selection_scores([], ["a"])["precision"] == 0.0
    assert tool_selection_scores([], [])["f1"] == 1.0


def test_args_match_scores_requires_one_call_satisfying_all():
    traj = from_steps([
        {"idx": 0, "step_type": "tool_call", "tool_name": "refund_order",
         "tool_args": {"order_id": "1001", "amount": 299}},
    ])
    score, details = args_match_scores({"refund_order": {"order_id": "1001", "amount": 299}}, traj)
    assert score == 1.0
    assert details[0]["matched"] is True

    score, _ = args_match_scores({"refund_order": {"order_id": "1002"}}, traj)
    assert score == 0.0


def test_trajectory_match_three_levels():
    strict = trajectory_match_scores(["a", "b"], ["a", "b"])
    assert strict["strict"] == 1.0

    reordered = trajectory_match_scores(["a", "b"], ["b", "a"])
    assert reordered["strict"] == 0.0
    assert reordered["unordered"] == 1.0

    prefixed = trajectory_match_scores(["a"], ["a", "b"])
    assert prefixed["prefix"] == 1.0
    assert prefixed["strict"] == 0.0

    assert trajectory_match_scores([], ["a"])["strict"] is None


def test_step_efficiency():
    score, redundant = step_efficiency(2, 2)
    assert score == 1.0 and redundant == 0
    score, redundant = step_efficiency(2, 6)
    assert score == 1 / 3 and redundant == 4
    assert step_efficiency(None, 3) == (None, 0)


# ---------------- 失败归因 ----------------

def test_classify_failure_timeout():
    traj = _traj(["a"], status=STATUS_TIMEOUT)
    category, reason = classify_failure({"expected_tools": ["a"]}, traj, success=False)
    assert category == FAILURE_TIMEOUT
    assert "超时" in reason


def test_classify_failure_tool_error():
    traj = from_steps([
        {"idx": 0, "step_type": "tool_call", "tool_name": "refund_order"},
        {"idx": 1, "step_type": "tool_result", "tool_name": "refund_order",
         "tool_result": {"error": "订单状态为 delivered，不支持退款"}},
    ])
    category, reason = classify_failure({"expected_tools": ["refund_order"]}, traj, success=False)
    assert category == FAILURE_TOOL_ERROR
    assert "refund_order" in reason


def test_classify_failure_missing_tool_is_model_reasoning():
    traj = _traj(["get_order"])
    category, reason = classify_failure({"expected_tools": ["get_order", "refund_order"]}, traj, False)
    assert category == FAILURE_MODEL_REASONING
    assert "refund_order" in reason


def test_classify_failure_loop_detected():
    traj = _traj(["get_order"] * 3)
    category, reason = classify_failure({"expected_tools": ["get_order"]}, traj, False)
    assert category == FAILURE_MODEL_REASONING
    assert "循环" in reason


def test_classify_failure_success_returns_none():
    traj = _traj(["a"])
    assert classify_failure({}, traj, success=True) == (None, "")


def test_parse_attribution_rejects_unknown_category():
    assert parse_attribution('{"category": "model_reasoning", "reason": "漏调工具"}') == (
        "model_reasoning", "漏调工具"
    )
    assert parse_attribution('{"category": "made_up"}') is None
    assert parse_attribution("模型判断是工具问题") is None


# ---------------- 端到端 + 汇总 ----------------

def test_evaluate_trajectory_success_case():
    task = {
        "instruction": "退 1001",
        "tools": ["get_order", "refund_order"],
        "expected_tools": ["get_order", "refund_order"],
        "expected_sequence": ["get_order", "refund_order"],
        "expected_args": {"refund_order": {"order_id": "1001"}},
        "optimal_steps": 2,
        "success_check": {"type": "state_equals", "path": "orders.1001.status", "value": "refunded"},
    }
    traj = from_steps([
        {"idx": 0, "step_type": "tool_call", "tool_name": "get_order", "tool_args": {"order_id": "1001"}},
        {"idx": 1, "step_type": "tool_result", "tool_name": "get_order", "tool_result": {"status": "paid"}},
        {"idx": 2, "step_type": "tool_call", "tool_name": "refund_order",
         "tool_args": {"order_id": "1001", "amount": 299}},
        {"idx": 3, "step_type": "tool_result", "tool_name": "refund_order", "tool_result": {"ok": True}},
    ])
    traj.final_state = {"orders": {"1001": {"status": "refunded"}}}

    result = evaluate_trajectory(task, traj)
    assert result["success"] is True
    assert result["failure_category"] is None
    assert result["scores"]["task_success"] == 1.0
    assert result["scores"]["tool_selection_f1"] == 1.0
    assert result["scores"]["tool_args_match"] == 1.0
    assert result["scores"]["trajectory_match_strict"] == 1.0
    assert result["scores"]["step_efficiency"] == 1.0


def test_aggregate_pass_at_k():
    records = [
        {"task_id": "t1", "repeat_index": 0, "success": False, "scores": {"task_success": 0.0},
         "failure_category": "model_reasoning", "steps_count": 4, "tool_calls_count": 2,
         "total_tokens": 100, "cost": 0.01, "latency": 1.0, "domain": "order", "difficulty": "easy"},
        {"task_id": "t1", "repeat_index": 1, "success": True, "scores": {"task_success": 1.0},
         "failure_category": None, "steps_count": 4, "tool_calls_count": 2,
         "total_tokens": 120, "cost": 0.01, "latency": 1.2, "domain": "order", "difficulty": "easy"},
        {"task_id": "t2", "repeat_index": 0, "success": False, "scores": {"task_success": 0.0},
         "failure_category": "tool_error", "steps_count": 2, "tool_calls_count": 1,
         "total_tokens": 80, "cost": 0.01, "latency": 0.8, "domain": "kb", "difficulty": "hard"},
        {"task_id": "t2", "repeat_index": 1, "success": False, "scores": {"task_success": 0.0},
         "failure_category": "tool_error", "steps_count": 2, "tool_calls_count": 1,
         "total_tokens": 80, "cost": 0.01, "latency": 0.8, "domain": "kb", "difficulty": "hard"},
    ]
    summary = aggregate(records)

    assert summary["task_count"] == 2
    assert summary["trajectory_count"] == 4
    assert summary["repeats"] == 2
    assert summary["success_rate"] == 0.25
    assert summary["pass_at_k"] == 0.5  # t1 至少一次成功
    assert summary["pass_all_k"] == 0.0  # 没有任务两次全成功
    assert summary["failure_distribution"] == {"model_reasoning": 1, "tool_error": 2}
    assert summary["by_domain"]["order"]["success_rate"] == 0.5
    assert summary["metrics"]["task_success"]["mean"] == 0.25
