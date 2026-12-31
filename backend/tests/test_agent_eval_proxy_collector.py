# 代理调用日志 -> Agent 轨迹采集器测试
import uuid
from datetime import datetime, timedelta

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.agent_eval import AgentTask, AgentTrajectory
from app.models.model import Model
from app.models.model_log import ModelRequestLog
from app.services.agent_eval.metrics import (
    aggregate,
    evaluate_trajectory,
    tool_selection_scores,
)
from app.services.agent_eval.proxy_collector import (
    OBSERVED_SUITE,
    _clean_user_text,
    _first_user_text,
    collect_from_proxy,
)
from app.services.agent_eval.trajectory import normalize_messages

TOOLS = [
    {"type": "function", "function": {"name": "get_order", "parameters": {}}},
    {"type": "function", "function": {"name": "refund_order", "parameters": {}}},
]

ROUND1 = [
    {"role": "system", "content": [{"type": "text", "text": "你是订单助手"}]},
    {"role": "user", "content": [{"type": "text", "text": "帮我查订单 1001"}]},
    {"role": "assistant", "content": "先查一下", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "get_order", "arguments": '{"order_id": "1001"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "get_order",
     "content": '{"order_id": "1001", "amount": 299}'},
]

ROUND2 = ROUND1 + [
    {"role": "assistant", "content": "订单 1001 金额 299 元。"},
]


def test_first_user_text_strips_injected_reminder():
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "<system-reminder>\n# Environment\n- Platform: darwin\n</system-reminder>\n"},
            {"type": "text", "text": "帮我查一下订单 1001"},
        ]},
    ]
    assert _first_user_text(messages) == "帮我查一下订单 1001"
    assert _clean_user_text("<system-reminder>x</system-reminder>  你好 ") == "你好"


def test_first_user_text_falls_back_when_all_reminders():
    messages = [{"role": "user", "content": "<system-reminder>只有提示</system-reminder>"}]
    assert _first_user_text(messages).startswith("<system-reminder>")


def _log(model: Model, mapping_id, messages, *, response="", finish_reason="stop",
         created_at=None, raw=True, tools=TOOLS):
    """造一条代理调用日志（messages 列只存 role+content，raw_request 才是完整请求体）"""
    params = {"mapping_name": "minimax-m4-anthropic"}
    if raw:
        params["raw_request"] = {"model": "claude", "messages": messages, "tools": tools}
    return ModelRequestLog(
        model_id=model.id,
        request_type="chat",
        prompt="p",
        messages=[{"role": m.get("role"), "content": m.get("content")} for m in messages],
        params=params,
        response=response,
        response_metadata={
            "finish_reason": finish_reason,
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        },
        status="success",
        latency_ms=1200,
        source="mapping",
        mapping_id=mapping_id,
        created_at=created_at or datetime.utcnow(),
    )


# ---------------------------------------------------------------------------
# 指标：期望未知 / 无监督
# ---------------------------------------------------------------------------

def test_tool_selection_none_expected_is_not_applicable():
    assert tool_selection_scores(None, ["get_order"]) == {
        "precision": None, "recall": None, "f1": None,
    }
    # 空列表仍是「任务本不需要工具」的语义
    assert tool_selection_scores([], [])["f1"] == 1.0


def test_evaluate_trajectory_unsupervised_has_no_success():
    traj = normalize_messages(ROUND2)
    result = evaluate_trajectory({"expected_tools": None, "unsupervised": True}, traj)
    assert result["success"] is None
    assert result["scores"]["task_success"] is None
    assert result["scores"]["tool_selection_f1"] is None
    assert result["failure_category"] is None
    assert result["details"]["check"][0]["type"] == "unsupervised"


def test_aggregate_marks_unscored_trajectories():
    summary = aggregate([
        {"task_id": "t1", "repeat_index": 0, "success": None, "scores": {
            "tool_selection_f1": None}, "status": "completed"},
        {"task_id": "t2", "repeat_index": 0, "success": True, "scores": {
            "tool_selection_f1": 1.0}, "status": "completed"},
    ])
    assert summary["success_rate"] == 1.0
    assert summary["scored_trajectories"] == 1
    assert summary["unscored_trajectories"] == 1
    assert summary["status_distribution"] == {"completed": 2}
    # 观测轨迹不参与成功率，指标均值为 None 的不参与汇总
    assert summary["metrics"]["tool_selection_f1"]["count"] == 1


# ---------------------------------------------------------------------------
# 采集器
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_dry_run_only_counts(db_session: AsyncSession, sample_llm_model: Model):
    mid = uuid.uuid4()
    db_session.add(_log(sample_llm_model, mid, ROUND1, finish_reason="tool_calls"))
    await db_session.commit()

    result = await collect_from_proxy(db_session, mapping_id=str(mid), dry_run=True)
    assert result["dry_run"] is True
    assert result["sessions"] == 1
    assert result["collected"] == 0
    assert result["run_id"] is None


@pytest.mark.asyncio
async def test_collect_builds_trajectory_and_is_idempotent(
    db_session: AsyncSession, sample_llm_model: Model,
):
    mid = uuid.uuid4()
    now = datetime.utcnow()
    db_session.add(_log(sample_llm_model, mid, ROUND1, finish_reason="tool_calls",
                        created_at=now))
    db_session.add(_log(sample_llm_model, mid, ROUND2, response="订单 1001 金额 299 元。",
                        created_at=now + timedelta(minutes=1)))
    await db_session.commit()

    result = await collect_from_proxy(db_session, mapping_id=str(mid), dry_run=False)
    assert result["sessions"] == 1  # 两轮日志合并成一条会话
    assert result["collected"] == 1
    assert result["already_collected"] == 0

    summary = result["summary"]
    assert summary["trajectory_count"] == 1
    assert summary["success_rate"] is None  # 无任务定义，不算成功率
    assert summary["unscored_trajectories"] == 1
    assert summary["status_distribution"] == {"completed": 1}

    traj = (await db_session.execute(
        select(AgentTrajectory).where(AgentTrajectory.run_id == uuid.UUID(result["run_id"]))
    )).scalars().one()
    assert traj.status == "completed"
    assert traj.success is None
    assert traj.tool_calls_count == 1
    assert traj.final_answer == "订单 1001 金额 299 元。"
    assert traj.total_tokens == 240  # 两轮用量累加
    assert traj.scores["tool_selection_f1"] is None

    task = await db_session.get(AgentTask, traj.task_id)
    assert task.suite == OBSERVED_SUITE
    assert task.name.startswith("proxy-")
    assert task.instruction == "帮我查订单 1001"
    assert task.tools == ["get_order", "refund_order"]
    assert task.task_metadata["expected_tools_known"] is False
    assert task.task_metadata["rounds"] == 2

    # 重复采集：全部会话已采过，不建空批次
    again = await collect_from_proxy(db_session, mapping_id=str(mid), dry_run=False)
    assert again["already_collected"] == 1
    assert again["collected"] == 0
    assert again["run_id"] is None


@pytest.mark.asyncio
async def test_last_round_with_tool_calls_is_incomplete(
    db_session: AsyncSession, sample_llm_model: Model,
):
    mid = uuid.uuid4()
    db_session.add(_log(sample_llm_model, mid, ROUND1, finish_reason="tool_calls"))
    await db_session.commit()

    result = await collect_from_proxy(db_session, mapping_id=str(mid), dry_run=False)
    assert result["summary"]["status_distribution"] == {"incomplete": 1}

    traj = (await db_session.execute(
        select(AgentTrajectory).where(AgentTrajectory.run_id == uuid.UUID(result["run_id"]))
    )).scalars().one()
    assert traj.status == "incomplete"
    assert "不完整" in (traj.details.get("observed") or {}) or traj.status == "incomplete"


@pytest.mark.asyncio
async def test_skips_non_agent_and_missing_raw_request(
    db_session: AsyncSession, sample_llm_model: Model,
):
    mid = uuid.uuid4()
    db_session.add(_log(sample_llm_model, mid, [{"role": "user", "content": "你好"}]))
    db_session.add(_log(sample_llm_model, mid, ROUND1, raw=False))
    await db_session.commit()

    result = await collect_from_proxy(db_session, mapping_id=str(mid), dry_run=True)
    assert result["sessions"] == 0
    assert result["skipped_not_agent"] == 1
    assert result["skipped_no_raw_request"] == 1


@pytest.mark.asyncio
async def test_different_conversations_are_not_merged(
    db_session: AsyncSession, sample_llm_model: Model,
):
    mid = uuid.uuid4()
    now = datetime.utcnow()
    other = [
        {"role": "user", "content": "帮我取消订单 2002"},
        {"role": "assistant", "content": "好的", "tool_calls": [
            {"id": "c9", "type": "function",
             "function": {"name": "refund_order", "arguments": '{"order_id": "2002"}'}}]},
        {"role": "tool", "tool_call_id": "c9", "name": "refund_order", "content": '{"ok": true}'},
    ]
    db_session.add(_log(sample_llm_model, mid, ROUND1, created_at=now))
    db_session.add(_log(sample_llm_model, mid, other, created_at=now + timedelta(minutes=1)))
    await db_session.commit()

    result = await collect_from_proxy(db_session, mapping_id=str(mid), dry_run=True)
    assert result["sessions"] == 2


@pytest.mark.asyncio
async def test_rejects_bad_mapping_id(db_session: AsyncSession):
    with pytest.raises(ValueError):
        await collect_from_proxy(db_session, mapping_id="not-a-uuid", dry_run=True)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_collect_endpoint_dry_run(client: AsyncClient):
    response = await client.post(
        "/api/v1/agent-evals/collect-from-proxy", json={"dry_run": True, "limit": 10}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["dry_run"] is True
    assert "sessions" in data


@pytest.mark.asyncio
async def test_collect_endpoint_rejects_bad_mapping_id(client: AsyncClient):
    response = await client.post(
        "/api/v1/agent-evals/collect-from-proxy",
        json={"dry_run": True, "mapping_id": "not-a-uuid"},
    )
    assert response.status_code == 400
