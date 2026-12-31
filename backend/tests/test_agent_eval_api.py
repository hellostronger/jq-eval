# Agent 评测 API 测试
import pytest
from httpx import AsyncClient


SUCCESS_TRAJECTORY = {
    "task_name": "order_refund_full",
    "repeat_index": 0,
    "trajectory": {
        "messages": [
            {"role": "user", "content": "用户 u1 的订单 1001 拍错了，帮他全额退款。"},
            {"role": "assistant", "content": "先查订单",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_order", "arguments": '{"order_id": "1001"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "get_order",
             "content": '{"order_id": "1001", "amount": 299, "status": "paid"}'},
            {"role": "assistant", "content": "现在退款",
             "tool_calls": [{"id": "c2", "type": "function",
                             "function": {"name": "refund_order",
                                          "arguments": '{"order_id": "1001", "amount": 299}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "refund_order", "content": '{"ok": true}'},
            {"role": "assistant", "content": "订单 1001 已全额退款 299 元。"},
        ],
        "final_state": {"orders": {"1001": {"status": "refunded", "refund_amount": 299}}},
        "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
    },
}

FAILED_TRAJECTORY = {
    "task_name": "order_refund_full",
    "repeat_index": 0,
    "trajectory": {
        "messages": [
            {"role": "user", "content": "用户 u1 的订单 1001 拍错了，帮他全额退款。"},
            {"role": "assistant", "content": "好的，我已经帮你退款了。"},
        ],
        "final_state": {"orders": {"1001": {"status": "paid"}}},
    },
}


@pytest.mark.asyncio
async def test_list_suites(client: AsyncClient):
    response = await client.get("/api/v1/agent-evals/suites")
    assert response.status_code == 200
    data = response.json()
    assert any(s["suite"] == "agent_bench_zh_v1" for s in data["suites"])
    assert any(t["name"] == "refund_order" for t in data["tools"])


@pytest.mark.asyncio
async def test_sync_suite_and_list_tasks(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/suites/agent_bench_zh_v1/sync")
    assert response.status_code == 200
    assert response.json()["total"] == 40

    response = await client.get("/api/v1/agent-evals/tasks?suite=agent_bench_zh_v1&limit=100")
    assert response.status_code == 200
    tasks = response.json()
    assert len(tasks) == 40
    assert all(t["success_check"] for t in tasks)

    # 重复同步应幂等
    response = await client.post("/api/v1/agent-evals/suites/agent_bench_zh_v1/sync")
    assert response.json()["created"] == 0
    assert response.json()["updated"] == 40


@pytest.mark.asyncio
async def test_sync_unknown_suite_returns_400(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/suites/no_such_suite/sync")
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_create_manual_task_and_reject_duplicate(client: AsyncClient):
    payload = {
        "suite": "custom_suite",
        "name": "manual_task",
        "instruction": "查询订单 1001 的状态",
        "tools": ["get_order"],
        "expected_tools": ["get_order"],
        "success_check": {"type": "tool_called", "tool": "get_order"},
        "optimal_steps": 1,
        "domain": "order",
        "difficulty": "easy",
    }
    response = await client.post("/api/v1/agent-evals/tasks", json=payload)
    assert response.status_code == 201
    assert response.json()["name"] == "manual_task"

    response = await client.post("/api/v1/agent-evals/tasks", json=payload)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_create_task_rejects_unknown_tool(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/tasks", json={
        "suite": "custom_suite",
        "name": "bad_task",
        "instruction": "x",
        "tools": ["rm_rf"],
        "success_check": {"type": "no_tool_error"},
    })
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_run_start_requires_model(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/runs", json={
        "name": "无模型批次", "suite": "agent_bench_zh_v1", "start": True,
    })
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_import_trajectories_and_report(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/runs", json={
        "name": "外部轨迹导入", "suite": "agent_bench_zh_v1",
    })
    assert response.status_code == 201
    run_id = response.json()["id"]
    assert response.json()["agent_kind"] == "external"

    response = await client.post(
        f"/api/v1/agent-evals/runs/{run_id}/import-trajectories",
        json={"items": [SUCCESS_TRAJECTORY, FAILED_TRAJECTORY]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["imported"] == 2
    assert data["errors"] == []
    assert data["summary"]["success_rate"] == 0.5
    assert data["summary"]["failure_distribution"] == {"model_reasoning": 1}

    response = await client.get(f"/api/v1/agent-evals/runs/{run_id}/trajectories")
    assert response.status_code == 200
    trajs = response.json()
    assert len(trajs) == 2
    assert {t["task_name"] for t in trajs} == {"order_refund_full"}

    failed = [t for t in trajs if not t["success"]][0]
    response = await client.get(f"/api/v1/agent-evals/trajectories/{failed['id']}")
    assert response.status_code == 200
    detail = response.json()
    assert detail["task"]["name"] == "order_refund_full"
    assert detail["steps"] == [] or isinstance(detail["steps"], list)
    assert detail["failure_category"] == "model_reasoning"


@pytest.mark.asyncio
async def test_import_reports_bad_item_without_failing_batch(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/runs", json={
        "name": "脏数据批次", "suite": "agent_bench_zh_v1",
    })
    run_id = response.json()["id"]

    response = await client.post(
        f"/api/v1/agent-evals/runs/{run_id}/import-trajectories",
        json={"items": [
            {"task_name": "不存在的任务", "trajectory": {"messages": []}},
            {"task_name": "order_refund_full", "trajectory": {"foo": "bar"}},
            SUCCESS_TRAJECTORY,
        ]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["imported"] == 1
    assert len(data["errors"]) == 2


@pytest.mark.asyncio
async def test_cancel_pending_run(client: AsyncClient):
    response = await client.post("/api/v1/agent-evals/runs", json={
        "name": "待取消批次", "suite": "agent_bench_zh_v1",
    })
    run_id = response.json()["id"]

    response = await client.post(f"/api/v1/agent-evals/runs/{run_id}/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_metrics_endpoint(client: AsyncClient):
    response = await client.get("/api/v1/agent-evals/metrics")
    assert response.status_code == 200
    data = response.json()
    names = {m["name"] for m in data["metrics"]}
    assert "task_success" in names
    assert "trajectory_match_strict" in names
    assert "model_reasoning" in data["failure_categories"]
