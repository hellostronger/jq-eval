# Agent 评测路由：任务集 / 评测批次 / 轨迹
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import Any, Dict, List, Optional
from uuid import UUID
from datetime import datetime
from pydantic import BaseModel, Field

from ...core.database import get_db
from ...core.exceptions import format_error
from ._common import delete_or_404, get_or_404, start_task
from ...models.agent_eval import AgentEvalRun, AgentStep, AgentTask, AgentTrajectory
from ...models.model import Model
from ...services.agent_eval import suites as suite_service
from ...services.agent_eval.engine import import_trajectories, sync_suite
from ...services.agent_eval.proxy_collector import collect_from_proxy
from ...services.agent_eval.metrics import FAILURE_CATEGORIES
from ...services.agent_eval.tools import TOOL_SPECS
from ...tasks.agent_eval_tasks import agent_eval_task

router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class TaskCreate(BaseModel):
    suite: str = "agent_bench_zh_v1"
    name: str
    instruction: str
    tools: List[str]
    initial_state: Dict[str, Any] = Field(default_factory=dict)
    expected_tools: List[str] = Field(default_factory=list)
    expected_sequence: List[str] = Field(default_factory=list)
    expected_args: Dict[str, Any] = Field(default_factory=dict)
    success_check: Dict[str, Any]
    optimal_steps: Optional[int] = None
    difficulty: Optional[str] = "medium"
    domain: Optional[str] = None


class RunCreate(BaseModel):
    name: str
    description: Optional[str] = None
    suite: str = "agent_bench_zh_v1"
    model_id: Optional[str] = None
    agent_label: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    sync_tasks: bool = True  # 创建前把内置任务集同步入库
    start: bool = False  # 创建后立即派发执行


class TrajectoryImport(BaseModel):
    items: List[Dict[str, Any]]


class ProxyCollectRequest(BaseModel):
    limit: int = Field(500, ge=1, le=5000)
    since: Optional[datetime] = None
    mapping_id: Optional[str] = None
    dry_run: bool = True  # 默认只统计不落库，确认后再真采
    run_name: Optional[str] = None


# ---------------------------------------------------------------------------
# 序列化
# ---------------------------------------------------------------------------

def _task_out(task: AgentTask) -> Dict[str, Any]:
    return {
        "id": str(task.id),
        "suite": task.suite,
        "name": task.name,
        "instruction": task.instruction,
        "tools": task.tools or [],
        "expected_tools": task.expected_tools or [],
        "expected_sequence": task.expected_sequence or [],
        "expected_args": task.expected_args or {},
        "success_check": task.success_check or {},
        "optimal_steps": task.optimal_steps,
        "difficulty": task.difficulty,
        "domain": task.domain,
        "created_at": task.created_at,
    }


def _run_out(run: AgentEvalRun) -> Dict[str, Any]:
    return {
        "id": str(run.id),
        "name": run.name,
        "description": run.description,
        "suite": run.suite,
        "model_id": str(run.model_id) if run.model_id else None,
        "agent_kind": run.agent_kind,
        "agent_label": run.agent_label,
        "config": run.config or {},
        "status": run.status,
        "progress": run.progress,
        "total_tasks": run.total_tasks,
        "completed_tasks": run.completed_tasks,
        "error": run.error,
        "summary": run.summary,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "created_at": run.created_at,
    }


def _traj_out(tr: AgentTrajectory, steps: Optional[List[AgentStep]] = None) -> Dict[str, Any]:
    data = {
        "id": str(tr.id),
        "run_id": str(tr.run_id),
        "task_id": str(tr.task_id),
        "repeat_index": tr.repeat_index,
        "status": tr.status,
        "final_answer": tr.final_answer,
        "steps_count": tr.steps_count,
        "tool_calls_count": tr.tool_calls_count,
        "prompt_tokens": tr.prompt_tokens,
        "completion_tokens": tr.completion_tokens,
        "total_tokens": tr.total_tokens,
        "cost": tr.cost,
        "latency": tr.latency,
        "success": tr.success,
        "failure_category": tr.failure_category,
        "scores": tr.scores or {},
        "details": tr.details or {},
        "created_at": tr.created_at,
    }
    if steps is not None:
        data["steps"] = [{
            "idx": s.idx,
            "step_type": s.step_type,
            "tool_name": s.tool_name,
            "tool_args": s.tool_args,
            "tool_result": s.tool_result,
            "content": s.content,
            "latency": s.latency,
            "tokens": s.tokens,
            "error": s.error,
        } for s in steps]
    return data


# ---------------------------------------------------------------------------
# 任务集
# ---------------------------------------------------------------------------

@router.get("/suites")
async def list_suites():
    """内置任务集与可用工具"""
    return {
        "suites": suite_service.list_suites(),
        "tools": [
            {"name": name, "description": spec["description"], "parameters": spec["parameters"]}
            for name, spec in TOOL_SPECS.items()
        ],
    }


@router.post("/suites/{suite}/sync")
async def sync_suite_endpoint(suite: str, db: AsyncSession = Depends(get_db)):
    """把内置任务集同步进数据库（幂等）"""
    try:
        return await sync_suite(db, suite)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=format_error(e))


@router.get("/tasks")
async def list_tasks(
    suite: Optional[str] = None,
    domain: Optional[str] = None,
    difficulty: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """任务列表"""
    stmt = select(AgentTask)
    if suite:
        stmt = stmt.where(AgentTask.suite == suite)
    if domain:
        stmt = stmt.where(AgentTask.domain == domain)
    if difficulty:
        stmt = stmt.where(AgentTask.difficulty == difficulty)
    stmt = stmt.order_by(AgentTask.suite, AgentTask.name).limit(limit).offset(offset)

    tasks = (await db.execute(stmt)).scalars().all()
    return [_task_out(t) for t in tasks]


@router.post("/tasks", status_code=201)
async def create_task(data: TaskCreate, db: AsyncSession = Depends(get_db)):
    """手工新增任务"""
    payload = data.model_dump()
    try:
        suite_service.validate_task(payload)
    except suite_service.SuiteError as e:
        raise HTTPException(status_code=400, detail=format_error(e))

    exists = (await db.execute(
        select(AgentTask).where(AgentTask.suite == data.suite, AgentTask.name == data.name)
    )).scalar_one_or_none()
    if exists:
        raise HTTPException(status_code=400, detail=f"任务已存在: {data.suite}/{data.name}")

    task = AgentTask(**payload)
    task.task_metadata = {"source": "manual"}
    db.add(task)
    await db.commit()
    await db.refresh(task)
    return _task_out(task)


# ---------------------------------------------------------------------------
# 评测批次
# ---------------------------------------------------------------------------

@router.get("/runs")
async def list_runs(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """评测批次列表"""
    runs = (await db.execute(
        select(AgentEvalRun).order_by(AgentEvalRun.created_at.desc()).limit(limit).offset(offset)
    )).scalars().all()
    return [_run_out(r) for r in runs]


@router.post("/runs", status_code=201)
async def create_run(data: RunCreate, db: AsyncSession = Depends(get_db)):
    """创建评测批次；start=True 时立即派发执行"""
    model = None
    if data.model_id:
        model = await db.get(Model, UUID(data.model_id))
        if model is None:
            raise HTTPException(status_code=404, detail="被测模型不存在")
    if data.start and model is None:
        raise HTTPException(status_code=400, detail="立即执行必须指定被测模型")

    if data.sync_tasks:
        try:
            await sync_suite(db, data.suite)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=format_error(e))

    run = AgentEvalRun(
        name=data.name,
        description=data.description,
        suite=data.suite,
        model_id=model.id if model else None,
        agent_kind="react_runner" if model else "external",
        agent_label=data.agent_label or (model.name if model else None),
        config=data.config,
        status="pending",
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)

    if data.start:
        await start_task(db, run, lambda: agent_eval_task.delay(str(run.id)))
        await db.refresh(run)
    return _run_out(run)


@router.get("/runs/{run_id}")
async def get_run(run_id: UUID, db: AsyncSession = Depends(get_db)):
    """批次详情（含指标汇总）"""
    run = await get_or_404(db, AgentEvalRun, run_id, "评测批次不存在")
    return _run_out(run)


@router.post("/runs/{run_id}/start")
async def start_run(run_id: UUID, db: AsyncSession = Depends(get_db)):
    """派发执行"""
    run = await get_or_404(db, AgentEvalRun, run_id, "评测批次不存在")
    if run.status in ("running", "completed"):
        raise HTTPException(status_code=400, detail=f"当前状态 {run.status} 不可启动")
    if not run.model_id:
        raise HTTPException(status_code=400, detail="该批次未绑定被测模型，只能导入外部轨迹")

    run.cancel_requested = False
    await start_task(db, run, lambda: agent_eval_task.delay(str(run.id)))
    await db.refresh(run)
    return _run_out(run)


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: UUID, db: AsyncSession = Depends(get_db)):
    """取消：running 时置协作式取消标志，pending 时直接置 cancelled"""
    run = await get_or_404(db, AgentEvalRun, run_id, "评测批次不存在")
    if run.status == "pending":
        run.status = "cancelled"
    else:
        run.cancel_requested = True
    await db.commit()
    await db.refresh(run)
    return _run_out(run)


@router.delete("/runs/{run_id}")
async def delete_run(run_id: UUID, db: AsyncSession = Depends(get_db)):
    """删除批次（级联删除轨迹与步骤）"""
    run = await delete_or_404(db, AgentEvalRun, run_id, "评测批次不存在")
    await db.commit()
    return {"deleted": str(run.id)}


@router.get("/runs/{run_id}/trajectories")
async def list_trajectories(
    run_id: UUID,
    only_failed: bool = False,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    """批次内的轨迹列表（不含步骤，用于表格）"""
    await get_or_404(db, AgentEvalRun, run_id, "评测批次不存在")
    stmt = select(AgentTrajectory).where(AgentTrajectory.run_id == run_id)
    if only_failed:
        stmt = stmt.where(AgentTrajectory.success.is_(False))
    stmt = stmt.order_by(AgentTrajectory.created_at).limit(limit).offset(offset)
    rows = (await db.execute(stmt)).scalars().all()

    # 任务名一并带出，前端不必再查一次任务表
    task_ids = {r.task_id for r in rows}
    names: Dict[str, str] = {}
    if task_ids:
        for t in (await db.execute(select(AgentTask).where(AgentTask.id.in_(task_ids)))).scalars():
            names[str(t.id)] = t.name

    out = []
    for r in rows:
        item = _traj_out(r)
        item["task_name"] = names.get(str(r.task_id))
        out.append(item)
    return out


@router.get("/trajectories/{trajectory_id}")
async def get_trajectory(trajectory_id: UUID, db: AsyncSession = Depends(get_db)):
    """轨迹详情（含逐步时间线）"""
    tr = await get_or_404(db, AgentTrajectory, trajectory_id, "轨迹不存在")
    steps = (await db.execute(
        select(AgentStep).where(AgentStep.trajectory_id == trajectory_id).order_by(AgentStep.idx)
    )).scalars().all()
    task = await db.get(AgentTask, tr.task_id)
    data = _traj_out(tr, steps)
    data["task"] = _task_out(task) if task else None
    return data


@router.post("/runs/{run_id}/import-trajectories")
async def import_run_trajectories(
    run_id: UUID,
    data: TrajectoryImport,
    db: AsyncSession = Depends(get_db),
):
    """导入外部轨迹并直接评测（不消耗模型额度）。

    items 每条：{"task_name": "...", "trajectory": {...}, "repeat_index": 0}
    trajectory 支持 messages / steps / actions / function_calls / turns。
    """
    run = await get_or_404(db, AgentEvalRun, run_id, "评测批次不存在")
    judge_model = None
    if (run.config or {}).get("judge_model_id"):
        judge_model = await db.get(Model, UUID(str(run.config["judge_model_id"])))

    result = await import_trajectories(db, run, data.items, judge_model)
    await db.refresh(run)
    return {"run": _run_out(run), **result}


@router.get("/metrics")
async def list_metrics():
    """Agent 评测指标说明"""
    return {
        "metrics": [
            {"name": "task_success", "description": "任务成功率：按 success_check 判定终态是否达标"},
            {"name": "tool_selection_precision", "description": "工具选择精确率：调用的工具里有多少是期望的"},
            {"name": "tool_selection_recall", "description": "工具选择召回率：期望的工具里有多少被调用"},
            {"name": "tool_selection_f1", "description": "工具选择 F1"},
            {"name": "tool_args_match", "description": "关键参数断言命中率"},
            {"name": "trajectory_match_strict", "description": "轨迹严格匹配：工具序列完全一致"},
            {"name": "trajectory_match_unordered", "description": "轨迹顺序无关匹配：工具多重集合一致"},
            {"name": "trajectory_match_prefix", "description": "轨迹前缀匹配：前 N 步一致即可"},
            {"name": "step_efficiency", "description": "步数效率：参考步数 / 实际工具调用数"},
        ],
        "batch_metrics": [
            {"name": "success_rate", "description": "轨迹级成功率"},
            {"name": "pass_at_k", "description": "pass@k：同一任务 k 次采样里至少一次成功"},
            {"name": "pass_all_k", "description": "pass^k：k 次采样全部成功（稳定性）"},
            {"name": "tool_error_rate", "description": "出现工具报错的轨迹占比"},
            {"name": "failure_distribution", "description": "失败归因分布"},
        ],
        "failure_categories": list(FAILURE_CATEGORIES),
    }


# ---------------------------------------------------------------------------
# 代理调用日志 -> Agent 轨迹
# ---------------------------------------------------------------------------

@router.post("/collect-from-proxy")
async def collect_from_proxy_endpoint(
    data: ProxyCollectRequest,
    db: AsyncSession = Depends(get_db),
):
    """把模型映射代理的调用日志还原成 Agent 轨迹并评测。

    默认 dry_run=True 只统计能采出多少会话、不落库；确认后再用 dry_run=false 真采。
    观测轨迹没有任务定义，只算无监督指标（工具报错率、步数、token、延迟），不算成功率。
    """
    try:
        return await collect_from_proxy(
            db,
            limit=data.limit,
            since=data.since,
            mapping_id=data.mapping_id,
            dry_run=data.dry_run,
            run_name=data.run_name,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=format_error(e))
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=format_error(e))
