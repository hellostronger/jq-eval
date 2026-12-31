# Agent 评测编排：任务入库 / 执行评测 / 外部轨迹导入
#
# 分层原则：metrics 与 trajectory 是纯函数（可单测），所有 IO（数据库、模型调用）
# 都收在这里。LLM 裁判与失败归因需要异步调模型，因此在这里先把 llm_judge 规则
# 预判成 _prejudged，再交给同步的 evaluate_trajectory。
import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import format_error
from app.models.agent_eval import AgentEvalRun, AgentStep, AgentTask, AgentTrajectory
from app.models.model import Model
from app.services.llm.outbound_client import OutboundError, call as outbound_call
from app.services.llm.protocol_converter import InternalMessage, InternalRequest

from .metrics import aggregate, build_attribution_prompt, evaluate_trajectory, parse_attribution
from .runner import ReActRunner, RunnerConfig
from .suites import SuiteError, load_suite_tasks
from .tools import MockToolEnv
from .trajectory import STEP_TOOL_CALL, Trajectory, from_record

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """你是 Agent 评测的裁判，请根据验收标准判断这次执行是否达标。

【验收标准】
{rubric}

【任务指令】
{instruction}

【执行步骤】
{steps}

【最终答复】
{final_answer}

【环境终态】
{final_state}

只输出一行 JSON：{{"passed": true或false, "reason": "一句话理由"}}"""


# ---------------------------------------------------------------------------
# 模型调用
# ---------------------------------------------------------------------------

async def ask_model(model: Model, prompt: str, max_tokens: int = 512) -> str:
    """裁判 / 归因用的单轮模型调用（温度 0，尽量可复现）"""
    req = InternalRequest(
        messages=[InternalMessage(role="user", content=prompt)],
        temperature=0.0,
        max_tokens=max_tokens,
        stream=False,
    )
    resp = await outbound_call(model, req, None)
    return resp.content or ""


def _steps_text(traj: Trajectory) -> str:
    lines = []
    for s in traj.steps:
        if s.step_type == STEP_TOOL_CALL:
            lines.append(f"{s.idx}. 调用 {s.tool_name}({json.dumps(s.tool_args or {}, ensure_ascii=False)})")
        elif s.step_type == "tool_result":
            lines.append(f"{s.idx}. 返回 {json.dumps(s.tool_result, ensure_ascii=False, default=str)[:300]}")
        else:
            lines.append(f"{s.idx}. {s.step_type}: {(s.content or '')[:300]}")
    return "\n".join(lines) or "（无步骤）"


def parse_judge(text: str) -> Optional[Tuple[bool, str]]:
    """解析裁判返回的 JSON，解析失败返回 None（调用方保留规则判定）"""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if "passed" not in data:
        return None
    return bool(data.get("passed")), str(data.get("reason") or "")[:500]


async def prejudge_llm_rules(
    check: Optional[Dict[str, Any]],
    task: Dict[str, Any],
    traj: Trajectory,
    judge_model: Optional[Model],
) -> Optional[Dict[str, Any]]:
    """把 success_check 里的 llm_judge 规则异步预判成 _prejudged。

    没有裁判模型时保留原规则，metrics 会把它判为不通过并写明原因，
    不让整批评测因为缺裁判而崩掉。
    """
    if not check or judge_model is None:
        return check

    if "all" in check or "any" in check:
        key = "all" if "all" in check else "any"
        items = []
        for rule in check[key]:
            items.append(await prejudge_llm_rules(rule, task, traj, judge_model))
        return {key: items}

    if check.get("type") != "llm_judge":
        return check

    prompt = JUDGE_PROMPT.format(
        rubric=check.get("rubric", ""),
        instruction=task.get("instruction", ""),
        steps=_steps_text(traj),
        final_answer=(traj.final_answer or "（无）")[:1000],
        final_state=json.dumps(traj.final_state or {}, ensure_ascii=False, default=str)[:2000],
    )
    try:
        parsed = parse_judge(await ask_model(judge_model, prompt))
    except (OutboundError, Exception) as e:  # 裁判失败不阻断评测
        logger.warning(f"裁判模型调用失败: {e}")
        return {"type": "_prejudged", "passed": False, "detail": f"裁判调用失败: {e}"}

    if parsed is None:
        return {"type": "_prejudged", "passed": False, "detail": "裁判返回无法解析"}
    return {"type": "_prejudged", "passed": parsed[0], "detail": parsed[1]}


async def evaluate_with_judge(
    task: Dict[str, Any],
    traj: Trajectory,
    judge_model: Optional[Model] = None,
    attribution: bool = False,
) -> Dict[str, Any]:
    """带 LLM 裁判与失败归因的完整评测"""
    task_eval = dict(task)
    task_eval["success_check"] = await prejudge_llm_rules(
        task.get("success_check"), task, traj, judge_model
    )
    result = evaluate_trajectory(task_eval, traj)

    if attribution and not result["success"] and judge_model is not None:
        prompt = build_attribution_prompt(task, traj, result["details"].get("check") or [])
        try:
            parsed = parse_attribution(await ask_model(judge_model, prompt))
        except Exception as e:
            logger.warning(f"失败归因调用失败，保留规则结论: {e}")
            parsed = None
        if parsed:
            result["failure_category"], result["failure_reason"] = parsed
            result["details"]["failure_reason"] = parsed[1]
            result["details"]["attribution_source"] = "llm_judge"
        else:
            result["details"]["attribution_source"] = "rule"

    return result


# ---------------------------------------------------------------------------
# 任务集入库
# ---------------------------------------------------------------------------

def task_to_dict(task: AgentTask) -> Dict[str, Any]:
    """ORM -> metrics 用的字典视图"""
    meta = task.task_metadata or {}
    # 观测任务（代理日志还原）没有期望行为：expected_tools 传 None 表示「未知」，
    # 与 []（任务本不需要工具）区分；unsupervised 让 metrics 跳过成功判定
    expected_tools = (
        None if meta.get("expected_tools_known") is False else list(task.expected_tools or [])
    )
    return {
        "name": task.name,
        "instruction": task.instruction,
        "tools": list(task.tools or []),
        "expected_tools": expected_tools,
        "unsupervised": bool(meta.get("unsupervised")),
        "expected_sequence": list(task.expected_sequence or []),
        "expected_args": task.expected_args or {},
        "success_check": task.success_check or {},
        "optimal_steps": task.optimal_steps,
        "domain": task.domain,
        "difficulty": task.difficulty,
    }


async def sync_suite(db: AsyncSession, suite: str) -> Dict[str, Any]:
    """把内置任务集同步进数据库（按 suite + name 幂等 upsert）"""
    try:
        tasks = load_suite_tasks(suite)
    except SuiteError as e:
        raise ValueError(format_error(e)) from e

    existing = (await db.execute(
        select(AgentTask).where(AgentTask.suite == suite)
    )).scalars().all()
    by_name = {t.name: t for t in existing}

    created = updated = 0
    for raw in tasks:
        task = by_name.get(raw["name"])
        if task is None:
            task = AgentTask(suite=suite, name=raw["name"])
            db.add(task)
            created += 1
        else:
            updated += 1
        task.instruction = raw["instruction"]
        task.initial_state = raw["initial_state"]
        task.tools = raw["tools"]
        task.expected_tools = raw["expected_tools"]
        task.expected_sequence = raw["expected_sequence"]
        task.expected_args = raw["expected_args"]
        task.success_check = raw["success_check"]
        task.optimal_steps = raw.get("optimal_steps")
        task.difficulty = raw.get("difficulty")
        task.domain = raw.get("domain")
        task.task_metadata = {"source": "builtin", "suite": suite}

    await db.commit()
    return {"suite": suite, "total": len(tasks), "created": created, "updated": updated}


# ---------------------------------------------------------------------------
# 落库
# ---------------------------------------------------------------------------

def _estimate_cost(config: Dict[str, Any], prompt_tokens: int, completion_tokens: int) -> float:
    """按配置的单价估算成本（每千 token），未配置单价时为 0"""
    in_price = float(config.get("input_price_per_1k") or 0)
    out_price = float(config.get("output_price_per_1k") or 0)
    return round(prompt_tokens / 1000 * in_price + completion_tokens / 1000 * out_price, 6)


async def persist_trajectory(
    db: AsyncSession,
    run: AgentEvalRun,
    task: AgentTask,
    traj: Trajectory,
    result: Dict[str, Any],
    repeat_index: int,
    latency: float,
) -> AgentTrajectory:
    """把一条轨迹与评测结果落库"""
    usage = traj.usage or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    record = AgentTrajectory(
        run_id=run.id,
        task_id=task.id,
        repeat_index=repeat_index,
        status=traj.status,
        final_answer=traj.final_answer,
        final_state=traj.final_state,
        steps_count=len(traj.steps),
        tool_calls_count=len(traj.tool_call_steps()),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost=_estimate_cost(run.config or {}, prompt_tokens, completion_tokens),
        latency=round(latency, 3),
        success=None if result["success"] is None else bool(result["success"]),
        failure_category=result.get("failure_category"),
        scores=result.get("scores") or {},
        details=result.get("details") or {},
    )
    db.add(record)
    await db.flush()

    for s in traj.steps:
        db.add(AgentStep(
            trajectory_id=record.id,
            idx=s.idx,
            step_type=s.step_type,
            tool_name=s.tool_name,
            tool_args=s.tool_args,
            tool_result=s.tool_result,
            tool_call_id=s.tool_call_id,
            content=s.content,
            latency=s.latency,
            tokens=s.tokens,
            error=s.error,
        ))
    return record


def _record_summary(task: AgentTask, traj: Trajectory, result: Dict[str, Any],
                    record: AgentTrajectory) -> Dict[str, Any]:
    """给 aggregate 用的扁平记录"""
    return {
        "task_id": str(task.id),
        "task_name": task.name,
        "repeat_index": record.repeat_index,
        "success": None if result["success"] is None else bool(result["success"]),
        "status": record.status,
        "scores": result.get("scores") or {},
        "failure_category": result.get("failure_category"),
        "steps_count": record.steps_count,
        "tool_calls_count": record.tool_calls_count,
        "total_tokens": record.total_tokens,
        "cost": record.cost,
        "latency": record.latency,
        "domain": task.domain,
        "difficulty": task.difficulty,
        "tool_error_count": len(traj.tool_errors()),
    }


# ---------------------------------------------------------------------------
# 执行评测
# ---------------------------------------------------------------------------

async def execute_run(
    db: AsyncSession,
    run_id: UUID,
    progress_cb=None,
) -> Dict[str, Any]:
    """跑完一个评测批次：逐任务执行 -> 评测 -> 落库 -> 汇总"""
    run = await db.get(AgentEvalRun, run_id)
    if not run:
        return {"error": f"评测批次 {run_id} 不存在"}

    # acks_late 重投保护：终态批次直接跳过，避免重复烧 token
    if run.status in ("completed", "cancelled"):
        return {"run_id": str(run_id), "status": f"already_{run.status}", "summary": run.summary}

    model = await db.get(Model, run.model_id) if run.model_id else None
    if model is None:
        run.status = "failed"
        run.error = "未配置被测模型"
        run.completed_at = datetime.utcnow()
        await db.commit()
        return {"error": run.error}

    tasks = (await db.execute(
        select(AgentTask).where(AgentTask.suite == run.suite).order_by(AgentTask.name)
    )).scalars().all()
    if not tasks:
        run.status = "failed"
        run.error = f"任务集 {run.suite} 没有任务，请先同步任务集"
        run.completed_at = datetime.utcnow()
        await db.commit()
        return {"error": run.error}

    config = run.config or {}
    # task_limit：只跑前 N 条任务，用于冒烟验证与小批量回归，避免每次都全量烧 token
    if config.get("task_limit"):
        tasks = tasks[: int(config["task_limit"])]
    repeats = max(1, int(config.get("repeats") or 1))
    judge_model = model
    if config.get("judge_model_id"):
        judge_model = await db.get(Model, UUID(str(config["judge_model_id"]))) or model

    runner_config = RunnerConfig(
        max_steps=int(config.get("max_steps") or 10),
        temperature=float(config.get("temperature") if config.get("temperature") is not None else 0.0),
        max_tokens=int(config.get("max_tokens") or 1024),
        timeout=float(config.get("timeout") or 120.0),
    )
    attribution = bool(config.get("attribution"))

    run.status = "running"
    run.started_at = datetime.utcnow()
    run.error = None
    run.total_tasks = len(tasks) * repeats
    run.completed_tasks = 0
    run.progress = 0
    await db.commit()

    records: List[Dict[str, Any]] = []
    import time as _time

    try:
        for task in tasks:
            task_dict = task_to_dict(task)
            for rep in range(repeats):
                # 取消在任务边界生效：协作式取消，避免「假取消」
                await db.refresh(run, ["cancel_requested", "status"])
                if run.cancel_requested:
                    run.status = "cancelled"
                    run.completed_at = datetime.utcnow()
                    run.summary = aggregate(records) if records else None
                    await db.commit()
                    return {"run_id": str(run_id), "status": "cancelled",
                            "completed": len(records)}

                env = MockToolEnv(task.initial_state or {})
                runner = ReActRunner(model, env, runner_config)
                started = _time.perf_counter()
                traj = await runner.run(task.instruction, list(task.tools or []))
                latency = _time.perf_counter() - started

                result = await evaluate_with_judge(task_dict, traj, judge_model, attribution)
                record = await persist_trajectory(db, run, task, traj, result, rep, latency)
                records.append(_record_summary(task, traj, result, record))

                run.completed_tasks = len(records)
                run.progress = int(len(records) * 100 / max(1, run.total_tasks))
                await db.commit()

                if progress_cb:
                    progress_cb(run.progress, len(records), run.total_tasks)

        run.summary = aggregate(records)
        run.status = "completed"
        run.completed_at = datetime.utcnow()
        await db.commit()
        return {"run_id": str(run_id), "status": "completed", "summary": run.summary}

    except Exception as e:
        logger.exception("Agent 评测批次失败")
        await db.rollback()
        run = await db.get(AgentEvalRun, run_id)
        if run:
            run.status = "failed"
            run.error = f"{type(e).__name__}: {e}"
            run.completed_at = datetime.utcnow()
            if records:
                run.summary = aggregate(records)
            await db.commit()
        return {"error": format_error(e)}


# ---------------------------------------------------------------------------
# 外部轨迹导入（离线评测，不消耗模型额度）
# ---------------------------------------------------------------------------

async def import_trajectories(
    db: AsyncSession,
    run: AgentEvalRun,
    items: List[Dict[str, Any]],
    judge_model: Optional[Model] = None,
) -> Dict[str, Any]:
    """导入外部轨迹并直接评测。

    items 每条：{"task_name" 或 "task_id", "trajectory": {...}, "repeat_index": 0}
    trajectory 支持 messages / steps / actions / function_calls / turns。
    """
    tasks = (await db.execute(
        select(AgentTask).where(AgentTask.suite == run.suite)
    )).scalars().all()
    by_name = {t.name: t for t in tasks}
    by_id = {str(t.id): t for t in tasks}
    meta_by_id = {str(t.id): (t.domain, t.difficulty) for t in tasks}

    # 导入前的存量轨迹快照：汇总要把多次导入的结果合在一起看
    existing = (await db.execute(
        select(AgentTrajectory).where(AgentTrajectory.run_id == run.id)
    )).scalars().all()
    prior: List[Dict[str, Any]] = []
    for tr in existing:
        domain, difficulty = meta_by_id.get(str(tr.task_id), (None, None))
        prior.append({
            "task_id": str(tr.task_id),
            "repeat_index": tr.repeat_index,
            "success": tr.success,
            "scores": tr.scores or {},
            "failure_category": tr.failure_category,
            "steps_count": tr.steps_count,
            "tool_calls_count": tr.tool_calls_count,
            "total_tokens": tr.total_tokens,
            "cost": tr.cost,
            "latency": tr.latency,
            "domain": domain,
            "difficulty": difficulty,
            "tool_error_count": (tr.details or {}).get("tool_error_count", 0),
        })

    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for i, item in enumerate(items):
        task = by_name.get(item.get("task_name")) or by_id.get(str(item.get("task_id")))
        if task is None:
            errors.append({"index": i, "error": "任务不存在（需给 task_name 或 task_id）"})
            continue
        try:
            traj = from_record(item.get("trajectory") or {})
        except ValueError as e:
            errors.append({"index": i, "error": format_error(e)})
            continue

        result = await evaluate_with_judge(
            task_to_dict(task), traj, judge_model,
            bool((run.config or {}).get("attribution")),
        )
        record = await persist_trajectory(
            db, run, task, traj, result, int(item.get("repeat_index") or 0), 0.0
        )
        records.append(_record_summary(task, traj, result, record))

    all_records = prior + records

    run.total_tasks = len(all_records)
    run.completed_tasks = len(all_records)
    run.progress = 100
    run.summary = aggregate(all_records)
    if run.status in ("pending", "running"):
        run.status = "completed"
        run.completed_at = datetime.utcnow()
    await db.commit()

    return {
        "imported": len(records),
        "errors": errors,
        "summary": run.summary,
    }
