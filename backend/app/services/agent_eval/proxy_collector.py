# 代理调用日志 -> Agent 轨迹采集器
#
# 只读 model_request_logs，不改代理转发链路：代理已经把完整原始请求体落在
# params.raw_request 里（含 assistant.tool_calls / role=tool 消息 / tools 定义），
# 而 messages 列只存了 role+content、tool_calls 被丢弃，所以还原必须走 raw_request。
#
# 三个现实约束：
#   1. 代理从不填 session_id（实测 452 条全为 null），会话只能靠「消息前缀 + 时间窗 + 映射」推断
#   2. raw_request 的字符串叶子被截断到 16000 字符（防日志撑爆），长会话早期内容可能不全
#   3. 真实流量没有任务定义（无 expected_tools / success_check），只能算无监督指标
import hashlib
import json
import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.agent_eval import AgentEvalRun, AgentTask
from app.models.model_log import ModelRequestLog

from .engine import evaluate_with_judge, persist_trajectory, task_to_dict
from .metrics import aggregate
from .trajectory import (
    STATUS_COMPLETED,
    STATUS_INCOMPLETE,
    Trajectory,
    normalize_messages,
)

logger = logging.getLogger(__name__)

OBSERVED_SUITE = "proxy_observed"
SESSION_GAP_HOURS = 6  # 超过这个间隔就不算同一会话


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------

def _as_dict(raw: Any) -> Optional[Dict[str, Any]]:
    """raw_request 正常是 dict；被序列化成字符串时也能解析"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _msg_text(m: Dict[str, Any]) -> str:
    """消息的可比较文本（content 可能是 str，也可能是 block 数组）"""
    content = m.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                parts.append(str(b.get("text") or b.get("content") or ""))
            else:
                parts.append(str(b))
        text = " ".join(parts)
    else:
        text = ""
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        text += f"|{fn.get('name') or tc.get('name') or ''}"
    return text


def _fingerprint(messages: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """消息指纹序列：跳过 system（客户端会动态注入提示，前缀不稳定）"""
    fp = []
    for m in messages:
        role = m.get("role") or ""
        if role == "system":
            continue
        digest = hashlib.md5(_msg_text(m).encode("utf-8", "ignore")).hexdigest()
        fp.append((role, digest))
    return fp


def _has_tool_activity(messages: List[Dict[str, Any]]) -> bool:
    """是否是一次 Agent 执行：出现过工具调用或工具返回"""
    for m in messages:
        if m.get("tool_calls"):
            return True
        if m.get("role") == "tool":
            return True
        content = m.get("content")
        if isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result"):
                    return True
    return False


def _tool_names(raw: Dict[str, Any]) -> List[str]:
    """请求里声明的工具名（OpenAI 与 Anthropic 两种定义形态）"""
    names = []
    for t in raw.get("tools") or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") or {}
        name = fn.get("name") or t.get("name")
        if name and name not in names:
            names.append(name)
    return names


# 客户端（Qoder / Claude Code 等）会把环境信息、可用技能清单塞进第一条用户消息的
# <system-reminder> 块里，直接当任务指令会完全读不出用户意图
_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL | re.IGNORECASE)


def _clean_user_text(text: str) -> str:
    """去掉注入的 reminder 块，只留用户真实意图"""
    return _REMINDER_RE.sub(" ", text).strip()


def _first_user_text(messages: List[Dict[str, Any]]) -> str:
    """任务指令：优先取第一条去掉 reminder 后仍有内容的用户消息"""
    fallback = ""
    for m in messages:
        if m.get("role") != "user":
            continue
        raw = _msg_text(m).strip()
        if not raw:
            continue
        if not fallback:
            fallback = raw[:2000]
        cleaned = _clean_user_text(raw)
        if cleaned:
            return cleaned[:2000]
    return fallback


def _is_truncated(raw: Dict[str, Any]) -> bool:
    return "...[truncated]" in json.dumps(raw, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 会话聚合
# ---------------------------------------------------------------------------

class _Session:
    """一条推断出来的会话：客户端每轮都带完整历史，所以后一轮是前一轮的扩展"""

    def __init__(self, log: ModelRequestLog, messages: List[Dict[str, Any]], raw: Dict[str, Any]):
        self.first_log_id = log.id
        self.mapping_id = log.mapping_id
        self.last_time = log.created_at
        self.messages = messages
        self.raw = raw
        self.fingerprint = _fingerprint(messages)
        self.logs: List[ModelRequestLog] = [log]

    def try_extend(self, log: ModelRequestLog, messages: List[Dict[str, Any]],
                   raw: Dict[str, Any]) -> bool:
        """当前请求是否是本会话的下一轮"""
        if log.mapping_id != self.mapping_id:
            return False
        if log.created_at and self.last_time:
            if log.created_at - self.last_time > timedelta(hours=SESSION_GAP_HOURS):
                return False
        fp = _fingerprint(messages)
        if len(fp) < len(self.fingerprint):
            return False
        # 客户端每轮带全量历史：会话指纹必须是当前指纹的前缀
        if fp[: len(self.fingerprint)] != self.fingerprint:
            return False

        self.messages = messages
        self.raw = raw
        self.fingerprint = fp
        self.last_time = log.created_at or self.last_time
        self.logs.append(log)
        return True


# ---------------------------------------------------------------------------
# 轨迹还原
# ---------------------------------------------------------------------------

def _usage_of(log: ModelRequestLog) -> Dict[str, int]:
    meta = log.response_metadata or {}
    usage = meta.get("usage") or meta.get("usage_tokens") or {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def build_trajectory(session: _Session) -> Trajectory:
    """把会话最后一条请求的消息历史还原成轨迹。

    最后一轮响应如果以 tool_calls 结束，说明会话还没走完（工具结果没回来），
    而日志只存了响应文本、没存工具调用参数，所以这一轮的工具调用无法还原，
    标记为 incomplete 而不是假装完成了。
    """
    traj = normalize_messages(session.messages)

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    latency_ms = 0
    for log in session.logs:
        for k, v in _usage_of(log).items():
            usage[k] += v
        latency_ms += int(log.latency_ms or 0)
    traj.usage = usage

    last = session.logs[-1]
    finish_reason = ((last.response_metadata or {}).get("finish_reason") or "").strip()
    if finish_reason == "tool_calls":
        traj.status = STATUS_INCOMPLETE
        traj.error = "最后一轮以工具调用结束，日志未记录该轮工具调用参数，轨迹不完整"
    else:
        traj.status = STATUS_COMPLETED
        traj.final_answer = last.response or ""

    traj.final_state = {}
    return traj


# ---------------------------------------------------------------------------
# 采集主流程
# ---------------------------------------------------------------------------

async def collect_from_proxy(
    db: AsyncSession,
    *,
    limit: int = 500,
    since: Optional[datetime] = None,
    mapping_id: Optional[str] = None,
    dry_run: bool = False,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """从代理调用日志还原 Agent 轨迹并评测。

    dry_run=True 时只统计不落库，用于先看能采出多少会话。
    """
    stmt = (
        select(ModelRequestLog)
        .where(
            ModelRequestLog.source == "mapping",
            ModelRequestLog.request_type == "chat",
            ModelRequestLog.status == "success",
        )
        .order_by(ModelRequestLog.created_at)
        .limit(max(1, min(limit, 5000)))
    )
    if since is not None:
        stmt = stmt.where(ModelRequestLog.created_at >= since)
    if mapping_id:
        try:
            mid = UUID(str(mapping_id))
        except (ValueError, AttributeError, TypeError) as e:
            raise ValueError(f"mapping_id 不是合法 UUID: {mapping_id}") from e
        stmt = stmt.where(ModelRequestLog.mapping_id == mid)

    logs = (await db.execute(stmt)).scalars().all()

    sessions: List[_Session] = []
    skipped_no_raw = 0
    skipped_not_agent = 0

    for log in logs:
        params = log.params or {}
        raw = _as_dict(params.get("raw_request"))
        if not raw:
            skipped_no_raw += 1
            continue
        messages = raw.get("messages")
        if not isinstance(messages, list) or not messages:
            skipped_no_raw += 1
            continue
        if not _has_tool_activity(messages):
            skipped_not_agent += 1
            continue

        placed = False
        for s in sessions:
            if s.try_extend(log, messages, raw):
                placed = True
                break
        if not placed:
            sessions.append(_Session(log, messages, raw))

    stats = {
        "logs_scanned": len(logs),
        "sessions": len(sessions),
        "skipped_no_raw_request": skipped_no_raw,
        "skipped_not_agent": skipped_not_agent,
        "already_collected": 0,
        "collected": 0,
    }

    if dry_run or not sessions:
        return {"dry_run": dry_run, **stats, "run_id": None, "summary": None}

    # 已采集过的会话按任务名去重，保证重复调用不会翻倍
    existing_names = set((await db.execute(
        select(AgentTask.name).where(AgentTask.suite == OBSERVED_SUITE)
    )).scalars().all())
    pending = [s for s in sessions if f"proxy-{s.first_log_id}" not in existing_names]
    stats["already_collected"] = len(sessions) - len(pending)
    if not pending:
        # 全部会话都采过了：不建空批次，直接返回
        return {"dry_run": False, **stats, "run_id": None, "summary": None}

    first = pending[0]
    mapping_name = ((first.logs[0].params or {}).get("mapping_name")) or "proxy"
    run = AgentEvalRun(
        name=run_name or f"代理观测 {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
        description="由模型映射代理的调用日志还原的 Agent 轨迹（无任务定义，仅无监督指标）",
        suite=OBSERVED_SUITE,
        agent_kind="external",
        agent_label=mapping_name,
        config={"source": "proxy_logs", "session_gap_hours": SESSION_GAP_HOURS},
        status="running",
    )
    db.add(run)
    await db.flush()

    records: List[Dict[str, Any]] = []
    for session in pending:
        task_name = f"proxy-{session.first_log_id}"

        traj = build_trajectory(session)
        task = AgentTask(
            suite=OBSERVED_SUITE,
            name=task_name,
            instruction=_first_user_text(session.messages) or "（无用户消息）",
            initial_state={},
            tools=_tool_names(session.raw),
            expected_tools=[],  # 真实流量没有期望工具，工具选择指标不适用
            expected_sequence=[],
            expected_args={},
            success_check={},  # 默认判定：有最终答复且无工具错误
            optimal_steps=None,
            difficulty=None,
            domain="proxy",
            task_metadata={
                "source": "proxy_logs",
                "mapping_id": str(session.mapping_id) if session.mapping_id else None,
                "rounds": len(session.logs),
                "truncated": _is_truncated(session.raw),
                "expected_tools_known": False,
                "unsupervised": True,
            },
        )
        db.add(task)
        await db.flush()

        result = await evaluate_with_judge(task_to_dict(task), traj, None, False)
        result["details"]["observed"] = {
            "rounds": len(session.logs),
            "truncated_raw_request": _is_truncated(session.raw),
            "first_log_id": str(session.first_log_id),
        }
        record = await persist_trajectory(db, run, task, traj, result, 0, sum(
            int(l.latency_ms or 0) for l in session.logs
        ) / 1000)
        records.append({
            "task_id": str(task.id),
            "repeat_index": 0,
            "success": result["success"],
            "status": traj.status,
            "scores": result.get("scores") or {},
            "failure_category": result.get("failure_category"),
            "steps_count": record.steps_count,
            "tool_calls_count": record.tool_calls_count,
            "total_tokens": record.total_tokens,
            "cost": record.cost,
            "latency": record.latency,
            "domain": "proxy",
            "difficulty": None,
            "tool_error_count": len(traj.tool_errors()),
        })
        stats["collected"] += 1

    run.total_tasks = len(records)
    run.completed_tasks = len(records)
    run.progress = 100
    run.summary = aggregate(records)
    run.status = "completed"
    run.completed_at = datetime.utcnow()
    await db.commit()

    return {"dry_run": False, **stats, "run_id": str(run.id), "summary": run.summary}
