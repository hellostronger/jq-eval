# Agent 轨迹规范化：把不同来源的消息/日志统一成「步骤序列」
#
# 采集入口有三类，全部收敛到 Trajectory：
#   1. OpenAI / Anthropic 消息历史（代理转发、runner 内部循环都产出这种）
#   2. 内部 steps 数组（前端回放、落库重放）
#   3. 外部基准的 JSONL 记录（tau-bench 的 actions、BFCL 的 function_calls）
# 纯函数、无 IO，方便单测。
import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

STEP_THOUGHT = "thought"
STEP_TOOL_CALL = "tool_call"
STEP_TOOL_RESULT = "tool_result"
STEP_FINAL = "final"

# 轨迹结束状态
STATUS_COMPLETED = "completed"
STATUS_MAX_STEPS = "max_steps"
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"
# 日志还原的会话在最后一轮以工具调用结束时，工具结果尚未返回，轨迹不完整
STATUS_INCOMPLETE = "incomplete"


@dataclass
class Step:
    """轨迹中的一步"""
    idx: int
    step_type: str
    content: str = ""
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    tool_result: Optional[Any] = None
    tool_call_id: Optional[str] = None
    latency: Optional[float] = None
    tokens: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Trajectory:
    """一条完整轨迹"""
    steps: List[Step] = field(default_factory=list)
    final_answer: str = ""
    final_state: Dict[str, Any] = field(default_factory=dict)
    usage: Dict[str, int] = field(default_factory=dict)
    status: str = STATUS_COMPLETED
    error: Optional[str] = None

    # ---------------- 便捷视图 ----------------

    def tool_call_steps(self) -> List[Step]:
        return [s for s in self.steps if s.step_type == STEP_TOOL_CALL]

    def tool_sequence(self) -> List[str]:
        """按发生顺序的工具名序列（轨迹匹配、工具选择指标都用它）"""
        return [s.tool_name for s in self.steps if s.step_type == STEP_TOOL_CALL and s.tool_name]

    def paired_tool_calls(self) -> List[Tuple[Step, Optional[Step]]]:
        """把 tool_call 与对应的 tool_result 配对。

        优先按 tool_call_id 精确匹配；外部日志常常没有 id，退化为按顺序配对。
        """
        results_by_id: Dict[str, Step] = {}
        ordered_results: List[Step] = []
        for s in self.steps:
            if s.step_type != STEP_TOOL_RESULT:
                continue
            if s.tool_call_id:
                results_by_id[s.tool_call_id] = s
            ordered_results.append(s)

        used = set()
        pairs: List[Tuple[Step, Optional[Step]]] = []
        for call in self.tool_call_steps():
            matched = None
            if call.tool_call_id and call.tool_call_id in results_by_id:
                matched = results_by_id[call.tool_call_id]
            else:
                for r in ordered_results:
                    if id(r) in used:
                        continue
                    if r.tool_name and call.tool_name and r.tool_name != call.tool_name:
                        continue
                    matched = r
                    break
            if matched is not None:
                used.add(id(matched))
            pairs.append((call, matched))
        return pairs

    def tool_errors(self) -> List[Step]:
        """执行失败的工具返回（工具报错或参数非法）"""
        return [
            s for s in self.steps
            if s.step_type == STEP_TOOL_RESULT and (s.error or _result_is_error(s.tool_result))
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "final_state": self.final_state,
            "usage": self.usage,
            "status": self.status,
            "error": self.error,
        }


def _result_is_error(result: Any) -> bool:
    """工具返回体是否表示失败。

    mock 环境与真实 API 常见两种约定：{"error": "..."} 或 {"ok": false, ...}。
    """
    if isinstance(result, dict):
        if result.get("error"):
            return True
        if result.get("ok") is False:
            return True
        if result.get("success") is False:
            return True
    return False


def _parse_args(raw: Any) -> Dict[str, Any]:
    """工具参数可能是 dict，也可能是 JSON 字符串（OpenAI 协议就是字符串）"""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    return {"_value": raw}


def _text_of(content: Any) -> str:
    """把消息 content 聚合成纯文本（content 可能是 str，也可能是 block 数组）"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text") or "")
        return "\n".join(p for p in parts if p)
    return str(content)


def _looks_anthropic(messages: List[Dict[str, Any]]) -> bool:
    """Anthropic 消息的 content 是 block 数组，且工具块叫 tool_use/tool_result"""
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result"):
                    return True
    return False


def normalize_openai_messages(messages: List[Dict[str, Any]]) -> Trajectory:
    """OpenAI 协议消息历史 -> Trajectory"""
    traj = Trajectory()
    idx = 0
    last_assistant_text = ""

    for m in messages:
        role = m.get("role")
        if role == "assistant":
            text = _text_of(m.get("content"))
            tool_calls = m.get("tool_calls") or []
            if text.strip():
                traj.steps.append(Step(idx=idx, step_type=STEP_THOUGHT, content=text))
                idx += 1
                last_assistant_text = text
            for tc in tool_calls:
                fn = tc.get("function") or {}
                traj.steps.append(Step(
                    idx=idx,
                    step_type=STEP_TOOL_CALL,
                    tool_name=fn.get("name") or tc.get("name"),
                    tool_args=_parse_args(fn.get("arguments") if "arguments" in fn else tc.get("arguments")),
                    tool_call_id=tc.get("id"),
                ))
                idx += 1
        elif role == "tool":
            traj.steps.append(Step(
                idx=idx,
                step_type=STEP_TOOL_RESULT,
                tool_name=m.get("name"),
                tool_call_id=m.get("tool_call_id"),
                tool_result=_maybe_json(m.get("content")),
            ))
            idx += 1
        elif role == "assistant":
            last_assistant_text = _text_of(m.get("content"))

    traj.final_answer = last_assistant_text
    if traj.steps and traj.steps[-1].step_type == STEP_THOUGHT:
        traj.steps[-1].step_type = STEP_FINAL
    return traj


def normalize_anthropic_messages(messages: List[Dict[str, Any]]) -> Trajectory:
    """Anthropic 协议消息历史 -> Trajectory"""
    traj = Trajectory()
    idx = 0
    last_text = ""

    for m in messages:
        content = m.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": _text_of(content)}]
        for block in blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text = block.get("text") or ""
                if text.strip():
                    traj.steps.append(Step(idx=idx, step_type=STEP_THOUGHT, content=text))
                    idx += 1
                    last_text = text
            elif btype == "tool_use":
                traj.steps.append(Step(
                    idx=idx,
                    step_type=STEP_TOOL_CALL,
                    tool_name=block.get("name"),
                    tool_args=_parse_args(block.get("input")),
                    tool_call_id=block.get("id"),
                ))
                idx += 1
            elif btype == "tool_result":
                traj.steps.append(Step(
                    idx=idx,
                    step_type=STEP_TOOL_RESULT,
                    tool_call_id=block.get("tool_use_id"),
                    tool_result=_maybe_json(block.get("content")),
                    error=block.get("is_error") and "tool_result is_error" or None,
                ))
                idx += 1

    traj.final_answer = last_text
    if traj.steps and traj.steps[-1].step_type == STEP_THOUGHT:
        traj.steps[-1].step_type = STEP_FINAL
    return traj


def _maybe_json(value: Any) -> Any:
    """工具返回常被序列化成字符串，能解析就解析，解析不了原样保留"""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except (json.JSONDecodeError, ValueError):
                return value
    if isinstance(value, list):
        # Anthropic 的 tool_result content 可能是 block 数组
        texts = [
            b.get("text") for b in value
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        if texts:
            return _maybe_json("\n".join(t for t in texts if t))
    return value


def normalize_messages(messages: List[Dict[str, Any]]) -> Trajectory:
    """自动探测协议并规范化"""
    if _looks_anthropic(messages):
        return normalize_anthropic_messages(messages)
    return normalize_openai_messages(messages)


def from_steps(steps: List[Dict[str, Any]]) -> Trajectory:
    """内部 steps 数组 -> Trajectory（落库重放 / 前端回放用）"""
    traj = Trajectory()
    for i, raw in enumerate(steps):
        traj.steps.append(Step(
            idx=raw.get("idx", i),
            step_type=raw.get("step_type") or STEP_THOUGHT,
            content=raw.get("content") or "",
            tool_name=raw.get("tool_name"),
            tool_args=raw.get("tool_args"),
            tool_result=raw.get("tool_result"),
            tool_call_id=raw.get("tool_call_id"),
            latency=raw.get("latency"),
            tokens=raw.get("tokens"),
            error=raw.get("error"),
        ))
    for s in reversed(traj.steps):
        if s.step_type in (STEP_FINAL, STEP_THOUGHT) and s.content:
            traj.final_answer = s.content
            break
    return traj


def from_actions(actions: List[Dict[str, Any]], outputs: Optional[List[Any]] = None) -> Trajectory:
    """tau-bench 风格记录 -> Trajectory。

    actions: [{"name": ..., "kwargs": {...}}]，outputs 为对应返回（可缺省）。
    """
    traj = Trajectory()
    idx = 0
    for i, action in enumerate(actions):
        traj.steps.append(Step(
            idx=idx,
            step_type=STEP_TOOL_CALL,
            tool_name=action.get("name"),
            tool_args=_parse_args(action.get("kwargs") or action.get("arguments")),
        ))
        idx += 1
        if outputs and i < len(outputs):
            traj.steps.append(Step(
                idx=idx,
                step_type=STEP_TOOL_RESULT,
                tool_name=action.get("name"),
                tool_result=outputs[i],
            ))
            idx += 1
    return traj


def from_function_calls(calls: List[Dict[str, Any]]) -> Trajectory:
    """BFCL 风格记录 -> Trajectory（只有调用，没有返回）"""
    traj = Trajectory()
    for i, call in enumerate(calls):
        traj.steps.append(Step(
            idx=i,
            step_type=STEP_TOOL_CALL,
            tool_name=call.get("name") or (call.get("function") or {}).get("name"),
            tool_args=_parse_args(
                call.get("arguments")
                if "arguments" in call
                else (call.get("function") or {}).get("arguments")
            ),
        ))
    return traj


def from_record(record: Dict[str, Any]) -> Trajectory:
    """外部 JSONL 记录 -> Trajectory，按字段自动判别来源。

    支持：messages（OpenAI/Anthropic）、steps（内部）、actions（tau-bench）、
    function_calls（BFCL）、turns（BFCL 多轮，内部再取 messages/function_calls）。
    """
    if not isinstance(record, dict):
        raise ValueError("轨迹记录必须是 JSON 对象")

    if record.get("steps"):
        traj = from_steps(record["steps"])
    elif record.get("messages"):
        traj = normalize_messages(record["messages"])
    elif record.get("actions"):
        traj = from_actions(record["actions"], record.get("outputs"))
    elif record.get("function_calls"):
        traj = from_function_calls(record["function_calls"])
    elif record.get("turns"):
        traj = Trajectory()
        for turn in record["turns"]:
            if not isinstance(turn, dict):
                continue
            sub = from_record(turn)
            for s in sub.steps:
                s.idx = len(traj.steps)
                traj.steps.append(s)
            if sub.final_answer:
                traj.final_answer = sub.final_answer
    else:
        raise ValueError("无法识别的轨迹记录：缺少 steps/messages/actions/function_calls/turns")

    # 记录里带的元信息优先覆盖推断值
    if record.get("final_answer"):
        traj.final_answer = record["final_answer"]
    if isinstance(record.get("final_state"), dict):
        traj.final_state = record["final_state"]
    if isinstance(record.get("usage"), dict):
        traj.usage = {k: int(v) for k, v in record["usage"].items() if isinstance(v, (int, float))}
    if record.get("status"):
        traj.status = record["status"]
    if record.get("error"):
        traj.error = record["error"]
    return traj


def renumber(traj: Trajectory) -> Trajectory:
    """重排 idx，保证连续（合并多段轨迹后用）"""
    for i, s in enumerate(traj.steps):
        s.idx = i
    return traj
