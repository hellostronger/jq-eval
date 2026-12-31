# Agent 评测指标：任务级成功判定 + 轨迹级指标 + 失败归因 + 汇总
#
# 全部是纯函数（LLM 裁判通过 judge 回调注入），因此可以脱离数据库与网络单测。
# 指标设计参考业界通行做法：
#   - 任务成功率 / pass@k：tau-bench 的核心口径
#   - 工具选择与参数：BFCL 的 function call 评测维度
#   - 轨迹匹配：严格 / 顺序无关 / 前缀三档，避免「顺序不同就算错」这种过严判定
#   - 失败归因：把「没成功」拆成模型推理 / 上下文缺失 / 工具错误 / 执行环境 / 超时，
#     对应 JD 里「分析问题来自模型、上下文、工具还是执行系统」
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from .trajectory import (
    STEP_TOOL_CALL,
    STATUS_ERROR,
    STATUS_MAX_STEPS,
    STATUS_TIMEOUT,
    Trajectory,
)

# 失败归因类别
FAILURE_MODEL_REASONING = "model_reasoning"  # 选错工具 / 漏调 / 循环 / 答非所问
FAILURE_CONTEXT_MISSING = "context_missing"  # 任务信息不足，模型合理地要求澄清
FAILURE_TOOL_ERROR = "tool_error"  # 工具报错或参数用错
FAILURE_EXECUTION_ENV = "execution_env"  # 沙箱 / 系统异常
FAILURE_TIMEOUT = "timeout"  # 超时未完成

FAILURE_CATEGORIES = (
    FAILURE_MODEL_REASONING,
    FAILURE_CONTEXT_MISSING,
    FAILURE_TOOL_ERROR,
    FAILURE_EXECUTION_ENV,
    FAILURE_TIMEOUT,
)

# 判定 LLM 裁判的回调签名：judge(rubric, trajectory) -> (passed: bool, reason: str)
Judge = Callable[[str, Trajectory], Tuple[bool, str]]


# ---------------------------------------------------------------------------
# 状态路径取值
# ---------------------------------------------------------------------------

def resolve_path(state: Any, path: str) -> Tuple[bool, Any]:
    """按点路径取值，支持 dict 键与 list 下标。

    返回 (是否存在, 值)。路径不存在时返回 (False, None)，调用方据此判定失败。
    """
    if not path:
        return False, None
    cur = state
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return False, None
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                i = int(part)
            except ValueError:
                return False, None
            if i < 0 or i >= len(cur):
                return False, None
            cur = cur[i]
        else:
            return False, None
    return True, cur


def _values_equal(actual: Any, expected: Any) -> bool:
    """宽松相等：数字与字符串互转后比较，避免 "2" 与 2 这种伪不匹配"""
    if actual == expected:
        return True
    if isinstance(actual, bool) or isinstance(expected, bool):
        return False
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return float(actual) == float(expected)
    if isinstance(actual, (int, float)) and isinstance(expected, str):
        try:
            return float(actual) == float(expected)
        except ValueError:
            return False
    if isinstance(actual, str) and isinstance(expected, (int, float)):
        try:
            return float(actual) == float(expected)
        except ValueError:
            return False
    return False


# ---------------------------------------------------------------------------
# 任务成功判定
# ---------------------------------------------------------------------------

def _check_one(rule: Dict[str, Any], traj: Trajectory, judge: Optional[Judge]) -> Dict[str, Any]:
    """判定单条验收规则，返回 {type, passed, detail}"""
    rtype = rule.get("type")
    state = traj.final_state or {}
    answer = traj.final_answer or ""

    if rtype == "state_equals":
        ok, value = resolve_path(state, rule.get("path", ""))
        passed = ok and _values_equal(value, rule.get("value"))
        return {"type": rtype, "passed": passed,
                "detail": f"path={rule.get('path')} actual={value!r} expected={rule.get('value')!r}"}

    if rtype == "state_contains":
        ok, value = resolve_path(state, rule.get("path", ""))
        expected = rule.get("value")
        passed = ok and _container_contains(value, expected)
        return {"type": rtype, "passed": passed,
                "detail": f"path={rule.get('path')} actual={value!r} expect_contains={expected!r}"}

    if rtype == "state_exists":
        ok, value = resolve_path(state, rule.get("path", ""))
        return {"type": rtype, "passed": ok, "detail": f"path={rule.get('path')} exists={ok}"}

    if rtype == "answer_contains":
        expected = str(rule.get("value", ""))
        passed = expected.lower() in answer.lower()
        return {"type": rtype, "passed": passed, "detail": f"expect_contains={expected!r}"}

    if rtype == "answer_regex":
        pattern = rule.get("pattern", "")
        try:
            passed = bool(re.search(pattern, answer, re.IGNORECASE))
        except re.error as e:
            return {"type": rtype, "passed": False, "detail": f"正则非法: {e}"}
        return {"type": rtype, "passed": passed, "detail": f"pattern={pattern!r}"}

    if rtype == "tool_called":
        tool = rule.get("tool", "")
        passed = tool in traj.tool_sequence()
        return {"type": rtype, "passed": passed, "detail": f"tool={tool} actual={traj.tool_sequence()}"}

    if rtype == "no_tool_error":
        errors = traj.tool_errors()
        return {"type": rtype, "passed": not errors,
                "detail": f"tool_errors={len(errors)}"}

    if rtype == "_prejudged":
        # engine 层已用裁判模型异步判过，这里只取结论
        return {"type": rtype, "passed": bool(rule.get("passed")),
                "detail": rule.get("detail", "")}

    if rtype == "llm_judge":
        rubric = rule.get("rubric", "")
        if judge is None:
            return {"type": rtype, "passed": False, "detail": "未配置裁判模型，llm_judge 规则跳过"}
        try:
            passed, reason = judge(rubric, traj)
        except Exception as e:  # 裁判失败不应让整批任务崩掉
            return {"type": rtype, "passed": False, "detail": f"裁判调用失败: {e}"}
        return {"type": rtype, "passed": bool(passed), "detail": reason}

    return {"type": rtype, "passed": False, "detail": f"未知的验收规则类型: {rtype!r}"}


def _container_contains(container: Any, expected: Any) -> bool:
    if isinstance(container, list):
        return any(_values_equal(item, expected) for item in container)
    if isinstance(container, dict):
        return any(_values_equal(v, expected) for v in container.values())
    if isinstance(container, str):
        return str(expected).lower() in container.lower()
    return _values_equal(container, expected)


def check_success(
    check: Optional[Dict[str, Any]],
    traj: Trajectory,
    judge: Optional[Judge] = None,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """按 success_check 判定任务是否成功。

    支持 {"all": [...]} / {"any": [...]} 组合；规则缺失时退化为「有最终答复且无工具错误」。
    """
    if not check:
        passed = bool(traj.final_answer.strip()) and not traj.tool_errors()
        return passed, [{"type": "default", "passed": passed,
                         "detail": "无验收规则：有最终答复且无工具错误"}]

    if "all" in check:
        details = [_check_one(r, traj, judge) for r in check["all"]]
        return all(d["passed"] for d in details), details
    if "any" in check:
        details = [_check_one(r, traj, judge) for r in check["any"]]
        return any(d["passed"] for d in details), details

    detail = _check_one(check, traj, judge)
    return detail["passed"], [detail]


# ---------------------------------------------------------------------------
# 轨迹级指标
# ---------------------------------------------------------------------------

def tool_selection_scores(
    expected: Optional[List[str]], actual: List[str]
) -> Dict[str, Optional[float]]:
    """工具选择精确率 / 召回率 / F1（集合语义，重复调用只算一次）

    expected=None 表示「期望未知」（例如从代理日志还原的观测轨迹），指标不适用，返回 None；
    expected=[] 仍表示「任务本不需要工具」。
    """
    if expected is None:
        return {"precision": None, "recall": None, "f1": None}
    exp_set = set(expected or [])
    act_set = set(actual or [])
    if not exp_set:
        # 任务本不需要工具：没调工具满分，多调工具全算误报
        precision = 1.0 if not act_set else 0.0
        return {"precision": precision, "recall": 1.0,
                "f1": 1.0 if not act_set else 0.0}

    hit = len(exp_set & act_set)
    precision = hit / len(act_set) if act_set else 0.0
    recall = hit / len(exp_set)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def args_match_scores(
    expected_args: Dict[str, Dict[str, Any]],
    traj: Trajectory,
) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """关键参数断言命中率。

    expected_args: {tool_name: {arg: value}}。只要存在一次调用满足该工具的全部断言即算命中，
    避免「调了两次、一次对一次错」被简单平均掩盖。
    """
    if not expected_args:
        return None, []

    calls_by_tool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for call, _ in traj.paired_tool_calls():
        if call.tool_name:
            calls_by_tool[call.tool_name].append(call.tool_args or {})

    details: List[Dict[str, Any]] = []
    hits = 0
    for tool, assertions in expected_args.items():
        matched = False
        observed: List[Dict[str, Any]] = []
        for args in calls_by_tool.get(tool, []):
            observed.append(args)
            if all(_values_equal(args.get(k), v) for k, v in (assertions or {}).items()):
                matched = True
                break
        hits += 1 if matched else 0
        details.append({"tool": tool, "expected": assertions, "matched": matched,
                        "observed": observed[:3]})

    return hits / len(expected_args), details


def trajectory_match_scores(
    expected_sequence: List[str],
    actual_sequence: List[str],
) -> Dict[str, Optional[float]]:
    """轨迹匹配三档。

    strict：完全一致；unordered：多重集合一致（顺序无关）；
    prefix：前 len(expected) 步一致（允许后续追加查询/确认步骤）。
    期望序列为空时返回 None，表示该指标不适用，聚合时跳过。
    """
    if not expected_sequence:
        return {"strict": None, "unordered": None, "prefix": None}

    exp = list(expected_sequence)
    act = list(actual_sequence)
    strict = 1.0 if act == exp else 0.0
    unordered = 1.0 if Counter(act) == Counter(exp) else 0.0
    prefix = 1.0 if act[: len(exp)] == exp else 0.0
    return {"strict": strict, "unordered": unordered, "prefix": prefix}


def step_efficiency(optimal_steps: Optional[int], actual_tool_calls: int) -> Tuple[Optional[float], int]:
    """步数效率 = 参考步数 / 实际工具调用数（上限 1），并返回冗余步数"""
    if not optimal_steps or optimal_steps <= 0:
        return None, 0
    actual = max(actual_tool_calls, 1)
    score = min(1.0, optimal_steps / actual)
    redundant = max(0, actual_tool_calls - optimal_steps)
    return score, redundant


# ---------------------------------------------------------------------------
# 失败归因
# ---------------------------------------------------------------------------

def classify_failure(
    task: Dict[str, Any],
    traj: Trajectory,
    success: bool,
    arg_details: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Optional[str], str]:
    """规则版失败归因，返回 (类别, 理由)。成功时返回 (None, "")。

    LLM 裁判可以在 engine 层覆盖这里的结论；规则版保证没有裁判模型时也有可用归因。
    """
    if success:
        return None, ""

    if traj.status == STATUS_TIMEOUT:
        return FAILURE_TIMEOUT, "执行超时未完成"
    if traj.status == STATUS_ERROR:
        return FAILURE_EXECUTION_ENV, f"执行异常: {traj.error or '未知错误'}"

    tool_errors = traj.tool_errors()
    if tool_errors:
        first = tool_errors[0]
        return FAILURE_TOOL_ERROR, f"工具 {first.tool_name or ''} 执行失败: {first.error or first.tool_result}"

    calls = [(s.tool_name, repr(s.tool_args)) for s in traj.tool_call_steps()]
    repeated = [k for k, v in Counter(calls).items() if v >= 3]
    if repeated:
        return FAILURE_MODEL_REASONING, f"同一调用重复 3 次以上，疑似循环: {repeated[0][0]}"

    expected_tools = task.get("expected_tools") or []
    actual_tools = set(traj.tool_sequence())
    if expected_tools and not actual_tools:
        return FAILURE_MODEL_REASONING, "未调用任何工具"
    missing = [t for t in expected_tools if t not in actual_tools]
    if missing:
        return FAILURE_MODEL_REASONING, f"漏调工具: {', '.join(missing)}"

    if arg_details and any(not d.get("matched") for d in arg_details):
        bad = [d["tool"] for d in arg_details if not d.get("matched")]
        return FAILURE_TOOL_ERROR, f"工具参数不符合预期: {', '.join(bad)}"

    if traj.status == STATUS_MAX_STEPS:
        return FAILURE_MODEL_REASONING, "达到步数上限仍未收敛"

    return FAILURE_MODEL_REASONING, "终态未达成验收规则"


ATTRIBUTION_PROMPT = """你在做 Agent 失败归因。下面是一次任务执行的完整记录。

【任务指令】
{instruction}

【可用工具】
{tools}

【执行步骤】
{steps}

【最终答复】
{final_answer}

【验收结果】
未通过。规则判定明细：
{check_details}

请判断失败根因属于以下哪一类，只输出一行 JSON：
- model_reasoning：模型自身推理问题（选错工具、漏调、循环、提前放弃、答非所问）
- context_missing：任务或上下文信息不足，模型合理地要求澄清
- tool_error：工具本身报错，或参数用错
- execution_env：执行环境异常
- timeout：超时

输出格式：{{"category": "<类别>", "reason": "<一句话理由>"}}"""


def build_attribution_prompt(
    task: Dict[str, Any],
    traj: Trajectory,
    check_details: List[Dict[str, Any]],
) -> str:
    """构造失败归因提示词（纯函数，便于单测）"""
    lines = []
    for s in traj.steps:
        if s.step_type == STEP_TOOL_CALL:
            lines.append(f"{s.idx}. 调用 {s.tool_name}({s.tool_args})")
        elif s.step_type == "tool_result":
            lines.append(f"{s.idx}. 返回 {s.tool_result}")
        else:
            lines.append(f"{s.idx}. {s.step_type}: {(s.content or '')[:200]}")
    return ATTRIBUTION_PROMPT.format(
        instruction=task.get("instruction", ""),
        tools=", ".join(task.get("tools") or []) or "（无）",
        steps="\n".join(lines) or "（无步骤）",
        final_answer=(traj.final_answer or "（无）")[:500],
        check_details="; ".join(f"{d.get('type')}: {d.get('detail')}" for d in check_details),
    )


def parse_attribution(text: str) -> Optional[Tuple[str, str]]:
    """解析裁判返回的归因 JSON，非法类别或解析失败返回 None（调用方保留规则结论）"""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    import json
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    category = data.get("category")
    if category not in FAILURE_CATEGORIES:
        return None
    return category, str(data.get("reason") or "")[:500]


# ---------------------------------------------------------------------------
# 单条轨迹评测
# ---------------------------------------------------------------------------

def evaluate_trajectory(
    task: Dict[str, Any],
    traj: Trajectory,
    judge: Optional[Judge] = None,
) -> Dict[str, Any]:
    """对一条轨迹算全套指标。

    task: AgentTask 的字典视图（instruction/tools/expected_*/success_check/optimal_steps）
    返回 {success, scores, details, failure_category, failure_reason}
    """
    unsupervised = bool(task.get("unsupervised"))
    if unsupervised:
        # 观测轨迹（代理日志还原）没有任务定义：成功与否无从判定，只算与期望无关的指标
        success, check_details = None, [{
            "type": "unsupervised",
            "passed": None,
            "detail": "无任务定义，不做成功判定",
        }]
    else:
        success, check_details = check_success(task.get("success_check"), traj, judge)

    actual_seq = traj.tool_sequence()
    # 显式传 None 表示期望未知；键缺失按「不需要工具」处理
    selection = tool_selection_scores(task.get("expected_tools", []), actual_seq)
    args_score, arg_details = args_match_scores(task.get("expected_args") or {}, traj)
    match_scores = trajectory_match_scores(task.get("expected_sequence") or [], actual_seq)
    efficiency, redundant = step_efficiency(task.get("optimal_steps"), len(actual_seq))

    scores: Dict[str, Optional[float]] = {
        "task_success": None if success is None else (1.0 if success else 0.0),
        "tool_selection_precision": selection["precision"],
        "tool_selection_recall": selection["recall"],
        "tool_selection_f1": selection["f1"],
        "tool_args_match": args_score,
        "trajectory_match_strict": match_scores["strict"],
        "trajectory_match_unordered": match_scores["unordered"],
        "trajectory_match_prefix": match_scores["prefix"],
        "step_efficiency": efficiency,
    }

    if success is None:
        category, reason = None, ""
    else:
        category, reason = classify_failure(task, traj, success, arg_details)

    details = {
        "check": check_details,
        "args": arg_details,
        "tool_sequence": actual_seq,
        "expected_sequence": task.get("expected_sequence") or [],
        "redundant_steps": redundant,
        "tool_error_count": len(traj.tool_errors()),
        "failure_reason": reason,
    }

    return {
        "success": success,
        "scores": scores,
        "details": details,
        "failure_category": category,
        "failure_reason": reason,
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """把逐条轨迹结果汇总成批次报告。

    records 每条需含：task_id, repeat_index, success, scores, failure_category,
    steps_count, tool_calls_count, total_tokens, cost, latency, domain, difficulty
    """
    if not records:
        return {"trajectory_count": 0, "task_count": 0, "metrics": {}}

    by_task: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_task[r.get("task_id")].append(r)

    metric_values: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        for name, value in (r.get("scores") or {}).items():
            if isinstance(value, (int, float)):
                metric_values[name].append(float(value))

    metrics_summary = {}
    for name, values in metric_values.items():
        metrics_summary[name] = {
            "mean": round(_mean(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "count": len(values),
        }

    # success 为 None 表示该轨迹没有任务定义（观测轨迹），不参与成功率与 pass@k
    scored = [r for r in records if r.get("success") is not None]
    scored_tasks = [
        [x for x in items if x.get("success") is not None]
        for items in by_task.values()
    ]
    scored_tasks = [items for items in scored_tasks if items]

    k = max(len(v) for v in by_task.values())
    pass_at_k = (
        round(sum(1 for v in scored_tasks if any(x.get("success") for x in v)) / len(scored_tasks), 4)
        if scored_tasks else None
    )
    pass_all = (
        round(sum(1 for v in scored_tasks if all(x.get("success") for x in v)) / len(scored_tasks), 4)
        if scored_tasks else None
    )

    failure_distribution = Counter(
        r.get("failure_category") for r in records if r.get("failure_category")
    )
    tool_error_trajectories = sum(1 for r in records if (r.get("tool_error_count") or 0) > 0)

    def _breakdown(key: str) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in records:
            groups[str(r.get(key) or "unknown")].append(r)
        out: Dict[str, Any] = {}
        for name, items in sorted(groups.items()):
            hits = [x for x in items if x.get("success") is not None]
            out[name] = {
                "count": len(items),
                "success_rate": (
                    round(sum(1 for x in hits if x.get("success")) / len(hits), 4) if hits else None
                ),
            }
        return out

    return {
        "task_count": len(by_task),
        "trajectory_count": len(records),
        "repeats": k,
        "success_rate": (
            round(sum(1 for r in scored if r.get("success")) / len(scored), 4) if scored else None
        ),
        "scored_trajectories": len(scored),
        "unscored_trajectories": len(records) - len(scored),
        "status_distribution": dict(Counter(
            r.get("status") for r in records if r.get("status")
        )),
        "pass_at_k": pass_at_k,
        "pass_all_k": pass_all,
        "metrics": metrics_summary,
        "avg_steps": round(_mean([r.get("steps_count") or 0 for r in records]) or 0, 2),
        "avg_tool_calls": round(_mean([r.get("tool_calls_count") or 0 for r in records]) or 0, 2),
        "avg_tokens": round(_mean([r.get("total_tokens") or 0 for r in records]) or 0, 1),
        "avg_cost": round(_mean([r.get("cost") or 0 for r in records]) or 0, 6),
        "avg_latency": round(_mean([r.get("latency") or 0 for r in records]) or 0, 2),
        "tool_error_rate": round(tool_error_trajectories / len(records), 4),
        "failure_distribution": dict(failure_distribution),
        "by_domain": _breakdown("domain"),
        "by_difficulty": _breakdown("difficulty"),
    }
