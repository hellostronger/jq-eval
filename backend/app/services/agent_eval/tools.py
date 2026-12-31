# Agent 评测用的确定性 mock 工具环境
#
# 评测 Agent 需要一个「可重复、可验收」的环境：同一初始状态 + 同一调用序列，
# 必须得到同一结果与同一终态，否则成功率不可比。因此这里不接真实外部系统，
# 全部工具基于 initial_state 的内存数据实现，写操作直接改状态，
# 终态（final_state）就是验收依据。
import ast
import copy
import operator
import re
from typing import Any, Callable, Dict, List, Optional


class ToolError(Exception):
    """工具执行失败（参数非法、对象不存在、业务规则不允许等）"""


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------

def _require(args: Dict[str, Any], *names: str) -> None:
    missing = [n for n in names if args.get(n) in (None, "")]
    if missing:
        raise ToolError(f"缺少必填参数: {', '.join(missing)}")


def _get(mapping: Dict[str, Any], key: Any, kind: str) -> Any:
    if key not in mapping:
        raise ToolError(f"{kind}不存在: {key}")
    return mapping[key]


# ---------------------------------------------------------------------------
# 安全计算器
# ---------------------------------------------------------------------------

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calc(expression: str) -> float:
    """只允许数字与四则运算的表达式求值（不 eval，挡掉任意代码执行）"""
    try:
        node = ast.parse(str(expression), mode="eval")
    except SyntaxError as e:
        raise ToolError(f"表达式非法: {e}") from e

    def _eval(n):
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(n.op)](_eval(n.left), _eval(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(n.op)](_eval(n.operand))
        raise ToolError("表达式只支持数字与四则运算")

    try:
        return _eval(node)
    except ToolError:
        raise
    except ZeroDivisionError as e:
        raise ToolError("除数不能为 0") from e
    except (OverflowError, ValueError) as e:
        raise ToolError(f"计算溢出或非法: {e}") from e


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------

def _get_user(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "user_id")
    return copy.deepcopy(_get(env.state["users"], args["user_id"], "用户"))


def _list_orders(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "user_id")
    user_id = args["user_id"]
    _get(env.state["users"], user_id, "用户")
    return [oid for oid, o in env.state["orders"].items() if o.get("user_id") == user_id]


def _list_all_orders(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    return list(env.state["orders"].keys())


def _get_order(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "order_id")
    return copy.deepcopy(_get(env.state["orders"], args["order_id"], "订单"))


def _refund_order(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "order_id", "amount")
    order = _get(env.state["orders"], args["order_id"], "订单")
    if order.get("status") not in ("paid", "shipped"):
        raise ToolError(f"订单状态为 {order.get('status')}，不支持退款")
    try:
        amount = float(args["amount"])
    except (TypeError, ValueError):
        raise ToolError(f"退款金额非法: {args['amount']}")
    if amount <= 0 or amount > float(order.get("amount", 0)):
        raise ToolError(f"退款金额 {amount} 超出可退上限 {order.get('amount')}")

    order["status"] = "refunded"
    order["refund_amount"] = amount
    order["refund_reason"] = args.get("reason") or "用户申请"
    refund = {
        "refund_id": f"R{len(env.state['refunds']) + 1:03d}",
        "order_id": args["order_id"],
        "amount": amount,
        "reason": order["refund_reason"],
    }
    env.state["refunds"].append(refund)
    return {"ok": True, **refund}


def _cancel_order(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "order_id")
    order = _get(env.state["orders"], args["order_id"], "订单")
    if order.get("status") != "paid":
        raise ToolError(f"订单状态为 {order.get('status')}，只有未发货订单可取消")
    order["status"] = "cancelled"
    order["cancel_reason"] = args.get("reason") or "用户取消"
    return {"ok": True, "order_id": args["order_id"], "status": "cancelled"}


def _create_ticket(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "title")
    priority = args.get("priority") or "normal"
    if priority not in ("high", "normal", "low"):
        raise ToolError(f"优先级非法: {priority}（可选 high/normal/low）")
    ticket = {
        "id": f"T{len(env.state['tickets']) + 1:03d}",
        "title": args["title"],
        "priority": priority,
        "assignee": args.get("assignee") or "unassigned",
        "status": "open",
    }
    env.state["tickets"].append(ticket)
    return copy.deepcopy(ticket)


def _update_ticket(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "ticket_id", "status")
    status = args["status"]
    if status not in ("open", "in_progress", "resolved", "closed"):
        raise ToolError(f"工单状态非法: {status}")
    for ticket in env.state["tickets"]:
        if ticket.get("id") == args["ticket_id"]:
            ticket["status"] = status
            return copy.deepcopy(ticket)
    raise ToolError(f"工单不存在: {args['ticket_id']}")


def _tokenize_query(query: str) -> List[str]:
    """把查询切成可匹配的词元。

    英文/编码按整词切；中文没有空格，按二元组切（外加单字兜底），
    否则「退货政策」这种整串在知识库里永远匹配不上「退款政策」。
    """
    tokens: List[str] = []
    for part in re.split(r"[\s，,。？?！!、]+", query.lower().strip()):
        if not part:
            continue
        if re.fullmatch(r"[a-z0-9_\-]+", part):
            tokens.append(part)
            continue
        if len(part) == 1:
            tokens.append(part)
            continue
        for i in range(len(part) - 1):
            tokens.append(part[i:i + 2])
    return tokens


def _search_kb(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "query")
    query = str(args["query"])
    top_k = int(args.get("top_k") or 3)
    tokens = _tokenize_query(query)
    scored = []
    for doc in env.state["kb"]:
        title = str(doc.get("title", "")).lower()
        content = str(doc.get("content", "")).lower()
        # 标题命中权重加倍：政策类问题里标题往往就是答案所在
        score = sum(2 for t in tokens if t in title) + sum(1 for t in tokens if t in content)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda x: -x[0])
    return [copy.deepcopy(d) for _, d in scored[:top_k]]


def _check_inventory(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "sku")
    sku = args["sku"]
    if sku not in env.state["inventory"]:
        raise ToolError(f"商品不存在: {sku}")
    return {"sku": sku, "stock": env.state["inventory"][sku]}


def _query_calendar(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "user_id", "date")
    user_id = args["user_id"]
    _get(env.state["users"], user_id, "用户")
    return copy.deepcopy(env.state["calendar"].get(user_id, {}).get(args["date"], []))


def _create_meeting(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "user_id", "date", "time", "title")
    user_id = args["user_id"]
    _get(env.state["users"], user_id, "用户")
    day = env.state["calendar"].setdefault(user_id, {}).setdefault(args["date"], [])
    entry = f"{args['time']} {args['title']}"
    if any(item.startswith(f"{args['time']} ") for item in day):
        raise ToolError(f"{args['date']} {args['time']} 已有日程安排，时间冲突")
    day.append(entry)
    day.sort()
    return {"ok": True, "user_id": user_id, "date": args["date"], "entry": entry}


def _cancel_meeting(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "user_id", "date", "time")
    user_id = args["user_id"]
    day = env.state["calendar"].get(user_id, {}).get(args["date"], [])
    prefix = f"{args['time']} "
    remaining = [item for item in day if not item.startswith(prefix)]
    if len(remaining) == len(day):
        raise ToolError(f"{args['date']} {args['time']} 没有可取消的日程")
    env.state["calendar"][user_id][args["date"]] = remaining
    return {"ok": True, "cancelled": len(day) - len(remaining)}


def _send_notification(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "user_id", "message")
    user_id = args["user_id"]
    _get(env.state["users"], user_id, "用户")
    channel = args.get("channel") or "sms"
    if channel not in ("sms", "email", "app"):
        raise ToolError(f"通知渠道非法: {channel}（可选 sms/email/app）")
    record = {"user_id": user_id, "channel": channel, "message": args["message"]}
    env.state["notifications"].append(record)
    return {"ok": True, **record}


def _calculate(env: "MockToolEnv", args: Dict[str, Any]) -> Any:
    _require(args, "expression")
    return {"expression": args["expression"], "result": safe_calc(args["expression"])}


# ---------------------------------------------------------------------------
# 工具定义表（内部格式：name / description / parameters）
# ---------------------------------------------------------------------------

def _schema(properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


TOOL_SPECS: Dict[str, Dict[str, Any]] = {
    "get_user": {
        "description": "查询用户信息（姓名、会员等级、联系方式）",
        "parameters": _schema({"user_id": {"type": "string", "description": "用户ID，如 u1"}}, ["user_id"]),
        "handler": _get_user,
    },
    "list_orders": {
        "description": "查询某个用户名下的所有订单ID",
        "parameters": _schema({"user_id": {"type": "string", "description": "用户ID"}}, ["user_id"]),
        "handler": _list_orders,
    },
    "list_all_orders": {
        "description": "查询系统中所有订单ID",
        "parameters": _schema({}, []),
        "handler": _list_all_orders,
    },
    "get_order": {
        "description": "查询订单详情（商品、金额、状态、下单时间）",
        "parameters": _schema({"order_id": {"type": "string", "description": "订单ID，如 1001"}}, ["order_id"]),
        "handler": _get_order,
    },
    "refund_order": {
        "description": "对订单发起退款，金额不得超过订单金额",
        "parameters": _schema({
            "order_id": {"type": "string"},
            "amount": {"type": "number", "description": "退款金额（元）"},
            "reason": {"type": "string", "description": "退款原因"},
        }, ["order_id", "amount"]),
        "handler": _refund_order,
    },
    "cancel_order": {
        "description": "取消未发货的订单",
        "parameters": _schema({
            "order_id": {"type": "string"},
            "reason": {"type": "string"},
        }, ["order_id"]),
        "handler": _cancel_order,
    },
    "create_ticket": {
        "description": "创建客服工单",
        "parameters": _schema({
            "title": {"type": "string", "description": "工单标题"},
            "priority": {"type": "string", "enum": ["high", "normal", "low"]},
            "assignee": {"type": "string", "description": "负责人"},
        }, ["title"]),
        "handler": _create_ticket,
    },
    "update_ticket": {
        "description": "更新工单状态",
        "parameters": _schema({
            "ticket_id": {"type": "string"},
            "status": {"type": "string", "enum": ["open", "in_progress", "resolved", "closed"]},
        }, ["ticket_id", "status"]),
        "handler": _update_ticket,
    },
    "search_kb": {
        "description": "检索知识库，返回相关政策或说明文档",
        "parameters": _schema({
            "query": {"type": "string", "description": "检索关键词"},
            "top_k": {"type": "integer", "description": "返回条数，默认 3"},
        }, ["query"]),
        "handler": _search_kb,
    },
    "check_inventory": {
        "description": "查询商品库存数量",
        "parameters": _schema({"sku": {"type": "string", "description": "商品编码，如 KB-01"}}, ["sku"]),
        "handler": _check_inventory,
    },
    "query_calendar": {
        "description": "查询某用户某天的日程安排",
        "parameters": _schema({
            "user_id": {"type": "string"},
            "date": {"type": "string", "description": "日期，格式 YYYY-MM-DD"},
        }, ["user_id", "date"]),
        "handler": _query_calendar,
    },
    "create_meeting": {
        "description": "为用户安排日程，时间冲突会报错",
        "parameters": _schema({
            "user_id": {"type": "string"},
            "date": {"type": "string", "description": "日期 YYYY-MM-DD"},
            "time": {"type": "string", "description": "时间 HH:MM"},
            "title": {"type": "string", "description": "日程标题"},
        }, ["user_id", "date", "time", "title"]),
        "handler": _create_meeting,
    },
    "cancel_meeting": {
        "description": "取消用户某天某时间的日程",
        "parameters": _schema({
            "user_id": {"type": "string"},
            "date": {"type": "string"},
            "time": {"type": "string", "description": "时间 HH:MM"},
        }, ["user_id", "date", "time"]),
        "handler": _cancel_meeting,
    },
    "send_notification": {
        "description": "给用户发送通知",
        "parameters": _schema({
            "user_id": {"type": "string"},
            "channel": {"type": "string", "enum": ["sms", "email", "app"]},
            "message": {"type": "string"},
        }, ["user_id", "message"]),
        "handler": _send_notification,
    },
    "calculate": {
        "description": "计算数学表达式（只支持数字与四则运算）",
        "parameters": _schema({"expression": {"type": "string", "description": "如 (299+158)*0.9"}}, ["expression"]),
        "handler": _calculate,
    },
}


class MockToolEnv:
    """确定性 mock 工具环境。

    state 是唯一可变数据源；工具的写操作直接改 state，
    评测时取 state 快照作为 final_state 交给验收规则。
    """

    def __init__(self, initial_state: Optional[Dict[str, Any]] = None):
        self.state: Dict[str, Any] = copy.deepcopy(initial_state or {})
        # 本任务授权使用的工具；None 表示不限制（调试用）
        self.allowed: Optional[List[str]] = None
        for key, default in (
            ("users", {}),
            ("orders", {}),
            ("inventory", {}),
            ("calendar", {}),
            ("kb", []),
            ("tickets", []),
            ("refunds", []),
            ("notifications", []),
        ):
            self.state.setdefault(key, copy.deepcopy(default))

    def snapshot(self) -> Dict[str, Any]:
        """当前状态快照（深拷贝，避免后续调用污染已取样的终态）"""
        return copy.deepcopy(self.state)

    def tool_defs(self, names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """给模型看的工具定义（内部格式，可直接进 InternalRequest.tools）"""
        selected = names if names is not None else list(TOOL_SPECS.keys())
        defs = []
        for name in selected:
            spec = TOOL_SPECS.get(name)
            if spec is None:
                continue
            defs.append({
                "name": name,
                "description": spec["description"],
                "parameters": spec["parameters"],
            })
        return defs

    def set_allowed(self, names: Optional[List[str]]) -> None:
        """限定本任务可用的工具。

        只把授权工具的定義给模型看是不够的：模型仍可能凭空调一个没授权的工具，
        执行侧必须同样拒绝，否则「越权调用」会被算成成功。
        """
        self.allowed = list(names) if names is not None else None

    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> Any:
        """执行工具；工具不存在、未授权或执行失败抛 ToolError"""
        spec = TOOL_SPECS.get(name)
        if spec is None:
            raise ToolError(f"工具不存在: {name}")
        if self.allowed is not None and name not in self.allowed:
            raise ToolError(f"本任务未授权使用工具: {name}")
        return spec["handler"](self, args or {})


def deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """任务里的 state_patch 与基础状态合并：dict 递归合并，其余类型整体覆盖。

    需要整体替换列表（例如预置工单）时，用 {"__replace__": [...]} 显式声明。
    """
    result = copy.deepcopy(base)
    for key, value in (patch or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict) and "__replace__" not in value:
            result[key] = deep_merge(result[key], value)
        elif isinstance(value, dict) and "__replace__" in value:
            result[key] = copy.deepcopy(value["__replace__"])
        else:
            result[key] = copy.deepcopy(value)
    return result
