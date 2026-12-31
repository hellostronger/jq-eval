# 内置 Agent 评测任务集
#
# 任务集放在 data/agent_benchmarks/*.jsonl，每行一条任务。
# 任务的 state_patch 与 BASE_STATE 深合并（见 tools.deep_merge），
# 这样每行只写差异，基础环境（用户/订单/库存/知识库/日程）保持一致，
# 同一任务在不同模型、不同时间跑出来的终态才可比。
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List

from .tools import TOOL_SPECS, deep_merge

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "agent_benchmarks"

# 所有任务共享的基础环境状态
BASE_STATE: Dict[str, Any] = {
    "users": {
        "u1": {"name": "张伟", "vip": True, "phone": "13800000001", "email": "zhangwei@example.com"},
        "u2": {"name": "李娜", "vip": False, "phone": "13800000002", "email": "lina@example.com"},
        "u3": {"name": "王强", "vip": True, "phone": "13800000003", "email": "wangqiang@example.com"},
    },
    "orders": {
        "1001": {"user_id": "u1", "sku": "KB-01", "name": "机械键盘", "qty": 1, "amount": 299.0,
                 "status": "paid", "created_at": "2026-12-20"},
        "1002": {"user_id": "u1", "sku": "MS-02", "name": "无线鼠标", "qty": 2, "amount": 158.0,
                 "status": "shipped", "created_at": "2026-12-22"},
        "1003": {"user_id": "u2", "sku": "MN-27", "name": "27寸显示器", "qty": 1, "amount": 1299.0,
                 "status": "paid", "created_at": "2026-12-24"},
        "1004": {"user_id": "u2", "sku": "KB-01", "name": "机械键盘", "qty": 1, "amount": 299.0,
                 "status": "refunded", "refund_amount": 299.0, "refund_reason": "尺寸不合",
                 "created_at": "2026-12-10"},
        "1005": {"user_id": "u3", "sku": "HS-05", "name": "降噪耳机", "qty": 1, "amount": 899.0,
                 "status": "delivered", "created_at": "2026-12-05"},
    },
    "inventory": {"KB-01": 12, "MS-02": 0, "MN-27": 3, "HS-05": 7},
    "calendar": {
        "u1": {"2026-01-05": ["10:00 需求评审"], "2026-01-06": []},
        "u2": {"2026-01-05": ["14:00 客户回访"], "2026-01-06": ["09:30 周会"]},
        "u3": {"2026-01-05": [], "2026-01-06": ["16:00 技术分享"]},
    },
    "kb": [
        {"id": "kb1", "title": "退款政策",
         "content": "订单支付后 7 天内可申请退款；已发货订单需先确认收货地址；退款将在 3 个工作日内原路返回。"},
        {"id": "kb2", "title": "换货流程",
         "content": "商品存在质量问题可在 15 天内申请换货，需提供照片；换货商品库存不足时自动转为退款。"},
        {"id": "kb3", "title": "发票开具",
         "content": "订单完成后可在订单详情页申请电子发票，开具后发送至用户邮箱，纸质发票需额外 5 个工作日。"},
        {"id": "kb4", "title": "配送时效",
         "content": "现货商品 48 小时内发货；缺货商品补货后按下单顺序依次发出；偏远地区可能顺延 1-2 天。"},
        {"id": "kb5", "title": "会员权益",
         "content": "VIP 用户享受免运费、优先客服与 30 天无理由退货；普通用户为 7 天无理由退货。"},
        {"id": "kb6", "title": "工单处理时效",
         "content": "高优先级工单 2 小时内响应，普通工单 24 小时内响应；超时未响应将自动升级。"},
    ],
    "tickets": [],
    "refunds": [],
    "notifications": [],
}

REQUIRED_FIELDS = ("name", "instruction", "tools")


class SuiteError(ValueError):
    """任务集定义不合法"""


def _iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                yield json.loads(text)
            except json.JSONDecodeError as e:
                raise SuiteError(f"{path.name} 第 {lineno} 行不是合法 JSON: {e}") from e


def validate_task(task: Dict[str, Any]) -> None:
    """校验任务字段，任务集入库前与导入时都会跑一遍"""
    for field in REQUIRED_FIELDS:
        if not task.get(field):
            raise SuiteError(f"任务缺少必填字段 {field}: {task.get('name') or task}")

    unknown = [t for t in task.get("tools") or [] if t not in TOOL_SPECS]
    if unknown:
        raise SuiteError(f"任务 {task['name']} 引用了未定义的工具: {unknown}")

    not_allowed = [t for t in task.get("expected_tools") or [] if t not in (task.get("tools") or [])]
    if not_allowed:
        raise SuiteError(f"任务 {task['name']} 的期望工具不在可用工具内: {not_allowed}")

    if not task.get("success_check"):
        raise SuiteError(f"任务 {task['name']} 缺少 success_check（没有验收规则就无法判定成功）")


def list_suites() -> List[Dict[str, Any]]:
    """列出内置任务集"""
    if not DATA_DIR.exists():
        return []
    suites = []
    for path in sorted(DATA_DIR.glob("*.jsonl")):
        tasks = list(_iter_jsonl(path))
        domains = sorted({t.get("domain") or "unknown" for t in tasks})
        suites.append({
            "suite": path.stem,
            "task_count": len(tasks),
            "domains": domains,
        })
    return suites


def load_suite_tasks(suite: str) -> List[Dict[str, Any]]:
    """读取任务集并补全 initial_state（BASE_STATE + state_patch）"""
    path = DATA_DIR / f"{suite}.jsonl"
    if not path.exists():
        raise SuiteError(f"任务集不存在: {suite}")

    tasks: List[Dict[str, Any]] = []
    seen = set()
    for raw in _iter_jsonl(path):
        validate_task(raw)
        if raw["name"] in seen:
            raise SuiteError(f"{suite} 中任务名重复: {raw['name']}")
        seen.add(raw["name"])

        task = dict(raw)
        task["suite"] = suite
        task["initial_state"] = deep_merge(BASE_STATE, raw.get("state_patch") or {})
        task.setdefault("expected_tools", [])
        task.setdefault("expected_sequence", [])
        task.setdefault("expected_args", {})
        task.setdefault("difficulty", "medium")
        task.setdefault("domain", "unknown")
        tasks.append(task)
    return tasks
