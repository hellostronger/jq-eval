# ReAct 风格 Agent 执行器：用模型 + mock 工具环境跑一条任务，产出可评测的轨迹
#
# 复用既有出站客户端（services/llm/outbound_client），因此 Anthropic / OpenAI
# 双协议、密钥解密、超时控制都走同一套，不在这里另造轮子。
import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from app.core.exceptions import format_error
from app.models.model import Model
from app.services.llm.outbound_client import OutboundError, call as outbound_call
from app.services.llm.protocol_converter import (
    InternalMessage,
    InternalRequest,
    InternalResponse,
)

from .tools import MockToolEnv, ToolError
from .trajectory import (
    STEP_FINAL,
    STEP_THOUGHT,
    STEP_TOOL_CALL,
    STEP_TOOL_RESULT,
    STATUS_COMPLETED,
    STATUS_ERROR,
    STATUS_MAX_STEPS,
    STATUS_TIMEOUT,
    Step,
    Trajectory,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一个通过调用工具完成任务的智能体。

规则：
1. 需要外部数据时必须调用工具，不要凭空编造订单、用户、库存等信息。
2. 每次只调用当前确实需要的工具，拿到结果后再决定下一步。
3. 工具报错时先读懂错误原因，再修正参数或改用其他做法；不要原样重复失败的调用。
4. 写入类操作（退款、取消、建工单、发通知、约日程）要谨慎，参数必须准确。
5. 任务完成后用一两句中文给出最终答复，说明你做了什么、结果是什么。"""


@dataclass
class RunnerConfig:
    """执行器配置"""
    max_steps: int = 10  # 最大工具调用轮数
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 120.0  # 单次模型调用超时（秒）
    outbound: Optional[str] = None  # 强制出站协议，None 表示按 provider 自动判断


class ReActRunner:
    """模型 + 工具环境 -> 轨迹"""

    def __init__(
        self,
        model: Model,
        env: MockToolEnv,
        config: Optional[RunnerConfig] = None,
        call_fn: Optional[Callable] = None,
    ):
        self.model = model
        self.env = env
        self.config = config or RunnerConfig()
        # call_fn 便于单测注入假模型，避免真打上游
        self.call_fn = call_fn or outbound_call

    async def _call_model(self, messages: List[InternalMessage], tools: List[Dict]) -> InternalResponse:
        req = InternalRequest(
            messages=messages,
            system=SYSTEM_PROMPT,
            tools=tools or None,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=False,
        )
        return await asyncio.wait_for(
            self.call_fn(self.model, req, self.config.outbound),
            timeout=self.config.timeout,
        )

    async def run(self, instruction: str, tool_names: Optional[List[str]] = None) -> Trajectory:
        """执行任务，返回完整轨迹（终态已取快照）"""
        traj = Trajectory()
        # 执行侧与展示侧用同一份授权清单
        self.env.set_allowed(tool_names)
        tools = self.env.tool_defs(tool_names)
        messages: List[InternalMessage] = [
            InternalMessage(role="user", content=instruction)
        ]
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        idx = 0

        for _ in range(max(1, self.config.max_steps)):
            started = time.perf_counter()
            try:
                resp = await self._call_model(messages, tools)
            except asyncio.TimeoutError:
                traj.status = STATUS_TIMEOUT
                traj.error = f"模型调用超时（>{self.config.timeout}s）"
                break
            except OutboundError as e:
                traj.status = STATUS_ERROR
                traj.error = f"上游模型错误 {e.status_code}: {e.message}"
                break
            except Exception as e:  # 兜底：单条任务失败不应中断整批评测
                traj.status = STATUS_ERROR
                traj.error = f"执行异常: {e}"
                logger.exception("Agent 任务执行异常")
                break

            step_latency = round(time.perf_counter() - started, 3)
            step_tokens = 0
            if resp.usage:
                step_tokens = int(resp.usage.get("total_tokens") or 0)
                for key in usage:
                    usage[key] += int(resp.usage.get(key) or 0)

            if (resp.content or "").strip():
                traj.steps.append(Step(
                    idx=idx, step_type=STEP_THOUGHT, content=resp.content,
                    latency=step_latency, tokens=step_tokens,
                ))
                idx += 1

            if not resp.tool_calls:
                traj.final_answer = resp.content or ""
                if traj.steps and traj.steps[-1].step_type == STEP_THOUGHT:
                    traj.steps[-1].step_type = STEP_FINAL
                else:
                    traj.steps.append(Step(idx=idx, step_type=STEP_FINAL, content=traj.final_answer))
                traj.status = STATUS_COMPLETED
                break

            messages.append(InternalMessage(
                role="assistant", content=resp.content or "", tool_calls=resp.tool_calls,
            ))

            for tc in resp.tool_calls:
                name = tc.get("name") or ""
                args = tc.get("arguments") or {}
                call_id = tc.get("id") or f"call_{idx}"
                traj.steps.append(Step(
                    idx=idx, step_type=STEP_TOOL_CALL, tool_name=name,
                    tool_args=args, tool_call_id=call_id,
                ))
                idx += 1

                tool_started = time.perf_counter()
                try:
                    result = self.env.call(name, args)
                    error = None
                    payload: Any = result
                except ToolError as e:
                    error = format_error(e)
                    payload = {"error": format_error(e)}
                except Exception as e:  # 工具自身 bug 也要落到轨迹里，便于归因
                    error = f"工具内部异常: {e}"
                    payload = {"error": error}
                    logger.exception(f"工具 {name} 内部异常")

                traj.steps.append(Step(
                    idx=idx, step_type=STEP_TOOL_RESULT, tool_name=name,
                    tool_call_id=call_id, tool_result=payload, error=error,
                    latency=round(time.perf_counter() - tool_started, 4),
                ))
                idx += 1

                messages.append(InternalMessage(
                    role="tool",
                    content=json.dumps(payload, ensure_ascii=False, default=str),
                    tool_call_id=call_id,
                ))
        else:
            traj.status = STATUS_MAX_STEPS
            traj.error = f"达到步数上限 {self.config.max_steps} 仍未给出最终答复"

        traj.usage = usage
        traj.final_state = self.env.snapshot()
        return traj
