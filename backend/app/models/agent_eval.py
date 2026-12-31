# Agent 评测模型：任务 / 评测批次 / 轨迹 / 步骤
#
# 与既有 QA 评测链路（datasets/qa_records/invocation_results）刻意分开：
# QA 链路是「单轮问答 + 检索上下文」，装不下 Agent 的多步执行、工具调用与终态，
# 硬塞进 qa_metadata 会让两套语义互相污染。
from sqlalchemy import Column, String, Text, Integer, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import relationship

from ..core.db_types import ArrayType, JSONType, UUIDType
from .base import BaseModel


class AgentTask(BaseModel):
    """Agent 评测任务：一条可验证的目标 + 工具环境 + 验收规则"""
    __tablename__ = "agent_tasks"

    suite = Column(String(100), nullable=False, index=True)  # 任务集名，如 agent_bench_zh_v1
    name = Column(String(200), nullable=False)
    instruction = Column(Text, nullable=False)  # 给 Agent 的自然语言指令

    # 工具环境：initial_state 是 mock 环境的初始数据，tools 是本任务允许使用的工具名
    initial_state = Column(JSONType, default=dict)
    tools = Column(ArrayType(String), default=list)

    # 期望行为（指标用）
    expected_tools = Column(ArrayType(String), default=list)  # 期望调用的工具（集合语义）
    expected_sequence = Column(ArrayType(String), default=list)  # 期望工具序列（顺序语义，可空）
    expected_args = Column(JSONType, default=dict)  # 关键参数断言 {tool_name: {arg: value}}
    optimal_steps = Column(Integer, nullable=True)  # 参考最短步数，用于步数效率

    # 终态验收规则，见 services/agent_eval/metrics.py::check_success
    success_check = Column(JSONType, default=dict)

    difficulty = Column(String(20), nullable=True)  # easy/medium/hard
    domain = Column(String(50), nullable=True)  # customer_service/order/kb/schedule/data
    task_metadata = Column(JSONType, default=dict)

    trajectories = relationship(
        "AgentTrajectory", back_populates="task", cascade="all, delete-orphan"
    )


class AgentEvalRun(BaseModel):
    """一次 Agent 评测批次：对某个模型/Agent 跑一批任务"""
    __tablename__ = "agent_eval_runs"

    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    suite = Column(String(100), nullable=False, index=True)
    model_id = Column(UUIDType(as_uuid=True), ForeignKey("models.id"), nullable=True, index=True)
    agent_kind = Column(String(50), default="react_runner")  # react_runner/external
    agent_label = Column(String(200), nullable=True)  # 展示用：模型名或 Agent 版本

    # 运行配置：max_steps / temperature / max_tokens / repeats / attribution / judge_model_id
    config = Column(JSONType, default=dict)

    status = Column(String(50), default="pending")  # pending/running/completed/failed/cancelled
    progress = Column(Integer, default=0)
    total_tasks = Column(Integer, default=0)
    completed_tasks = Column(Integer, default=0)
    error = Column(Text, nullable=True)
    cancel_requested = Column(Boolean, default=False, nullable=False, server_default="false")

    summary = Column(JSONType, nullable=True)  # 指标汇总
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    trajectories = relationship(
        "AgentTrajectory", back_populates="run", cascade="all, delete-orphan"
    )


class AgentTrajectory(BaseModel):
    """一次任务执行的完整轨迹（repeat_index 区分同一任务的多次采样）"""
    __tablename__ = "agent_trajectories"

    run_id = Column(
        UUIDType(as_uuid=True),
        ForeignKey("agent_eval_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    task_id = Column(
        UUIDType(as_uuid=True),
        ForeignKey("agent_tasks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    repeat_index = Column(Integer, default=0, nullable=False)

    status = Column(String(50), default="completed")  # completed/max_steps/timeout/error
    final_answer = Column(Text, nullable=True)
    final_state = Column(JSONType, default=dict)  # 执行结束时的环境状态快照

    steps_count = Column(Integer, default=0)
    tool_calls_count = Column(Integer, default=0)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    cost = Column(Float, default=0.0)
    latency = Column(Float, nullable=True)  # 端到端耗时（秒）

    # None = 无任务定义（代理日志还原的观测轨迹），既不算成功也不算失败；
    # 因此不能设 Python 端默认值，否则显式写 None 会被默认值覆盖成 False
    success = Column(Boolean, nullable=True)
    failure_category = Column(String(50), nullable=True)  # 见 metrics.FAILURE_CATEGORIES
    scores = Column(JSONType, default=dict)  # {metric_name: score}
    details = Column(JSONType, default=dict)  # 判定明细 / 归因理由

    run = relationship("AgentEvalRun", back_populates="trajectories")
    task = relationship("AgentTask", back_populates="trajectories")
    steps = relationship(
        "AgentStep",
        back_populates="trajectory",
        cascade="all, delete-orphan",
        order_by="AgentStep.idx",
    )


class AgentStep(BaseModel):
    """轨迹中的一步：思考 / 工具调用 / 工具返回 / 最终答复"""
    __tablename__ = "agent_steps"

    trajectory_id = Column(
        UUIDType(as_uuid=True),
        ForeignKey("agent_trajectories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    idx = Column(Integer, nullable=False)
    step_type = Column(String(30), nullable=False)  # thought/tool_call/tool_result/final

    tool_name = Column(String(100), nullable=True)
    tool_args = Column(JSONType, nullable=True)
    tool_result = Column(JSONType, nullable=True)
    tool_call_id = Column(String(100), nullable=True)

    content = Column(Text, nullable=True)
    latency = Column(Float, nullable=True)
    tokens = Column(Integer, nullable=True)
    error = Column(Text, nullable=True)

    trajectory = relationship("AgentTrajectory", back_populates="steps")
