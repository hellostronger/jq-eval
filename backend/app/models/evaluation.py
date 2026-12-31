# 评估任务和结果模型
import enum
from sqlalchemy import Column, String, Text, Integer, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from ..core.db_types import ArrayType, JSONType, UUIDType
from .base import BaseModel


class EvaluationStatus(str, enum.Enum):
    """评估状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Evaluation(BaseModel):
    """评估任务表"""
    __tablename__ = "evaluations"

    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    dataset_id = Column(UUIDType(as_uuid=True), ForeignKey("datasets.id"), nullable=False, index=True)

    # 关联系统配置
    rag_system_id = Column(UUIDType(as_uuid=True), ForeignKey("rag_systems.id"), nullable=True, index=True)
    llm_model_id = Column(UUIDType(as_uuid=True), ForeignKey("models.id"), nullable=True, index=True)
    embedding_model_id = Column(UUIDType(as_uuid=True), ForeignKey("models.id"), nullable=True, index=True)

    # 关联调用结果批次
    invocation_batch_id = Column(UUIDType(as_uuid=True), ForeignKey("invocation_batches.id"), nullable=True, index=True)
    reuse_invocation = Column(Boolean, default=False)  # 是否复用存量调用结果

    # 评估配置
    metrics = Column(ArrayType(String), nullable=False)
    batch_size = Column(Integer, default=10)

    # 状态
    status = Column(String(50), default="pending")  # pending/running/completed/failed/cancelled
    progress = Column(Integer, default=0)
    error = Column(Text, nullable=True)
    # 协作式取消标志：用户取消后置位，worker 在批次边界检查并停止，
    # 修复"假取消"（此前取消只改库不杀任务，worker 结束时把状态覆写回 completed）
    cancel_requested = Column(Boolean, default=False, nullable=False, server_default="false")

    # 结果汇总
    summary = Column(JSONType, nullable=True)

    # 时间
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    # 关系
    dataset = relationship("Dataset", back_populates="evaluations")
    invocation_batch = relationship("InvocationBatch", back_populates="evaluations")
    results = relationship("EvalResult", back_populates="evaluation", cascade="all, delete-orphan")
    metric_configs = relationship("EvaluationMetricConfig", back_populates="evaluation", cascade="all, delete-orphan")


class EvaluationMetricConfig(BaseModel):
    """评估指标配置表"""
    __tablename__ = "evaluation_metric_configs"

    eval_id = Column(UUIDType(as_uuid=True), ForeignKey("evaluations.id", ondelete="CASCADE"), nullable=False, index=True)
    metric_id = Column(UUIDType(as_uuid=True), ForeignKey("metric_definitions.id"), nullable=False, index=True)

    # 用户自定义参数
    params = Column(JSONType, default=dict)
    weight = Column(Float, default=1.0)
    enabled = Column(Boolean, default=True)

    # 关系
    evaluation = relationship("Evaluation", back_populates="metric_configs")


class EvalResult(BaseModel):
    """评估结果表"""
    __tablename__ = "eval_results"

    eval_id = Column(UUIDType(as_uuid=True), ForeignKey("evaluations.id"), nullable=False, index=True)
    qa_record_id = Column(UUIDType(as_uuid=True), ForeignKey("qa_records.id"), nullable=False, index=True)
    invocation_result_id = Column(UUIDType(as_uuid=True), ForeignKey("invocation_results.id"), nullable=True, index=True)

    # 评估时的检索结果快照
    retrieved_chunks_snapshot = Column(JSONType, nullable=True)

    # 各指标得分
    scores = Column(JSONType, nullable=False)

    # 详细分析过程
    details = Column(JSONType, nullable=True)

    # 关系
    evaluation = relationship("Evaluation", back_populates="results")
    qa_record = relationship("QARecord", back_populates="eval_results")
    invocation_result = relationship("InvocationResult", back_populates="eval_results")