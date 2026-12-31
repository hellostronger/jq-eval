# 数据集和QA记录模型
from sqlalchemy import Column, String, Text, Integer, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from ..core.db_types import ArrayType, JSONType, UUIDType
from .base import BaseModel


class Dataset(BaseModel):
    """数据集表"""
    __tablename__ = "datasets"

    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)
    # 用途判别：训练集 / 评测集 / 历史数据（无法判定用途）
    # 存量行统一回填 general，不猜——猜错会让数据集从现有下拉框里消失
    dataset_kind = Column(String(20), nullable=False, default="general", index=True)
    source_type = Column(String(50), nullable=True)
    source_url = Column(String(1000), nullable=True)
    record_count = Column(Integer, default=0)

    # 数据完整性标记
    has_ground_truth = Column(Boolean, default=False)
    has_contexts = Column(Boolean, default=False)

    status = Column(String(50), default="draft")  # draft/ready/archived/generating/importing

    # 生成任务信息（用于恢复轮询）
    generate_task_id = Column(String(100), nullable=True)
    generate_task_status = Column(String(50), nullable=True)  # PENDING/PROGRESS/SUCCESS/FAILURE

    dataset_metadata = Column(JSONType, default=dict)
    # 关系
    qa_records = relationship("QARecord", back_populates="dataset", cascade="all, delete-orphan")
    evaluations = relationship("Evaluation", back_populates="dataset")
    invocation_batches = relationship("InvocationBatch", back_populates="dataset")
    snapshots = relationship("DatasetSnapshot", back_populates="dataset")
    training_data_evals = relationship("TrainingDataEval", back_populates="dataset")
    # 训练数据画像：样本与画像随数据集级联删除
    training_data_records = relationship(
        "TrainingDataRecord", back_populates="dataset", cascade="all, delete-orphan"
    )
    profiles = relationship(
        "TrainingDataProfile", back_populates="dataset", cascade="all, delete-orphan"
    )
    # 评测集画像：样本与画像随数据集级联删除
    eval_set_records = relationship(
        "EvalSetRecord", back_populates="dataset", cascade="all, delete-orphan"
    )
    eval_set_profiles = relationship(
        "EvalSetProfile", back_populates="dataset", cascade="all, delete-orphan"
    )


class QARecord(BaseModel):
    """QA评估记录表"""
    __tablename__ = "qa_records"

    dataset_id = Column(UUIDType(as_uuid=True), ForeignKey("datasets.id"), nullable=False, index=True)

    # 问题与答案
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=True)
    ground_truth = Column(Text, nullable=True)

    # 关联原始分片（引用）
    doc_ids = Column(ArrayType(UUIDType(as_uuid=True)), default=list)
    # gold 分片 id。开源基准（StratRAG/CRAG/MultiHop）用的是自定义 key
    # （如 "mh_0001:p0076"、"doc#chunk12"），UUID 列会把它们全部丢进
    # invalid_target_chunk_ids，导致 recall_k / mrr_k / hit_rate_k 无法计算。
    target_chunk_ids = Column(ArrayType(String), default=list)

    # 快照（冻结历史数据）
    snapshot = Column(JSONType, default=dict)

    # 元信息
    question_type = Column(String(50), nullable=True)  # simple/complex/multi_hop
    difficulty = Column(String(20), nullable=True)  # easy/medium/hard
    qa_metadata = Column(JSONType, default=dict)

    # 关系
    dataset = relationship("Dataset", back_populates="qa_records")
    eval_results = relationship("EvalResult", back_populates="qa_record")
    invocation_results = relationship("InvocationResult", back_populates="qa_record")
    training_data_eval_results = relationship("TrainingDataEvalResult", back_populates="qa_record")


class DatasetSnapshot(BaseModel):
    """数据集快照表"""
    __tablename__ = "dataset_snapshots"

    dataset_id = Column(UUIDType(as_uuid=True), ForeignKey("datasets.id"), nullable=False, index=True)
    snapshot_data = Column(JSONType, default=dict)
    version = Column(Integer, default=1)

    # 关系
    dataset = relationship("Dataset", back_populates="snapshots")