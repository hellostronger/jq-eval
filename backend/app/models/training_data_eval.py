# 训练数据评估模型
import enum
from sqlalchemy import Column, String, Text, Integer, Float, Boolean, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from ..core.db_types import ArrayType, JSONType, UUIDType
from .base import BaseModel


class TrainingDataEvalStatus(str, enum.Enum):
    """训练数据评估状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TrainingDataEval(BaseModel):
    """训练数据评估任务表"""
    __tablename__ = "training_data_evals"

    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)

    # 数据关联
    dataset_id = Column(UUIDType(as_uuid=True), ForeignKey("datasets.id"), nullable=False, index=True)

    # 训练数据类型
    data_type = Column(String(50), nullable=False)  # llm/embedding/reranker/reward_model/dpo/vlm/vla

    # 评估配置
    config = Column(JSONType, default=dict)
    metrics = Column(ArrayType(String), nullable=False)

    # 状态
    status = Column(String(50), default="pending")
    progress = Column(Integer, default=0)
    error = Column(Text, nullable=True)

    # 结果汇总
    summary = Column(JSONType, nullable=True)

    # 统计数据
    total_samples = Column(Integer, default=0)
    passed_samples = Column(Integer, default=0)
    failed_samples = Column(Integer, default=0)
    pass_rate = Column(Float, default=0.0)

    # 质量分布
    quality_distribution = Column(JSONType, nullable=True)

    # 时间
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    # 关系
    dataset = relationship("Dataset", back_populates="training_data_evals")
    results = relationship("TrainingDataEvalResult", back_populates="evaluation", cascade="all, delete-orphan")
    metric_configs = relationship("TrainingDataMetricConfig", back_populates="evaluation", cascade="all, delete-orphan")


class TrainingDataMetricConfig(BaseModel):
    """训练数据评估指标配置表"""
    __tablename__ = "training_data_metric_configs"

    eval_id = Column(UUIDType(as_uuid=True), ForeignKey("training_data_evals.id", ondelete="CASCADE"), nullable=False, index=True)

    # 关联指标市场。原先只存 metric_name 字符串：没有引用完整性，指标改名即成孤儿，
    # 也无法 join 出 display_name/category。与 evaluation_metric_configs.metric_id 对齐，
    # 新写入必须带上；老数据由 init_db 的回填语句按 metric_name 补齐。
    metric_id = Column(UUIDType(as_uuid=True), ForeignKey("metric_definitions.id"), nullable=True, index=True)

    # 冗余保留指标名：历史结果按名字展示，且指标下架/改名后仍能读出当时用的什么
    metric_name = Column(String(100), nullable=False)
    metric_type = Column(String(50), nullable=False)  # quality/diversity/completeness/consistency/safety

    # 用户自定义参数
    params = Column(JSONType, default=dict)
    weight = Column(Float, default=1.0)
    enabled = Column(Boolean, default=True)

    # 阈值配置
    threshold = Column(Float, nullable=True)
    threshold_type = Column(String(20), nullable=True)  # min/max/range

    # 关系
    evaluation = relationship("TrainingDataEval", back_populates="metric_configs")
    metric = relationship("MetricDefinition")


class TrainingDataEvalResult(BaseModel):
    """训练数据评估结果表"""
    __tablename__ = "training_data_eval_results"

    eval_id = Column(UUIDType(as_uuid=True), ForeignKey("training_data_evals.id"), nullable=False, index=True)
    qa_record_id = Column(UUIDType(as_uuid=True), ForeignKey("qa_records.id"), nullable=False, index=True)

    # 各指标得分
    scores = Column(JSONType, nullable=False)

    # 详细分析过程
    details = Column(JSONType, nullable=True)

    # 质量标签
    quality_tags = Column(ArrayType(String), default=list)
    issues = Column(ArrayType(String), default=list)
    suggestions = Column(ArrayType(String), default=list)

    # 样本状态
    status = Column(String(20), default="passed")  # passed/failed/warning
    overall_score = Column(Float, default=0.0)

    # 关系
    evaluation = relationship("TrainingDataEval", back_populates="results")
    qa_record = relationship("QARecord", back_populates="training_data_eval_results")


class TrainingQualityChecker(BaseModel):
    """训练数据质量规则表"""
    __tablename__ = "training_quality_rules"

    name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)

    # 规则适用的训练数据类型
    data_types = Column(ArrayType(String), default=list)  # ["llm", "embedding", ...]

    # 规则类型
    rule_type = Column(String(50), nullable=False)  # length/diversity/similarity/format/content/safety

    # 规则配置
    config = Column(JSONType, default=dict)

    # 阈值
    threshold_min = Column(Float, nullable=True)
    threshold_max = Column(Float, nullable=True)

    # 严重程度
    severity = Column(String(20), default="warning")  # error/warning/info

    # 自动修复
    auto_fixable = Column(Boolean, default=False)
    fix_config = Column(JSONType, nullable=True)

    # 状态
    is_enabled = Column(Boolean, default=True)
    is_builtin = Column(Boolean, default=False)

    # 使用统计
    usage_count = Column(Integer, default=0)
    pass_count = Column(Integer, default=0)
    fail_count = Column(Integer, default=0)

    # 创建者
    created_by = Column(UUIDType(as_uuid=True), nullable=True)
    updated_by = Column(UUIDType(as_uuid=True), nullable=True)


class TrainingDataTemplate(BaseModel):
    """训练数据评估模版表"""
    __tablename__ = "training_data_templates"

    name = Column(String(200), nullable=False, unique=True)
    display_name = Column(String(200), nullable=False)
    description = Column(Text, nullable=True)

    # 训练数据类型
    data_type = Column(String(50), nullable=False)

    # 适用的数据集类型
    dataset_types = Column(ArrayType(String), default=list)

    # 推荐的指标配置
    metric_configs = Column(JSONType, default=list)

    # 推荐的阈值
    default_thresholds = Column(JSONType, default=dict)

    # 样例数据
    sample_data = Column(JSONType, nullable=True)

    # 状态
    is_builtin = Column(Boolean, default=False)
    is_enabled = Column(Boolean, default=True)

    # 使用统计
    usage_count = Column(Integer, default=0)

    # 排序
    sort_order = Column(Integer, default=0)
