# 模型配置表
from sqlalchemy import Column, String, Integer, Boolean
from ..core.crypto import EncryptedText
from ..core.db_types import JSONType
from .base import BaseModel


class Model(BaseModel):
    """模型配置表 (LLM/Embedding/Reranker)"""
    __tablename__ = "models"

    name = Column(String(200), nullable=False)
    model_type = Column(String(50), nullable=False)  # llm/embedding/reranker
    provider = Column(String(100), nullable=True)  # openai/anthropic/local/custom
    model_name = Column(String(200), nullable=True)  # 模型名称，如 gpt-4o-mini
    endpoint = Column(String(500), nullable=True)  # API地址
    api_key_encrypted = Column(EncryptedText, nullable=True)  # API密钥（Fernet 加密存储，读写透明）
    params = Column(JSONType, nullable=True)  # 参数配置，如 temperature, max_tokens
    is_default = Column(Boolean, default=False)
    status = Column(String(50), default="active")  # active/inactive

    # Embedding特有字段
    dimension = Column(Integer, nullable=True)  # 向量维度
    max_input_length = Column(Integer, nullable=True)  # 最大输入长度

    # LLM特有字段
    is_vlm = Column(Boolean, default=False)  # 是否为视觉语言模型（支持识别图片）

    # 日志保存
    save_logs = Column(Boolean, default=False)  # 是否保存请求响应日志