# 静态数据加密（API 密钥等敏感字段）
#
# Model.api_key_encrypted 列通过 EncryptedText 类型在写库时 Fernet 加密、
# 读库时自动解密；对上层代码完全透明。历史明文行解密失败时原样返回，
# 下次更新自动转加密——渐进迁移无需数据脚本。
#
# 密钥环（keyring）：主密钥轮换时，旧密文不能立刻变成垃圾数据，
# 否则一次轮换就要人工重录全部上游 API Key。这里允许配置多把密钥——
# FIELD_ENCRYPTION_KEY 是当前主密钥，FIELD_ENCRYPTION_KEYS 是历史主密钥列表，
# 解密时逐把尝试，命中即止；加密永远用当前主密钥。
import base64
import hashlib
import logging
from typing import List

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import Text
from sqlalchemy.types import TypeDecorator

from .config import settings

logger = logging.getLogger(__name__)

_FERNET_PREFIX = "gAAAAA"  # Fernet token 固定头部（version 0x80 + timestamp 编码）


def _derive_from_secret(secret: str) -> str:
    """从 SECRET_KEY 派生 Fernet key（SHA-256 摘要转 base64）"""
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii")


def _load_fernet_keys() -> List[str]:
    """按「当前主密钥 → 历史主密钥」顺序返回全部可用密钥（去重保序）"""
    keys: List[str] = []

    current = (settings.FIELD_ENCRYPTION_KEY or "").strip()
    if current:
        keys.append(current)
    else:
        if settings.SECRET_KEY == "your-secret-key-change-in-production":
            logger.warning(
                "FIELD_ENCRYPTION_KEY 未配置且 SECRET_KEY 为默认占位值，"
                "API 密钥加密仅具形式意义；生产环境请在 .env 设置独立密钥"
            )
        # SECRET_KEY 派生：SHA-256 摘要转 base64 作为 32 字节 Fernet key
        keys.append(_derive_from_secret(settings.SECRET_KEY))

    for raw in (settings.FIELD_ENCRYPTION_KEYS or "").split(","):
        raw = raw.strip()
        if raw:
            keys.append(raw)

    seen = set()
    unique: List[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return unique


_fernets: List[Fernet] | None = None


def _get_fernets() -> List[Fernet]:
    """惰性构建密钥环；配置在进程内不变，故只构建一次"""
    global _fernets
    if _fernets is None:
        _fernets = [Fernet(k.encode("ascii") if isinstance(k, str) else k)
                    for k in _load_fernet_keys()]
    return _fernets


def _get_fernet() -> Fernet:
    """当前主密钥（加密用）"""
    return _get_fernets()[0]


def encrypt_value(plain: str) -> str:
    """用当前主密钥加密明文；空值原样返回"""
    if not plain:
        return plain
    return _get_fernet().encrypt(plain.encode("utf-8")).decode("ascii")


def decrypt_value(stored: str) -> str:
    """解密存储值；非 Fernet 格式（历史明文）原样返回。

    密钥环逐把尝试：当前主密钥解不开就试历史主密钥，
    全部失败才判定不可解（返回空串而非密文，避免错误凭据被透传给上游）。
    """
    if not stored or not stored.startswith(_FERNET_PREFIX):
        return stored
    for fernet in _get_fernets():
        try:
            return fernet.decrypt(stored.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError):
            continue
    logger.error(
        "API 密钥解密失败（当前与历史主密钥均不匹配），需在模型配置页重新录入"
    )
    return ""


class EncryptedText(TypeDecorator):
    """透明加密文本列：写库自动加密、读库自动解密。

    历史明文行（无 Fernet 前缀）读时原样返回，下次更新自动转为加密——
    渐进迁移无需数据脚本。上层代码（掩码展示/出站请求头/LangChain 构造）
    拿到的始终是明文，杜绝"忘了 decrypt"把密文当密钥发给上游的整类 bug。
    """

    impl = Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, str) and value.startswith(_FERNET_PREFIX):
            return value  # 已是密文，避免二次加密
        return encrypt_value(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return decrypt_value(value)
