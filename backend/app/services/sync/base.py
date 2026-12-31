# 数据同步适配器基类
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, AsyncIterator
from pydantic import BaseModel
from datetime import datetime

logger = logging.getLogger(__name__)


class SyncConfig(BaseModel):
    """同步配置"""
    batch_size: int = 100
    incremental: bool = False
    since: Optional[datetime] = None
    target_types: List[str] = ["chunks", "qa_records"]


class SchemaInfo(BaseModel):
    """Schema信息"""
    table_name: str
    columns: List[Dict[str, Any]] = []
    row_count: Optional[int] = None


class FieldMapping(BaseModel):
    """字段映射"""
    source_field: str
    target_field: str
    transform: Optional[str] = None


class BaseSyncAdapter(ABC):
    """数据同步适配器基类"""

    source_type: str
    system_type: str
    display_name: str

    def __init__(self, connection_config: Dict[str, Any]):
        self.connection_config = self._normalize_config(connection_config or {})
        self._connection = None

    @staticmethod
    def _normalize_config(config: Dict[str, Any]) -> Dict[str, Any]:
        """把前端传入的 db_url 形式配置解析成 host/port/database/username 等标准键"""
        if "db_url" in config and "host" not in config:
            try:
                from urllib.parse import urlparse, unquote

                db_url = config["db_url"]
                parsed = urlparse(db_url)
                # host:port/db 简写会被 urlparse 当作 scheme=host，补 // 走标准解析
                if parsed.scheme and not parsed.hostname and "://" not in db_url:
                    parsed = urlparse("//" + db_url)
                if parsed.scheme and parsed.hostname:
                    if not config.get("db_type"):
                        config["db_type"] = parsed.scheme
                    config["host"] = parsed.hostname
                    if parsed.port:
                        config["port"] = parsed.port
                    if parsed.path and len(parsed.path) > 1:
                        config["database"] = parsed.path.lstrip("/")
                    if parsed.username:
                        config["username"] = unquote(parsed.username)
                    config["password"] = config.get("password") or (unquote(parsed.password) if parsed.password else None)
                elif "://" not in db_url:
                    # host:port/db 简写
                    host_part, _, db_part = db_url.partition("/")
                    host, _, port = host_part.partition(":")
                    if host:
                        config["host"] = host
                    if port.isdigit():
                        config["port"] = int(port)
                    if db_part:
                        config["database"] = db_part
            except Exception as e:
                # db_url 解析失败时保留原始配置继续尝试连接，但需留痕便于排查
                logger.warning(f"db_url 解析失败，使用原始配置: {e}")
        return config

    @abstractmethod
    async def connect(self) -> bool:
        """建立连接"""
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """断开连接"""
        pass

    async def __aenter__(self) -> "BaseSyncAdapter":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        # __aexit__ 中断开连接绝不抛错，避免掩盖业务异常
        try:
            await self.disconnect()
        except Exception:
            pass

    @abstractmethod
    async def test_connection(self) -> Dict[str, Any]:
        """测试连接"""
        pass

    @abstractmethod
    async def get_schema(self) -> List[SchemaInfo]:
        """获取数据库Schema"""
        pass

    @abstractmethod
    async def get_tables(self) -> List[str]:
        """获取可用表/集合列表"""
        pass

    @abstractmethod
    async def fetch_data(
        self,
        table: str,
        config: SyncConfig
    ) -> AsyncIterator[Dict[str, Any]]:
        """获取数据"""
        pass

    @abstractmethod
    def get_default_mappings(self) -> Dict[str, List[FieldMapping]]:
        """获取默认字段映射"""
        pass

    def transform_data(
        self,
        raw_data: Dict[str, Any],
        mapping: List[FieldMapping],
        target_type: str
    ) -> Dict[str, Any]:
        """数据转换"""
        result = {}
        for m in mapping:
            value = raw_data.get(m.source_field)
            if m.transform:
                value = self._apply_transform(value, m.transform)
            result[m.target_field] = value
        return result

    def _apply_transform(self, value: Any, transform: str) -> Any:
        """应用转换函数"""
        transforms = {
            "to_string": lambda v: str(v) if v else None,
            "to_int": lambda v: int(v) if v else 0,
            "to_float": lambda v: float(v) if v else 0.0,
            "to_datetime": lambda v: datetime.fromisoformat(v) if v else None,
            "json_to_list": lambda v: list(v.values()) if isinstance(v, dict) else v,
        }
        if transform in transforms:
            return transforms[transform](value)
        return value