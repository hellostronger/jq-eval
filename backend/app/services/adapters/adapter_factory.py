# RAG系统适配器工厂
from typing import Dict, Any, Type
from .base import BaseRAGAdapter


# 适配器注册表（延迟导入）
ADAPTER_REGISTRY: Dict[str, str] = {
    "dify": "app.services.adapters.dify_adapter.DifyAdapter",
    "ragflow": "app.services.adapters.ragflow_adapter.RAGFlowAdapter",
    "coze": "app.services.adapters.coze_adapter.CozeAdapter",
    "fastgpt": "app.services.adapters.fastgpt_adapter.FastGPTAdapter",
    "n8n": "app.services.adapters.n8n_adapter.N8nAdapter",
    "custom": "app.services.adapters.custom_adapter.CustomAdapter",
    "direct_llm": "app.services.adapters.direct_llm_adapter.DirectLLMAdapter",
    "jq_memory": "app.services.adapters.jq_memory_adapter.JqMemoryAdapter",
    # 开源记忆框架（mem0 / mem0-hybrid / langmem / 词面基线），经桥接服务接入
    "openmem": "app.services.adapters.openmem_adapter.OpenMemAdapter",
    # 大厂 / 通用 profile：入库与评测共用 api_ingest 的 profile 配置
    "baidu_qianfan": "app.services.adapters.profile_adapter.BaiduQianfanAdapter",
    "aliyun_bailian": "app.services.adapters.profile_adapter.AliyunBailianAdapter",
    "tencent_hunyuan": "app.services.adapters.profile_adapter.TencentHunyuanAdapter",
    "tencent_yuanqi": "app.services.adapters.profile_adapter.TencentYuanqiAdapter",
    "volcengine_ark": "app.services.adapters.profile_adapter.VolcengineArkAdapter",
    "xfyun_spark": "app.services.adapters.profile_adapter.XfyunSparkAdapter",
    "openai_compatible": "app.services.adapters.profile_adapter.OpenAICompatibleAdapter",
    "generic": "app.services.adapters.profile_adapter.ProfileAdapter",
}


class AdapterFactory:
    """RAG系统适配器工厂"""

    @staticmethod
    def create(system_type: str, config: Dict[str, Any]) -> BaseRAGAdapter:
        """创建适配器实例"""
        if system_type not in ADAPTER_REGISTRY:
            # 新增的开源连接器（AnythingLLM / Open WebUI / LightRAG 等）与
            # pageindex / llm_wiki 不需要单独适配器：统一复用 api_ingest 的 ask。
            from app.services.api_ingest import supports_api_ingest

            if supports_api_ingest(system_type):
                from .connector_adapter import ConnectorAdapter

                return ConnectorAdapter(config, system_type=system_type)
            raise ValueError(f"不支持的系统类型: {system_type}")

        # 动态导入适配器类
        module_path = ADAPTER_REGISTRY[system_type]
        parts = module_path.rsplit(".", 1)
        module_name = parts[0]
        class_name = parts[1]

        import importlib
        module = importlib.import_module(module_name)
        adapter_class: Type[BaseRAGAdapter] = getattr(module, class_name)

        return adapter_class(config)

    @staticmethod
    def get_supported_systems() -> list:
        """获取支持的系统列表"""
        return list(ADAPTER_REGISTRY.keys())