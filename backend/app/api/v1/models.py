# 模型管理路由
import json
import logging
from fastapi import APIRouter, Depends, HTTPException, Body
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional
from uuid import UUID
from pydantic import BaseModel, Field

from ...core.database import get_db
from ...models import Model

router = APIRouter()
logger = logging.getLogger(__name__)

from ._common import mask_api_key, get_or_404, commit_delete
from app.core.exceptions import format_error

# Pydantic Schemas
# 本接口负责管理的 params 键：更新时这几个由提交值覆盖，
# 其余键（timeout/max_retries 等）原样保留，避免静默丢失。
_MANAGED_PARAM_KEYS = {"temperature", "max_tokens", "extra_params"}


class ModelCreate(BaseModel):
    name: str = Field(..., max_length=200)
    model_type: str  # llm/embedding/reranker/doc_parser
    provider: Optional[str] = None
    model_name: Optional[str] = None
    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048
    is_default: bool = False
    dimension: Optional[int] = None
    max_input_length: Optional[int] = None
    save_logs: bool = False  # 是否保存请求响应日志
    is_vlm: bool = False  # 是否为视觉语言模型（支持识别图片）
    extra_params: Optional[dict] = None  # 额外请求参数，顶层透传给LLM API，如 {"thinking": {"type": "disabled"}}
    # 出站超时与重试：思考型模型单次生成可能远超默认 300s，此前只能改数据库，
    # 且下一次从界面编辑模型会被整体重建的 params 悄悄抹掉
    timeout: Optional[int] = None
    max_retries: Optional[int] = None
    # 文档解析服务配置（doc_parser 类型）
    parse_config: Optional[dict] = None  # 如 {"output_format": "markdown", "language": "ch", "backend_url": "pipeline"}


class ModelResponse(BaseModel):
    id: UUID
    name: str = Field(..., max_length=200)
    model_type: str
    provider: Optional[str]
    model_name: Optional[str]
    endpoint: Optional[str]
    api_key_masked: Optional[str] = None  # 掩码显示，如 "sk-***...***abc"
    params: Optional[dict]
    is_default: bool
    status: str
    dimension: Optional[int]
    max_input_length: Optional[int]
    save_logs: bool = False  # 是否保存请求响应日志
    is_vlm: bool = False  # 是否为视觉语言模型

    class Config:
        from_attributes = True


class ModelTestRequest(BaseModel):
    test_prompt: Optional[str] = "Hello, this is a test."


def model_to_response(model: Model) -> dict:
    """将 Model 转换为响应字典，添加掩码的 API key"""
    return {
        "id": model.id,
        "name": model.name,
        "model_type": model.model_type,
        "provider": model.provider,
        "model_name": model.model_name,
        "endpoint": model.endpoint,
        "api_key_masked": mask_api_key(model.api_key_encrypted),
        "params": model.params,
        "is_default": model.is_default,
        "status": model.status,
        "dimension": model.dimension,
        "max_input_length": model.max_input_length,
        "save_logs": model.save_logs or False,
        "is_vlm": model.is_vlm or False,
    }


@router.post("", response_model=ModelResponse)
async def create_model(
    data: ModelCreate,
    db: AsyncSession = Depends(get_db)
):
    """创建模型配置"""
    params = {
        "temperature": data.temperature,
        "max_tokens": data.max_tokens
    }
    # 出站超时/重试：仅在显式给出时写入，留空则由 llm_client 用默认值
    if data.timeout is not None:
        params["timeout"] = data.timeout
    if data.max_retries is not None:
        params["max_retries"] = data.max_retries
    # 额外请求参数（顶层透传给LLM API）
    if data.extra_params:
        params["extra_params"] = data.extra_params
    # 文档解析服务：解析配置直接放 params
    if data.parse_config:
        params.update(data.parse_config)
    model = Model(
        name=data.name,
        model_type=data.model_type,
        provider=data.provider,
        model_name=data.model_name,
        endpoint=data.endpoint,
        api_key_encrypted=data.api_key,
        params=params,
        is_default=data.is_default,
        dimension=data.dimension,
        max_input_length=data.max_input_length,
        save_logs=data.save_logs,
        is_vlm=data.is_vlm,
    )
    db.add(model)
    await db.commit()
    await db.refresh(model)
    return model_to_response(model)


@router.get("", response_model=List[ModelResponse])
async def list_models(
    type: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取模型列表"""
    query = select(Model)
    if type:
        query = query.where(Model.model_type == type)
    result = await db.execute(query)
    models = result.scalars().all()
    return [model_to_response(m) for m in models]


@router.get("/{model_id}", response_model=ModelResponse)
async def get_model(
    model_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取模型详情"""
    model = await get_or_404(db, Model, model_id, "模型不存在")
    return model_to_response(model)


@router.put("/{model_id}", response_model=ModelResponse)
async def update_model(
    model_id: UUID,
    data: ModelCreate,
    db: AsyncSession = Depends(get_db)
):
    """更新模型配置"""
    model = await get_or_404(db, Model, model_id, "模型不存在")

    model.name = data.name
    model.model_type = data.model_type
    model.provider = data.provider
    model.model_name = data.model_name
    model.endpoint = data.endpoint
    # 只有传入了新的 api_key 才更新
    if data.api_key:
        model.api_key_encrypted = data.api_key
    # params 不能整体重建：接口没暴露的键（如 timeout/max_retries，
    # 只能直接改数据库设的）会被无声抹掉，出站超时悄悄回落到默认值。
    # 与 api_key 同一口径——只有显式提交了才覆盖。
    new_params = {
        "temperature": data.temperature,
        "max_tokens": data.max_tokens,
        **{k: v for k, v in (model.params or {}).items()
           if k not in _MANAGED_PARAM_KEYS},
    }
    if data.timeout is not None:
        new_params["timeout"] = data.timeout
    if data.max_retries is not None:
        new_params["max_retries"] = data.max_retries
    if data.extra_params:
        new_params["extra_params"] = data.extra_params
    else:
        new_params.pop("extra_params", None)
    new_params.update(data.parse_config or {})
    model.params = new_params
    model.is_default = data.is_default
    model.dimension = data.dimension
    model.max_input_length = data.max_input_length
    model.save_logs = data.save_logs
    model.is_vlm = data.is_vlm

    await db.commit()
    await db.refresh(model)
    return model_to_response(model)


@router.delete("/{model_id}")
async def delete_model(
    model_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """删除模型配置"""
    model = await get_or_404(db, Model, model_id, "模型不存在")
    await db.delete(model)
    await commit_delete(db, "该模型已被评估任务或其他资源引用，无法删除")
    return {"message": "删除成功"}


@router.post("/{model_id}/test")
async def test_model(
    model_id: UUID,
    db: AsyncSession = Depends(get_db),
    data: Optional[ModelTestRequest] = Body(default=None)
):
    """测试模型连接"""
    logger.info(f"开始测试模型 {model_id}")
    test_prompt = data.test_prompt if data else "Hello, this is a test."

    model = await db.get(Model, model_id)
    if not model:
        logger.warning(f"模型 {model_id} 不存在")
        raise HTTPException(status_code=404, detail="模型不存在")

    logger.info(f"模型信息: name={model.name}, type={model.model_type}, provider={model.provider}, endpoint={model.endpoint}")

    try:
        import httpx

        params = model.params or {}
        provider = model.provider or "openai"

        # 根据供应商构建请求
        if model.model_type == "llm":
            request_data = _build_llm_test_request(provider, model, test_prompt, params)
            logger.info(f"LLM测试请求: url={request_data['url']}")
        elif model.model_type == "embedding":
            request_data = _build_embedding_test_request(provider, model, test_prompt)
            logger.info(f"Embedding测试请求: url={request_data['url']}")
        elif model.model_type == "doc_parser":
            # 文档解析服务：健康检查（MinerU自部署用 /docs 探活）
            request_data = _build_doc_parser_test_request(provider, model)
            logger.info(f"DocParser测试请求: url={request_data['url']}")
        else:
            logger.info("非LLM/Embedding模型，直接返回成功")
            return {
                "success": True,
                "message": "配置验证通过",
                "model_id": str(model_id)
            }

        logger.info(f"发送请求到 {request_data['url']}...")
        # MinerU 走直连：系统代理的 https:// 条目会让 httpx 对明文代理端口做 TLS 握手而失败
        async with httpx.AsyncClient(
            timeout=300.0, trust_env=model.model_type != "doc_parser"
        ) as client:
            if request_data.get("method") == "GET":
                response = await client.get(request_data["url"], headers=request_data["headers"])
                logger.info(f"收到响应: status={response.status_code}")
                if response.status_code != 200:
                    logger.error(f"API返回错误: {response.status_code} - {response.text[:200]}")
                    return {
                        "success": False,
                        "error": f"API返回错误: {response.status_code} - {response.text[:200]}",
                        "model_id": str(model_id)
                    }
            elif model.model_type == "doc_parser":
                # MinerU 官方API：POST 空批量请求验证 Token。
                # 401/403 => Token 无效；200 且返回 JSON（code 或 msg 字段）=> 认证链路通了
                response = await client.post(
                    request_data["url"],
                    headers=request_data["headers"],
                    json=request_data["body"],
                )
                logger.info(f"收到响应: status={response.status_code}")
                if response.status_code in (401, 403):
                    return {
                        "success": False,
                        "error": "MinerU Token 无效或已过期，请在 mineru.net API 管理页重新创建",
                        "model_id": str(model_id)
                    }
                if response.status_code != 200:
                    return {
                        "success": False,
                        "error": f"API返回错误: {response.status_code} - {response.text[:200]}",
                        "model_id": str(model_id)
                    }
                try:
                    body = response.json()
                except ValueError:
                    return {
                        "success": False,
                        "error": f"响应不是有效JSON: {response.text[:200]}",
                        "model_id": str(model_id)
                    }
                # code=0 或业务层校验错误（如 files 为空）都说明网络与认证链路正常
                if isinstance(body, dict) and ("code" in body or "msg" in body):
                    return {
                        "success": True,
                        "message": "MinerU 官方 API Token 验证通过",
                        "model_id": str(model_id)
                    }
                return {
                    "success": False,
                    "error": f"MinerU API 响应异常: {str(body)[:200]}",
                    "model_id": str(model_id)
                }
            elif model.model_type == "embedding":
                # Embedding 接口返回普通 JSON，不是 SSE 流
                response = await client.post(
                    request_data["url"],
                    headers=request_data["headers"],
                    json=request_data["body"]
                )
                logger.info(f"收到响应: status={response.status_code}")
                if response.status_code != 200:
                    logger.error(f"Embedding API返回错误: {response.status_code} - {response.text[:200]}")
                    return {
                        "success": False,
                        "error": f"API返回错误: {response.status_code} - {response.text[:200]}",
                        "model_id": str(model_id)
                    }
                try:
                    body = response.json()
                    embeddings = body.get("data") or []
                    dimension = len((embeddings[0] or {}).get("embedding") or []) if embeddings else 0
                except ValueError:
                    return {
                        "success": False,
                        "error": f"响应不是有效JSON: {response.text[:200]}",
                        "model_id": str(model_id)
                    }
                if not dimension:
                    return {
                        "success": False,
                        "error": "接口返回成功但未包含向量数据",
                        "model_id": str(model_id)
                    }
                logger.info(f"Embedding 模型 {model_id} 测试成功, 维度={dimension}")
                return {
                    "success": True,
                    "message": f"测试成功，向量维度: {dimension}",
                    "dimension": dimension,
                    "model_id": str(model_id)
                }
            else:
                # 探测请求为流式：读到首个有效分片即判定连通，提前断开
                first_content: Optional[str] = None
                async with client.stream(
                    "POST",
                    request_data["url"],
                    headers=request_data["headers"],
                    json=request_data["body"]
                ) as response:
                    logger.info(f"收到响应: status={response.status_code}")
                    if response.status_code != 200:
                        error_text = (await response.aread()).decode("utf-8", errors="replace")
                        logger.error(f"API返回错误: {response.status_code} - {error_text[:200]}")
                        return {
                            "success": False,
                            "error": f"API返回错误: {response.status_code} - {error_text[:200]}",
                            "model_id": str(model_id)
                        }
                    # 逐行读取 SSE，拿到首个内容分片即成功
                    async for line in response.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                            # 推理类模型可能先输出 reasoning_content
                            if delta.get("content") or delta.get("reasoning_content"):
                                first_content = delta.get("content") or delta.get("reasoning_content")
                                break
                        except json.JSONDecodeError:
                            continue
                if first_content is None:
                    logger.error(f"模型 {model_id} 流式响应无内容分片")
                    return {
                        "success": False,
                        "error": "连接成功但未收到模型回复内容",
                        "model_id": str(model_id)
                    }
            logger.info(f"模型 {model_id} 测试成功")
            return {
                "success": True,
                "message": "模型连接测试成功",
                "model_id": str(model_id)
            }

    except httpx.ConnectError as e:
        logger.error(f"无法连接到API地址: {format_error(e)}")
        return {
            "success": False,
            "error": f"无法连接到API地址: {format_error(e)}",
            "model_id": str(model_id)
        }
    except httpx.TimeoutException:
        logger.error(f"连接超时: {request_data.get('url', 'unknown')}")
        return {
            "success": False,
            "error": "连接超时，请检查API地址是否正确",
            "model_id": str(model_id)
        }
    except Exception as e:
        logger.error(f"测试模型 {model_id} 异常: {type(e).__name__}: {format_error(e)}")
        return {
            "success": False,
            "error": format_error(e),
            "model_id": str(model_id)
        }


def _build_llm_test_request(provider: str, model, test_prompt: str, params: dict) -> dict:
    """构建 LLM 测试请求"""
    model_name = model.model_name or model.name
    api_key = model.api_key_encrypted
    endpoint = model.endpoint
    # 额外请求参数顶层透传
    extra_params = params.get("extra_params") or {}

    def _body(**base):
        # 探测走流式：收到首个分片即判定连通。
        # 推理类模型（如 minimax-m3）非流式需等全部生成完（可达 40s+），会误报超时。
        return {**base, "stream": True, **extra_params}

    if provider == "azure":
        # Azure OpenAI 使用 api-key header 和 deployments 路径
        return {
            "url": f"{endpoint}/deployments/{model_name}/chat/completions?api-version=2024-02-01",
            "headers": {
                "api-key": api_key,
                "Content-Type": "application/json"
            },
            "body": _body(
                messages=[{"role": "user", "content": test_prompt}],
                max_tokens=params.get("max_tokens", 100),
                temperature=params.get("temperature", 0.7),
            )
        }
    elif provider == "zhipuai":
        # 智谱AI
        return {
            "url": f"{endpoint}/chat/completions",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            "body": _body(
                model=model_name,
                messages=[{"role": "user", "content": test_prompt}],
                max_tokens=params.get("max_tokens", 100),
                temperature=params.get("temperature", 0.7),
            )
        }
    elif provider == "baidu":
        # 百度千帆 - 需要先获取 access_token
        return {
            "url": f"{endpoint}/chat/completions",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            "body": _body(
                model=model_name,
                messages=[{"role": "user", "content": test_prompt}],
                max_tokens=params.get("max_tokens", 100),
                temperature=params.get("temperature", 0.7),
            )
        }
    elif provider == "aliyun":
        # 阿里云百炼
        return {
            "url": f"{endpoint}/chat/completions",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            "body": _body(
                model=model_name,
                messages=[{"role": "user", "content": test_prompt}],
                max_tokens=params.get("max_tokens", 100),
                temperature=params.get("temperature", 0.7),
            )
        }
    elif provider == "volcengine":
        # 火山引擎
        return {
            "url": f"{endpoint}/chat/completions",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            "body": _body(
                model=model_name,
                messages=[{"role": "user", "content": test_prompt}],
                max_tokens=params.get("max_tokens", 100),
                temperature=params.get("temperature", 0.7),
            )
        }
    else:
        # OpenAI 及兼容格式 (默认)
        return {
            "url": f"{endpoint}/chat/completions",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            "body": _body(
                model=model_name,
                messages=[{"role": "user", "content": test_prompt}],
                max_tokens=params.get("max_tokens", 100),
                temperature=params.get("temperature", 0.7),
            )
        }


def _build_doc_parser_test_request(provider: str, model) -> dict:
    """构建文档解析服务测试请求（探活）"""
    endpoint = (model.endpoint or "").rstrip("/")

    if provider in ("mineru", "mineru_self"):  # MinerU 自部署（FastAPI /file_parse）
        return {"url": f"{endpoint}/docs", "headers": {}, "method": "GET"}
    elif provider == "mineru_api":  # MinerU 官方API：无健康检查端点，用空批量请求验证 Token
        api_key = model.api_key_encrypted
        if not api_key:
            return {"url": "", "headers": {}, "method": "GET"}
        return {
            "url": "https://mineru.net/api/v4/file-urls/batch",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "*/*",
            },
            "method": "POST",
            "body": {"files": [], "model_version": "vlm"},
        }
    else:
        # 通用：探活 endpoint 根路径
        return {"url": endpoint or "http://localhost:8000/docs", "headers": {}, "method": "GET"}


def _build_embedding_test_request(provider: str, model, test_prompt: str) -> dict:
    """构建 Embedding 测试请求"""
    model_name = model.model_name or model.name
    api_key = model.api_key_encrypted
    endpoint = model.endpoint

    if provider == "azure":
        return {
            "url": f"{endpoint}/deployments/{model_name}/embeddings?api-version=2024-02-01",
            "headers": {
                "api-key": api_key,
                "Content-Type": "application/json"
            },
            "body": {
                "input": test_prompt
            }
        }
    else:
        # OpenAI 及兼容格式
        return {
            "url": f"{endpoint}/embeddings",
            "headers": {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            "body": {
                "model": model_name,
                "input": test_prompt
            }
        }