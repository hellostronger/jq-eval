# 压测任务API路由
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional
from uuid import UUID
from pydantic import BaseModel

from ...core.database import get_db
from ._common import get_or_404, start_task
from ...core.utc_datetime import UTCDatetime
from ...models import LoadTest, LoadTestStatus, RAGSystem, Dataset, Model

router = APIRouter()


# Pydantic Schemas
class LoadTestCreate(BaseModel):
    name: str
    description: Optional[str] = None
    rag_system_id: Optional[UUID] = None
    target_model_id: Optional[UUID] = None  # 大模型直连压测（与 rag_system_id 二选一）
    test_mode: str  # qps_limit / latency_dist
    test_type: str  # first_token / full_response
    latency_threshold: Optional[float] = None  # 时延阈值（秒），latency_dist模式下可选

    # QPS上限测试参数
    initial_concurrency: Optional[int] = 10  # 起始并发数
    step: Optional[int] = 10  # 递增步长
    max_concurrency: Optional[int] = 100  # 最大并发上限

    # 响应时间分布测试参数
    concurrency_levels: Optional[List[int]] = None  # 并发级别数组

    # 测试数据来源
    dataset_id: Optional[UUID] = None
    questions: Optional[List[str]] = None


class LoadTestUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    rag_system_id: Optional[UUID] = None
    target_model_id: Optional[UUID] = None
    test_mode: Optional[str] = None
    test_type: Optional[str] = None
    latency_threshold: Optional[float] = None
    initial_concurrency: Optional[int] = None
    step: Optional[int] = None
    max_concurrency: Optional[int] = None
    concurrency_levels: Optional[List[int]] = None
    dataset_id: Optional[UUID] = None
    questions: Optional[List[str]] = None


class LoadTestResponse(BaseModel):
    id: UUID
    name: str
    description: Optional[str] = None
    rag_system_id: Optional[UUID] = None
    target_model_id: Optional[UUID] = None
    test_mode: str
    test_type: str
    latency_threshold: Optional[float] = None
    initial_concurrency: Optional[int] = None
    step: Optional[int] = None
    max_concurrency: Optional[int] = None
    concurrency_levels: Optional[List[int]] = None
    dataset_id: Optional[UUID] = None
    questions: Optional[List[str]] = None
    status: str
    progress: int
    error: Optional[str] = None
    result: Optional[dict] = None
    started_at: Optional[UTCDatetime] = None
    completed_at: Optional[UTCDatetime] = None
    created_at: Optional[UTCDatetime] = None

    class Config:
        from_attributes = True


@router.post("", response_model=LoadTestResponse)
async def create_load_test(
    data: LoadTestCreate,
    db: AsyncSession = Depends(get_db)
):
    """创建压测任务"""
    # 压测对象校验：RAG系统 与 大模型 二选一
    if not data.rag_system_id and not data.target_model_id:
        raise HTTPException(status_code=400, detail="必须指定压测对象：RAG系统或大模型")

    if data.rag_system_id:
        result = await db.execute(select(RAGSystem).where(RAGSystem.id == data.rag_system_id))
        rag_system = result.scalar_one_or_none()
        if not rag_system:
            raise HTTPException(status_code=404, detail="RAG系统不存在")

    if data.target_model_id:
        result = await db.execute(select(Model).where(Model.id == data.target_model_id))
        model = result.scalar_one_or_none()
        if not model:
            raise HTTPException(status_code=404, detail="大模型不存在")
        if model.model_type != "llm":
            raise HTTPException(status_code=400, detail="压测目标必须是 LLM 类型模型")

    # 测试数据校验：必须提供自定义问题或数据集，否则任务执行时会报"没有可用的测试问题"
    if not data.questions and not data.dataset_id:
        raise HTTPException(status_code=400, detail="必须提供测试问题或选择数据集")

    # 如果指定了数据集，检查数据集是否存在且有测试问题
    if data.dataset_id:
        result = await db.execute(select(Dataset).where(Dataset.id == data.dataset_id))
        dataset = result.scalar_one_or_none()
        if not dataset:
            raise HTTPException(status_code=404, detail="数据集不存在")
        from ...models.dataset import QARecord
        from sqlalchemy import func
        qa_count_result = await db.execute(
            select(func.count()).select_from(QARecord).where(QARecord.dataset_id == data.dataset_id)
        )
        qa_count = qa_count_result.scalar() or 0
        if qa_count == 0:
            raise HTTPException(status_code=400, detail="数据集中没有测试问题，请先导入 QA 数据")

    load_test = LoadTest(
        name=data.name,
        description=data.description,
        rag_system_id=data.rag_system_id,
        target_model_id=data.target_model_id,
        test_mode=data.test_mode,
        test_type=data.test_type,
        latency_threshold=data.latency_threshold,
        initial_concurrency=data.initial_concurrency,
        step=data.step,
        max_concurrency=data.max_concurrency,
        concurrency_levels=data.concurrency_levels,
        dataset_id=data.dataset_id,
        questions=data.questions,
        status=LoadTestStatus.PENDING.value
    )
    db.add(load_test)
    await db.commit()
    await db.refresh(load_test)
    return load_test


@router.get("", response_model=List[LoadTestResponse])
async def list_load_tests(
    rag_system_id: Optional[UUID] = None,
    status: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取压测任务列表"""
    query = select(LoadTest)
    if rag_system_id:
        query = query.where(LoadTest.rag_system_id == rag_system_id)
    if status:
        query = query.where(LoadTest.status == status)
    result = await db.execute(query.order_by(LoadTest.created_at.desc()))
    return result.scalars().all()


@router.get("/{load_test_id}", response_model=LoadTestResponse)
async def get_load_test(
    load_test_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取压测任务详情"""
    load_test = await get_or_404(db, LoadTest, load_test_id, "压测任务不存在")
    return load_test


@router.put("/{load_test_id}", response_model=LoadTestResponse)
async def update_load_test(
    load_test_id: UUID,
    data: LoadTestUpdate,
    db: AsyncSession = Depends(get_db)
):
    """更新压测任务"""
    load_test = await get_or_404(db, LoadTest, load_test_id, "压测任务不存在")

    if load_test.status == LoadTestStatus.RUNNING.value:
        raise HTTPException(status_code=400, detail="运行中的任务无法修改")

    # 更新字段
    update_data = data.model_dump(exclude_unset=True)
    for key, value in update_data.items():
        setattr(load_test, key, value)

    await db.commit()
    await db.refresh(load_test)
    return load_test


@router.delete("/{load_test_id}")
async def delete_load_test(
    load_test_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """删除压测任务"""
    load_test = await get_or_404(db, LoadTest, load_test_id, "压测任务不存在")

    if load_test.status == LoadTestStatus.RUNNING.value:
        raise HTTPException(status_code=400, detail="运行中的任务无法删除")

    await db.delete(load_test)
    await db.commit()
    return {"message": "删除成功"}


@router.post("/{load_test_id}/run")
async def run_load_test(
    load_test_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """执行压测任务"""
    load_test = await get_or_404(db, LoadTest, load_test_id, "压测任务不存在")

    if load_test.status == LoadTestStatus.RUNNING.value:
        raise HTTPException(status_code=400, detail="任务正在执行中")

    # 置运行中并派发；broker 不可达时状态自动回滚
    from ...tasks.load_test_tasks import load_test_task
    task = await start_task(db, load_test, lambda: load_test_task.delay(str(load_test_id)))

    return {
        "message": "压测任务已启动",
        "load_test_id": str(load_test_id),
        "task_id": task.id
    }