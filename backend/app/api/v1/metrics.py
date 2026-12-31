# 指标市场路由
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional, Dict, Any
from uuid import UUID
from pydantic import BaseModel

from ...core.database import get_db
from ...models import MetricDefinition

router = APIRouter()


# Pydantic Schemas
class MetricCreate(BaseModel):
    name: str
    display_name: str
    display_name_en: Optional[str] = None
    description: Optional[str] = None
    category: str  # retrieval/generation/quality/performance/custom
    framework: Optional[str] = None
    eval_stage: str = "result"  # process/result
    params_schema: Optional[Dict[str, Any]] = None
    default_params: Dict[str, Any] = {}
    requires_llm: bool = True
    requires_embedding: bool = False
    requires_ground_truth: bool = False
    requires_contexts: bool = False
    range_min: float = 0.0
    range_max: float = 1.0
    higher_is_better: bool = True


class MetricResponse(BaseModel):
    id: UUID
    name: str
    display_name: str
    display_name_en: Optional[str]
    description: Optional[str]
    category: str
    framework: Optional[str]
    eval_stage: str
    # 作用域：rag=检索/生成评估，training_data=训练数据质量评估
    scope: str
    # 适用的训练数据类型（仅 training_data 作用域有值）
    data_types: Optional[List[str]]
    default_threshold: Optional[float]
    threshold_type: Optional[str]
    requires_llm: bool
    requires_embedding: bool
    requires_ground_truth: bool
    requires_contexts: bool
    usage_count: int
    is_builtin: bool

    class Config:
        from_attributes = True


@router.get("", response_model=List[MetricResponse])
async def list_metrics(
    category: Optional[str] = None,
    framework: Optional[str] = None,
    eval_stage: Optional[str] = None,
    scope: Optional[str] = None,
    data_type: Optional[str] = None,
    search: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """浏览指标市场

    scope 区分两套指标体系；训练数据页按 data_type 取自己那批指标
    （llm/embedding/reranker/dpo/vlm/vla/reward_model）。
    """
    query = select(MetricDefinition).where(
        MetricDefinition.is_active == True,
        MetricDefinition.is_public == True
    )

    if category:
        query = query.where(MetricDefinition.category == category)
    if framework:
        query = query.where(MetricDefinition.framework == framework)
    if eval_stage:
        query = query.where(MetricDefinition.eval_stage == eval_stage)
    if scope:
        query = query.where(MetricDefinition.scope == scope)

    if search:
        query = query.where(
            MetricDefinition.name.ilike(f"%{search}%") |
            MetricDefinition.display_name.ilike(f"%{search}%")
        )

    query = query.order_by(MetricDefinition.sort_order, MetricDefinition.usage_count.desc())
    result = await db.execute(query)
    metrics = list(result.scalars().all())

    # data_types 是数组列，下推到 SQL 会走方言相关的 contains 语义
    # （非 PG 方言退化为子串匹配，"llm" 会误命中 "llm_x"），故取出后在 Python 里过滤
    if data_type:
        metrics = [m for m in metrics if data_type in (m.data_types or [])]

    return [MetricResponse.model_validate(m) for m in metrics]


# 库里没有可用指标时的兜底清单（首次启动、同步失败），按作用域分别给，
# 避免切到 training_data 后拿到的仍是 RAG 那五个对不上的分类
_FALLBACK_CATEGORIES = {
    "rag": ["retrieval", "generation", "quality", "performance", "custom"],
    "training_data": ["quality", "safety", "diversity", "completeness", "consistency"],
}

# 已知分类的展示顺序；清单本身由库里实际数据推导，这里只决定排序
_CATEGORY_PRIORITY = {
    "retrieval": 0,
    "generation": 1,
    "quality": 2,
    "performance": 3,
    "custom": 4,
    "safety": 5,
    "diversity": 6,
    "completeness": 7,
    "consistency": 8,
}


@router.get("/categories")
async def get_categories(scope: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    """获取指标分类列表

    分类必须按 scope 从库里真实数据推导：两套指标体系的分类集合并不相同
    （rag 是 retrieval/generation/...，training_data 是 quality/safety/diversity/...），
    返回固定清单会让另一套体系下的分类标签点不出任何数据。
    """
    query = (
        select(MetricDefinition.category)
        .where(
            MetricDefinition.is_active == True,
            MetricDefinition.is_public == True,
            MetricDefinition.category.isnot(None),
        )
        .distinct()
    )
    if scope:
        query = query.where(MetricDefinition.scope == scope)

    cats = [c for c in (await db.execute(query)).scalars().all() if c]
    if not cats:
        if scope:
            return _FALLBACK_CATEGORIES.get(scope, [])
        return sorted(set(sum(_FALLBACK_CATEGORIES.values(), [])))

    return sorted(cats, key=lambda c: (_CATEGORY_PRIORITY.get(c, 99), c))


@router.get("/eval-stages")
async def get_eval_stages(db: AsyncSession = Depends(get_db)):
    """获取评估阶段列表"""
    return ["process", "result"]


@router.get("/{metric_id}", response_model=MetricResponse)
async def get_metric(
    metric_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """查看指标详情"""
    result = await db.execute(
        select(MetricDefinition).where(MetricDefinition.id == metric_id)
    )
    metric = result.scalar_one_or_none()
    if not metric:
        raise HTTPException(status_code=404, detail="指标不存在")

    return MetricResponse.model_validate(metric)


@router.post("", response_model=MetricResponse)
async def create_metric(
    data: MetricCreate,
    db: AsyncSession = Depends(get_db)
):
    """创建自定义指标"""
    # 检查名称是否已存在
    result = await db.execute(
        select(MetricDefinition).where(MetricDefinition.name == data.name)
    )
    if result.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="指标名称已存在")

    metric = MetricDefinition(
        name=data.name,
        display_name=data.display_name,
        display_name_en=data.display_name_en,
        description=data.description,
        category=data.category,
        framework=data.framework,
        eval_stage=data.eval_stage,
        params_schema=data.params_schema,
        default_params=data.default_params,
        requires_llm=data.requires_llm,
        requires_embedding=data.requires_embedding,
        requires_ground_truth=data.requires_ground_truth,
        requires_contexts=data.requires_contexts,
        range_min=data.range_min,
        range_max=data.range_max,
        higher_is_better=data.higher_is_better,
        is_builtin=False,
        is_public=True
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)

    return MetricResponse.model_validate(metric)


@router.post("/{metric_id}/rate")
async def rate_metric(
    metric_id: UUID,
    rating: int,
    db: AsyncSession = Depends(get_db)
):
    """对指标评分（增量更新平均分与评分数）"""
    if rating < 1 or rating > 5:
        raise HTTPException(status_code=400, detail="评分必须在1-5之间")

    result = await db.execute(
        select(MetricDefinition).where(MetricDefinition.id == metric_id)
    )
    metric = result.scalar_one_or_none()
    if not metric:
        raise HTTPException(status_code=404, detail="指标不存在")

    count = (metric.rating_count or 0) + 1
    avg = ((metric.rating_avg or 0) * (count - 1) + rating) / count
    metric.rating_avg = round(avg, 4)
    metric.rating_count = count
    await db.commit()

    return {"message": "评分成功", "metric_id": str(metric_id), "rating": rating,
            "rating_avg": metric.rating_avg, "rating_count": metric.rating_count}