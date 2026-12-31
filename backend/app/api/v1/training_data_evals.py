# 训练数据评估 API 路由
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List, Optional, Dict, Any
from uuid import UUID
from datetime import datetime
from pydantic import BaseModel

from ...core.database import get_db
from ._common import get_or_404, start_task
from ...core.utc_datetime import UTCDatetime
from ...models import (
    TrainingDataEval,
    TrainingDataMetricConfig,
    TrainingDataEvalResult,
    TrainingQualityChecker,
    TrainingDataTemplate,
    Dataset,
    QARecord,
    MetricDefinition,
    Model
)
from ...services.training_data.engine import TRAINING_DATA_METRIC_REGISTRY

router = APIRouter()


# Pydantic Schemas
class MetricConfigCreate(BaseModel):
    metric_name: str
    metric_type: str
    params: Dict[str, Any] = {}
    weight: float = 1.0
    enabled: bool = True
    threshold: Optional[float] = None
    threshold_type: Optional[str] = None


class TrainingDataEvalCreate(BaseModel):
    name: str
    description: Optional[str] = None
    dataset_id: UUID
    data_type: str  # llm/embedding/reranker/reward_model/dpo/vlm/vla
    config: Dict[str, Any] = {}
    metrics: List[str]
    metric_configs: List[MetricConfigCreate] = []
    # 评估用模型（指标 requires_llm / requires_embedding 时必填），存入 config 供任务读取
    llm_model_id: Optional[UUID] = None
    embedding_model_id: Optional[UUID] = None


class TrainingDataEvalResponse(BaseModel):
    id: UUID
    name: str
    description: Optional[str]
    dataset_id: UUID
    data_type: str
    config: Dict[str, Any]
    metrics: List[str]
    status: str
    progress: int
    total_samples: int
    passed_samples: int
    failed_samples: int
    pass_rate: float
    summary: Optional[Dict[str, Any]]
    started_at: Optional[UTCDatetime] = None
    completed_at: Optional[UTCDatetime] = None
    created_at: Optional[UTCDatetime] = None

    class Config:
        from_attributes = True


@router.post("", response_model=TrainingDataEvalResponse)
async def create_training_data_eval(
    data: TrainingDataEvalCreate,
    db: AsyncSession = Depends(get_db)
):
    """创建训练数据评估任务"""
    # 检查数据集是否存在（get_or_404 不存在时直接抛 404）
    await get_or_404(db, Dataset, data.dataset_id, "数据集不存在")

    # 校验评估用模型
    if data.llm_model_id:
        m = (await db.execute(select(Model).where(Model.id == data.llm_model_id))).scalar_one_or_none()
        if not m or m.model_type != "llm":
            raise HTTPException(status_code=400, detail="评估用 LLM 模型不存在或类型错误")
    if data.embedding_model_id:
        m = (await db.execute(select(Model).where(Model.id == data.embedding_model_id))).scalar_one_or_none()
        if not m or m.model_type != "embedding":
            raise HTTPException(status_code=400, detail="评估用 Embedding 模型不存在或类型错误")

    # 合并 config：评估用模型ID写入 config 供异步任务读取
    config = dict(data.config or {})
    if data.llm_model_id:
        config.setdefault("llm_model_id", str(data.llm_model_id))
    if data.embedding_model_id:
        config.setdefault("embedding_model_id", str(data.embedding_model_id))

    # 根据所选指标生成指标配置（写入 metric_configs 表，任务执行时读取）
    # 指标定义统一来自指标市场：按 name 查出 metric_id 落到配置行上，
    # 阈值等字段以市场里的值为准，避免前端漏传导致配置缺字段
    selected_names = {c.metric_name for c in data.metric_configs} | set(data.metrics)
    market_rows = (
        (
            await db.execute(
                select(MetricDefinition).where(
                    MetricDefinition.scope == "training_data",
                    MetricDefinition.name.in_(selected_names),
                )
            )
        )
        .scalars()
        .all()
    ) if selected_names else []
    market_by_name = {row.name: row for row in market_rows}

    def _resolve(name: str) -> Optional[Dict[str, Any]]:
        """把一个指标名解析成可落库的配置行；市场里查不到则返回 None"""
        metric_cls = TRAINING_DATA_METRIC_REGISTRY.get(name)
        if metric_cls is None or data.data_type not in metric_cls.data_types:
            return None
        row = market_by_name.get(name)
        return {
            "metric_id": str(row.id) if row else None,
            "metric_name": name,
            "metric_type": metric_cls.category,
            "params": {},
            "weight": 1.0,
            "enabled": True,
            "threshold": metric_cls.default_threshold,
            "threshold_type": metric_cls.threshold_type,
        }

    metric_config_rows: List[Dict[str, Any]] = []
    seen_names = set()
    for config_item in data.metric_configs:
        base = _resolve(config_item.metric_name)
        if base is None:
            # 市场/注册表里没有、或不适用于该 data_type 的指标，跳过而不是写脏数据
            continue
        seen_names.add(config_item.metric_name)
        metric_config_rows.append({
            **base,
            "params": config_item.params or {},
            "weight": config_item.weight,
            "enabled": config_item.enabled,
            "threshold": config_item.threshold if config_item.threshold is not None else base["threshold"],
            "threshold_type": config_item.threshold_type or base["threshold_type"],
        })

    # 未传 metric_configs 时按 metrics 列表补默认配置
    for name in data.metrics:
        if name in seen_names:
            continue
        base = _resolve(name)
        if base:
            seen_names.add(name)
            metric_config_rows.append(base)

    evaluation = TrainingDataEval(
        name=data.name,
        description=data.description,
        dataset_id=data.dataset_id,
        data_type=data.data_type,
        config=config,
        metrics=data.metrics,
        status="pending",
        progress=0
    )
    db.add(evaluation)
    await db.commit()
    await db.refresh(evaluation)

    # 创建指标配置
    for config_item in metric_config_rows:
        metric_config = TrainingDataMetricConfig(
            eval_id=evaluation.id,
            metric_id=config_item.get("metric_id"),
            metric_name=config_item["metric_name"],
            metric_type=config_item.get("metric_type") or "quality",
            params=config_item.get("params") or {},
            weight=config_item.get("weight", 1.0),
            enabled=config_item.get("enabled", True),
            threshold=config_item.get("threshold"),
            threshold_type=config_item.get("threshold_type")
        )
        db.add(metric_config)

    await db.commit()
    await db.refresh(evaluation)
    return evaluation


@router.get("", response_model=List[TrainingDataEvalResponse])
async def list_training_data_evals(
    status: Optional[str] = None,
    dataset_id: Optional[UUID] = None,
    data_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取训练数据评估任务列表"""
    query = select(TrainingDataEval)
    if status:
        query = query.where(TrainingDataEval.status == status)
    if dataset_id:
        query = query.where(TrainingDataEval.dataset_id == dataset_id)
    if data_type:
        query = query.where(TrainingDataEval.data_type == data_type)
    result = await db.execute(query.order_by(TrainingDataEval.created_at.desc()))
    return result.scalars().all()


@router.get("/metrics/available")
async def get_available_metrics(
    data_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """获取可用的训练数据评估指标

    数据源改为指标市场（metric_definitions 表），与普通评估共用一套指标定义；
    保留本端点是为了兼容既有前端调用，返回体沿用 {"metrics": [...]} 结构。
    仍在注册表里、且适用于该 data_type 的指标才返回——市场里可能有已下架
    或用户自建但无对应实现的行，那些不该出现在可选列表里。
    """
    query = select(MetricDefinition).where(
        MetricDefinition.scope == "training_data",
        MetricDefinition.is_active == True,
        MetricDefinition.is_public == True,
    ).order_by(MetricDefinition.sort_order, MetricDefinition.usage_count.desc())

    rows = list((await db.execute(query)).scalars().all())

    metrics = []
    for row in rows:
        if data_type and data_type not in (row.data_types or []):
            continue
        if row.name not in TRAINING_DATA_METRIC_REGISTRY:
            continue
        metrics.append({
            "id": str(row.id),
            "name": row.name,
            "display_name": row.display_name,
            "description": row.description,
            "category": row.category,
            "data_types": row.data_types or [],
            "requires_llm": row.requires_llm,
            "requires_embedding": row.requires_embedding,
            "requires_ground_truth": row.requires_ground_truth,
            "range_min": row.range_min,
            "range_max": row.range_max,
            "higher_is_better": row.higher_is_better,
            "default_threshold": row.default_threshold,
            "threshold_type": row.threshold_type,
        })
    return {"metrics": metrics}


@router.get("/templates")
async def get_training_data_templates(
    data_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取训练数据评估模板"""
    query = select(TrainingDataTemplate).where(TrainingDataTemplate.is_enabled == True)
    if data_type:
        query = query.where(TrainingDataTemplate.data_type == data_type)
    result = await db.execute(query.order_by(TrainingDataTemplate.sort_order))
    templates = result.scalars().all()
    return {
        "templates": [
            {
                "id": str(t.id),
                "name": t.name,
                "display_name": t.display_name,
                "data_type": t.data_type,
                "description": t.description,
                "metric_configs": t.metric_configs,
                "default_thresholds": t.default_thresholds,
                "is_builtin": t.is_builtin,
            }
            for t in templates
        ]
    }


@router.get("/quality-rules")
async def get_quality_rules(
    data_type: Optional[str] = None,
    rule_type: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取质量检查规则"""
    query = select(TrainingQualityChecker).where(TrainingQualityChecker.is_enabled == True)
    if data_type:
        query = query.where(TrainingQualityChecker.data_types.contains([data_type]))
    if rule_type:
        query = query.where(TrainingQualityChecker.rule_type == rule_type)
    result = await db.execute(query)
    rules = result.scalars().all()
    return {
        "rules": [
            {
                "id": str(r.id),
                "name": r.name,
                "description": r.description,
                "data_types": r.data_types,
                "rule_type": r.rule_type,
                "config": r.config,
                "threshold_min": r.threshold_min,
                "threshold_max": r.threshold_max,
                "severity": r.severity,
                "auto_fixable": r.auto_fixable,
                "is_builtin": r.is_builtin,
            }
            for r in rules
        ]
    }


@router.get("/{eval_id}", response_model=TrainingDataEvalResponse)
async def get_training_data_eval(
    eval_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取训练数据评估任务详情"""
    evaluation = await get_or_404(db, TrainingDataEval, eval_id, "评估任务不存在")
    return evaluation


@router.delete("/{eval_id}")
async def delete_training_data_eval(
    eval_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """删除训练数据评估任务"""
    evaluation = await get_or_404(db, TrainingDataEval, eval_id, "评估任务不存在")

    await db.delete(evaluation)
    await db.commit()
    return {"message": "删除成功"}


@router.post("/{eval_id}/run")
async def run_training_data_eval(
    eval_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """执行训练数据评估任务"""
    evaluation = await get_or_404(db, TrainingDataEval, eval_id, "评估任务不存在")

    if evaluation.status == "running":
        raise HTTPException(status_code=400, detail="评估任务正在执行中")

    evaluation.started_at = datetime.utcnow()

    # 置运行中并派发；broker 不可达时状态自动回滚
    from ...tasks.training_data_eval_tasks import training_data_eval_task
    task = await start_task(db, evaluation, lambda: training_data_eval_task.delay(str(eval_id)))

    return {
        "message": "评估任务已启动",
        "eval_id": str(eval_id),
        "task_id": task.id
    }


@router.get("/{eval_id}/status")
async def get_training_data_eval_status(
    eval_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取训练数据评估任务状态"""
    evaluation = await get_or_404(db, TrainingDataEval, eval_id, "评估任务不存在")

    return {
        "eval_id": str(eval_id),
        "status": evaluation.status,
        "progress": evaluation.progress,
        "total_samples": evaluation.total_samples,
        "passed_samples": evaluation.passed_samples,
        "failed_samples": evaluation.failed_samples,
        "pass_rate": evaluation.pass_rate,
        "error": evaluation.error
    }


@router.get("/{eval_id}/results")
async def get_training_data_eval_results(
    eval_id: UUID,
    status: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=200),
    db: AsyncSession = Depends(get_db)
):
    """获取训练数据评估结果"""
    evaluation = await get_or_404(db, TrainingDataEval, eval_id, "评估任务不存在")

    # 构建查询
    query = select(TrainingDataEvalResult, QARecord).join(
        QARecord, TrainingDataEvalResult.qa_record_id == QARecord.id
    ).where(TrainingDataEvalResult.eval_id == eval_id)

    if status:
        query = query.where(TrainingDataEvalResult.status == status)

    total = ((await db.execute(select(func.count(TrainingDataEvalResult.id)).where(
        TrainingDataEvalResult.eval_id == eval_id,
        *([TrainingDataEvalResult.status == status] if status else [])
    ))).scalar()) or 0

    # 分页查询（稳定排序，防翻页重复/漏行）
    results = await db.execute(query.order_by(TrainingDataEvalResult.id).offset(skip).limit(limit))

    return {
        "eval_id": str(eval_id),
        "summary": evaluation.summary,
        "total": total,
        "results": [
            {
                "id": str(er.id),
                "qa_record_id": str(er.qa_record_id),
                "question": qr.question,
                "answer": qr.answer,
                "ground_truth": qr.ground_truth,
                "scores": er.scores,
                "details": er.details,
                "quality_tags": er.quality_tags,
                "issues": er.issues,
                "suggestions": er.suggestions,
                "status": er.status,
                "overall_score": er.overall_score,
                "created_at": er.created_at.isoformat() if er.created_at else None,
            }
            for er, qr in results.all()
        ]
    }



@router.get("/{eval_id}/export")
async def export_training_data_eval_report(
    eval_id: UUID,
    format: str = "json",
    db: AsyncSession = Depends(get_db)
):
    """导出训练数据评估报告"""
    evaluation = await get_or_404(db, TrainingDataEval, eval_id, "评估任务不存在")

    # 获取评估结果
    results = await db.execute(
        select(TrainingDataEvalResult, QARecord).join(
            QARecord, TrainingDataEvalResult.qa_record_id == QARecord.id
        ).where(TrainingDataEvalResult.eval_id == eval_id)
    )

    report = {
        "eval_id": str(eval_id),
        "name": evaluation.name,
        "data_type": evaluation.data_type,
        "summary": evaluation.summary,
        "total_samples": evaluation.total_samples,
        "passed_samples": evaluation.passed_samples,
        "failed_samples": evaluation.failed_samples,
        "pass_rate": evaluation.pass_rate,
        "quality_distribution": evaluation.quality_distribution,
        "details": [
            {
                "question": qr.question,
                "answer": qr.answer,
                "scores": er.scores,
                "status": er.status,
                "quality_tags": er.quality_tags,
                "issues": er.issues,
                "suggestions": er.suggestions,
            }
            for er, qr in results.all()
        ]
    }

    if format == "json":
        return report
    elif format == "csv":
        import csv
        import io

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["question", "answer", "status", "overall_tags", "issues", "suggestions"])
        for d in report["details"]:
            writer.writerow([
                d["question"],
                d["answer"] or "",
                d["status"],
                ",".join(d["quality_tags"] or []),
                "; ".join(d["issues"] or []),
                "; ".join(d["suggestions"] or []),
            ])
        buf.seek(0)
        filename = f"training_eval_{eval_id}.csv"
        # utf-8-sig（带 BOM）：Excel 打开无 BOM 的 UTF-8 CSV 会按 GBK 解码导致中文乱码
        return StreamingResponse(
            iter([buf.getvalue().encode("utf-8-sig")]),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    else:
        raise HTTPException(status_code=400, detail="不支持的导出格式")
