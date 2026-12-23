# 数据集管理路由
import logging
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from typing import List, Optional, Dict, Any
from uuid import UUID
from pydantic import BaseModel, Field
import io
import csv
import json

from ...core.database import get_db
from ...core.utc_datetime import UTCDatetime
from ...models import Dataset, QARecord, Model, TrainingDataRecord
from ...models.document import Document, Chunk
from ...services.documents import (
    extract_text_from_upload,
    create_document as create_doc_record,
    refresh_dataset_stats,
)
from ...services.training_data.normalize import normalize_record
from ._common import get_or_404, validate_upload_size, commit_delete

router = APIRouter()

logger = logging.getLogger(__name__)

# 训练数据样本落库上限：超大文件只保留前 N 条参与画像统计，避免单次导入打爆库
MAX_TRAINING_RECORDS = 50000


async def _ensure_doc_in_dataset(db: AsyncSession, dataset_id: UUID, doc_id: UUID) -> Document:
    """校验文档归属数据集：路径以 dataset 为边界，越界读取按 404 处理（不泄露资源是否存在）"""
    document = await get_or_404(db, Document, doc_id, "文档不存在")
    if document.dataset_id != dataset_id:
        raise HTTPException(status_code=404, detail="文档不存在")
    return document


async def _ensure_chunk_in_dataset(db: AsyncSession, dataset_id: UUID, chunk_id: UUID) -> Chunk:
    """校验分片归属数据集（分片本身无 dataset_id，经由其文档归属）"""
    result = await db.execute(
        select(Chunk).join(Document, Chunk.doc_id == Document.id).where(
            Chunk.id == chunk_id,
            Document.dataset_id == dataset_id,
        )
    )
    chunk = result.scalar_one_or_none()
    if not chunk:
        raise HTTPException(status_code=404, detail="分片不存在")
    return chunk


# Pydantic Schemas
class DatasetCreate(BaseModel):
    name: str = Field(..., max_length=200)
    description: Optional[str] = None
    source_type: Optional[str] = None
    source_url: Optional[str] = None


class DatasetResponse(BaseModel):
    id: UUID
    name: str = Field(..., max_length=200)
    description: Optional[str]
    source_type: Optional[str]
    record_count: int
    has_ground_truth: bool
    has_contexts: bool
    status: str
    created_at: Optional[UTCDatetime] = None

    class Config:
        from_attributes = True


class QARecordCreate(BaseModel):
    question: str
    answer: Optional[str] = None
    ground_truth: Optional[str] = None
    contexts: Optional[List[str]] = None
    question_type: Optional[str] = None
    difficulty: Optional[str] = None
    metadata: dict = {}
    # 检索指标 ground truth：目标 chunk ID 列表。
    # 用 str 而不是 UUID——开源基准（StratRAG / CRAG / MultiHop）的 gold 标注是
    # 自定义 key（如 "mh_0001:p0076"），UUID 会把它们全丢掉，recall/mrr 就无从算起。
    target_chunk_ids: Optional[List[str]] = None
    # 训练数据评估专属字段（reranker/dpo/vlm 等指标所需），随 qa_metadata 存储：
    # positive_doc/negative_doc/label/doc_content/is_hard_negative,
    # chosen/rejected/preference_score/confidence,
    # image_description/action
    metric_fields: Optional[Dict[str, Any]] = None


class QARecordResponse(BaseModel):
    id: UUID
    question: str
    answer: Optional[str]
    ground_truth: Optional[str]
    contexts: Optional[List[str]] = None
    question_type: Optional[str]
    difficulty: Optional[str]
    target_chunk_ids: Optional[List[str]] = None  # 检索指标 ground truth（基准数据集导入）

    class Config:
        from_attributes = True

    @classmethod
    def from_orm_with_contexts(cls, qa_record: QARecord):
        """从 ORM 模型创建响应，提取 contexts"""
        data = {
            "id": qa_record.id,
            "question": qa_record.question,
            "answer": qa_record.answer,
            "ground_truth": qa_record.ground_truth,
            "question_type": qa_record.question_type,
            "difficulty": qa_record.difficulty,
            "target_chunk_ids": qa_record.target_chunk_ids or [],
        }
        # 从 snapshot 中提取 contexts
        if qa_record.snapshot and "contexts" in qa_record.snapshot:
            data["contexts"] = qa_record.snapshot["contexts"]
        return cls(**data)


class GenerateRequest(BaseModel):
    """生成测试数据请求"""
    # 文档源配置
    sources: List[Dict[str, Any]] = []

    # 生成参数
    test_size: int = 10
    distributions: Dict[str, float] = {"simple": 0.5, "reasoning": 0.3, "multi_context": 0.2}

    # 模型配置
    llm_model_id: UUID
    embedding_model_id: UUID


class GenerateResponse(BaseModel):
    """生成任务响应"""
    task_id: str
    dataset_id: UUID
    status: str
    message: str


@router.post("", response_model=DatasetResponse)
async def create_dataset(
    data: DatasetCreate,
    db: AsyncSession = Depends(get_db)
):
    """创建数据集"""
    dataset = Dataset(
        name=data.name,
        description=data.description,
        source_type=data.source_type,
        source_url=data.source_url
    )
    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)
    return dataset


@router.get("", response_model=List[DatasetResponse])
async def list_datasets(
    status: Optional[str] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取数据集列表"""
    query = select(Dataset)
    if status:
        query = query.where(Dataset.status == status)
    result = await db.execute(query)
    return result.scalars().all()


# 注意路由顺序：/builtin 必须注册在 /{dataset_id} 之前，
# 否则 "builtin" 会先被 /{dataset_id} 吃掉，UUID 解析直接 422
@router.get("/builtin")
async def list_builtin_benchmarks_route(db: AsyncSession = Depends(get_db)):
    """内置基准评测集列表（注册表 + 入库状态 + 质量报告）"""
    from ...services.builtin_benchmarks import list_builtin_benchmarks
    return {"items": await list_builtin_benchmarks(db)}


@router.post("/builtin/{benchmark_id}/provision")
async def provision_builtin_benchmark_route(
    benchmark_id: str,
    db: AsyncSession = Depends(get_db)
):
    """把内置基准评测集入库（幂等）：不存在则创建，内容变更且未被引用则升版重建"""
    from ...services.builtin_benchmarks import provision_builtin_benchmark, get_benchmark_meta
    try:
        get_benchmark_meta(benchmark_id)
    except ValueError:
        # 不透传异常消息：注册表查无此 id 本身就是完整的错误说明
        raise HTTPException(status_code=404, detail=f"未知的内置基准: {benchmark_id}")
    try:
        result = await provision_builtin_benchmark(db, benchmark_id)
    except ValueError as e:
        # 基准文件校验失败（坏行/缺层/重复）是数据问题，返回 400 让前端能展示
        raise HTTPException(status_code=400, detail=f"内置基准校验失败: {e}")
    dataset = result.pop("dataset")
    result["dataset"] = {
        "id": str(dataset.id),
        "name": dataset.name,
        "record_count": dataset.record_count,
        "status": dataset.status,
    }
    return result


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取数据集详情"""
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")
    return dataset


@router.delete("/{dataset_id}")
async def delete_dataset(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """删除数据集"""
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    await db.delete(dataset)
    await commit_delete(db, "数据集已被评估任务或调用批次引用，无法删除")
    return {"message": "删除成功"}


class QARecordListResponse(BaseModel):
    """QA记录列表响应（分页）"""
    items: List[QARecordResponse]
    total: int


@router.get("/{dataset_id}/qa-records", response_model=QARecordListResponse)
async def list_qa_records(
    dataset_id: UUID,
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=200),
    db: AsyncSession = Depends(get_db)
):
    """获取数据集的QA记录（分页）"""
    # 计算偏移量
    skip = (page - 1) * size

    # 查询总数
    total_result = await db.execute(
        select(func.count(QARecord.id)).where(QARecord.dataset_id == dataset_id)
    )
    total = total_result.scalar() or 0

    # 查询记录（必须稳定排序：无 order_by 时 PG 不保证行序，翻页会重复/漏行）
    result = await db.execute(
        select(QARecord)
        .where(QARecord.dataset_id == dataset_id)
        .order_by(QARecord.created_at, QARecord.id)
        .offset(skip)
        .limit(size)
    )
    records = result.scalars().all()

    # 使用 from_orm_with_contexts 转换每个记录
    items = [QARecordResponse.from_orm_with_contexts(record) for record in records]

    return QARecordListResponse(items=items, total=total)


@router.get("/{dataset_id}/debug")
async def debug_dataset(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """调试接口：检查数据集和QA记录状态"""
    # 查询数据集
    dataset = (await db.execute(select(Dataset).where(Dataset.id == dataset_id))).scalar_one_or_none()

    if not dataset:
        raise HTTPException(status_code=404, detail="数据集不存在")

    # 查询所有QA记录（不分页）
    all_records_result = await db.execute(
        select(QARecord).where(QARecord.dataset_id == dataset_id)
    )
    all_records = all_records_result.scalars().all()

    # 统计
    total_count = len(all_records)
    with_ground_truth = sum(1 for r in all_records if r.ground_truth)
    with_contexts = sum(1 for r in all_records if r.snapshot and "contexts" in r.snapshot)

    return {
        "dataset": {
            "id": str(dataset.id),
            "name": dataset.name,
            "record_count": dataset.record_count,
            "has_ground_truth": dataset.has_ground_truth,
            "has_contexts": dataset.has_contexts,
            "status": dataset.status,
        },
        "qa_records": {
            "total": total_count,
            "with_ground_truth": with_ground_truth,
            "with_contexts": with_contexts,
            "sample": [
                {
                    "id": str(r.id),
                    "question": r.question[:50] + "..." if len(r.question) > 50 else r.question,
                    "has_ground_truth": bool(r.ground_truth),
                    "has_contexts": bool(r.snapshot and "contexts" in r.snapshot),
                }
                for r in all_records[:3]
            ] if all_records else []
        }
    }


@router.post("/{dataset_id}/records", response_model=QARecordResponse)
async def create_qa_record(
    dataset_id: UUID,
    data: QARecordCreate,
    db: AsyncSession = Depends(get_db)
):
    """添加QA记录"""
    # 检查数据集是否存在（get_or_404 不存在时直接抛 404）
    await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    qa_record = QARecord(
        dataset_id=dataset_id,
        question=data.question,
        answer=data.answer,
        ground_truth=data.ground_truth,
        question_type=data.question_type,
        difficulty=data.difficulty,
        target_chunk_ids=data.target_chunk_ids or [],
        qa_metadata={**data.metadata, **(data.metric_fields or {})}
    )

    # 处理 contexts，存储到 snapshot 字段
    if data.contexts:
        qa_record.snapshot = {"contexts": data.contexts}

    # 必须先 add 再统计：record_count 按表内实际行数重算，
    # 未 add 就统计会把这条新记录漏掉
    db.add(qa_record)

    # 更新数据集统计
    await refresh_dataset_stats(
        db, dataset_id,
        mark_ground_truth=bool(data.ground_truth),
        mark_contexts=bool(data.contexts or data.target_chunk_ids),
    )

    await db.commit()
    await db.refresh(qa_record)

    return QARecordResponse.from_orm_with_contexts(qa_record)


@router.delete("/{dataset_id}/qa-records/{record_id}")
async def delete_qa_record(
    dataset_id: UUID,
    record_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """删除单条QA记录"""
    # 查询记录
    result = await db.execute(
        select(QARecord).where(
            QARecord.id == record_id,
            QARecord.dataset_id == dataset_id
        )
    )
    qa_record = result.scalar_one_or_none()

    if not qa_record:
        raise HTTPException(status_code=404, detail="QA记录不存在")

    # 删除记录
    await db.delete(qa_record)

    # 更新数据集统计
    await refresh_dataset_stats(db, dataset_id)

    await commit_delete(db, "该 QA 记录已被评估结果或调用结果引用，无法删除")

    return {"message": "删除成功", "record_id": str(record_id)}


@router.post("/{dataset_id}/qa-records/batch-delete")
async def batch_delete_qa_records(
    dataset_id: UUID,
    record_ids: List[UUID],
    db: AsyncSession = Depends(get_db)
):
    """批量删除QA记录"""
    if not record_ids:
        raise HTTPException(status_code=400, detail="请提供要删除的记录ID")

    # 查询并删除记录
    result = await db.execute(
        select(QARecord).where(
            QARecord.id.in_(record_ids),
            QARecord.dataset_id == dataset_id
        )
    )
    records = result.scalars().all()

    if not records:
        raise HTTPException(status_code=404, detail="未找到要删除的记录")

    deleted_count = len(records)
    for record in records:
        await db.delete(record)

    # 更新数据集统计（仅在实际删除成功时生效，见 commit_delete 失败即回滚）
    await refresh_dataset_stats(db, dataset_id)

    await commit_delete(db, "部分 QA 记录已被评估结果或调用结果引用，无法删除")

    return {
        "message": "批量删除成功",
        "deleted_count": deleted_count,
        "dataset_id": str(dataset_id)
    }


class TargetBackfillRequest(BaseModel):
    """按题目补齐检索 gold

    基准数据集最常见的两种坏法：导入时没认出 gold 字段（整库 target_chunk_ids 为空，
    recall/mrr 全部报"缺少目标 chunk ID 列表"），或者 gold 存的是页码、没跟被测系统
    返回的 chunk id 对齐。原先唯一的补救办法是重建数据集，可历史调用批次与评估结果
    都挂在旧 dataset_id 上，重建等于把它们全作废，跨系统的对比也断了。
    """

    records: List[Dict[str, Any]] = Field(default_factory=list, description="[{question, target_chunk_ids}]")
    overwrite: bool = Field(False, description="默认只补空，不改动已有 gold")
    dry_run: bool = Field(False, description="先看看会补多少条，不写库")


def _norm_question(text: Optional[str]) -> str:
    """题目归一化：开源基准的 question 常见首尾空格与换行差异，逐字匹配会漏"""
    return " ".join((text or "").split()).casefold()


def _targets_of(record: Dict[str, Any]) -> List[str]:
    """取 gold，字段别名与导入保持一致；字符串形态（"['11','12']"）也认"""
    for key in ("target_chunk_ids", "gold_chunk_ids", "positive_chunk_ids", "positive_ids"):
        value = record.get(key)
        if value in (None, "", []):
            continue
        if isinstance(value, str):
            try:
                value = json.loads(value.replace("'", '"'))
            except Exception:
                value = [value]
        if not isinstance(value, list):
            value = [value]
        return [str(v) for v in value if v not in (None, "")]
    return []


@router.post("/{dataset_id}/qa-records/backfill-targets")
async def backfill_qa_targets(
    dataset_id: UUID,
    data: TargetBackfillRequest,
    db: AsyncSession = Depends(get_db)
):
    """按题目回填 target_chunk_ids（检索指标的 ground truth）

    只做"补/换 gold"这一件事：不新增记录、不动答案与上下文，因此历史调用批次
    和已完成的评估都还在同一批题目上，重跑评估即可拿到修好的检索指标。
    """
    await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    # 文件里同一道题给了不同 gold → 无法判断该用哪一份，整题跳过并计数
    wanted: Dict[str, List[str]] = {}
    ambiguous: List[str] = []
    invalid = 0
    for record in data.records:
        key = _norm_question(record.get("question") or record.get("query"))
        targets = _targets_of(record)
        if not key or not targets:
            invalid += 1
            continue
        previous = wanted.get(key)
        if previous is not None and previous != targets:
            ambiguous.append(str(record.get("question"))[:80])
            del wanted[key]
            continue
        wanted.setdefault(key, targets)

    rows = (await db.execute(
        select(QARecord).where(QARecord.dataset_id == dataset_id)
    )).scalars().all()

    by_question: Dict[str, List[QARecord]] = {}
    for row in rows:
        by_question.setdefault(_norm_question(row.question), []).append(row)

    matched = filled = kept_existing = 0
    not_in_dataset = [q for q in wanted if q not in by_question]
    samples: List[str] = []
    for key, targets in wanted.items():
        for row in by_question.get(key, []):
            matched += 1
            current = row.target_chunk_ids or []
            if current and not data.overwrite:
                kept_existing += 1
                continue
            if not data.dry_run:
                row.target_chunk_ids = targets
            filled += 1
            if len(samples) < 3:
                samples.append(f"{str(row.question)[:40]} → {targets[:3]}")

    if filled and not data.dry_run:
        # 有了 gold 才谈得上检索指标，数据集标记同步置位，否则列表页仍显示"无参考"
        await refresh_dataset_stats(db, dataset_id, mark_contexts=True)
        await db.commit()

    return {
        "message": (
            "预演完成（dry_run，未写库）" if data.dry_run
            else f"已补齐 {filled} 条检索 gold"
        ),
        "dataset_id": str(dataset_id),
        "dry_run": data.dry_run,
        "payload_total": len(data.records),
        "payload_invalid": invalid,
        "payload_ambiguous": len(ambiguous),
        "matched": matched,
        "filled": filled,
        "kept_existing": kept_existing,
        "not_in_dataset": len(not_in_dataset),
        "not_in_dataset_samples": not_in_dataset[:5],
        "examples": samples,
    }


@router.post("/{dataset_id}/memory-seed")
async def set_dataset_memory_seed(
    dataset_id: UUID,
    payload: Dict[str, Any],
    db: AsyncSession = Depends(get_db),
):
    """保存数据集级记忆种子（供 jq_memory 适配器在调用批次开始前灌入记忆）。

    body: {"scope": "project:locomo-conv-0", "items": [{"content": "...", "source_event": "D1:1", ...}]}
    同一份种子被数据集下所有题目共享（如 LoCoMo 的一段对话）。
    """
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")
    items = payload.get("items")
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=400, detail="items 必须是非空数组")
    scope = payload.get("scope") or payload.get("memory_scope")
    meta = dict(dataset.dataset_metadata or {})
    meta["memory_seed"] = {"scope": scope, "items": items} if scope else items
    if scope:
        meta["memory_scope"] = scope
    # 种子变了：清掉已灌入标记，下次批次会重新写入
    meta.pop("memory_seed_ingested", None)
    dataset.dataset_metadata = meta
    await db.commit()
    return {
        "dataset_id": str(dataset_id),
        "scope": scope,
        "count": len(items),
        "message": "记忆种子已保存",
    }


@router.get("/{dataset_id}/memory-seed")
async def get_dataset_memory_seed(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """查看数据集级记忆种子摘要（不返回完整 items，避免响应过大）"""
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")
    meta = dataset.dataset_metadata or {}
    seed = meta.get("memory_seed")
    items: List[Any] = []
    scope = meta.get("memory_scope")
    if isinstance(seed, list):
        items = seed
    elif isinstance(seed, dict):
        items = seed.get("items") or []
        scope = seed.get("scope") or scope
    return {
        "dataset_id": str(dataset_id),
        "scope": scope,
        "count": len(items),
        "ingested": meta.get("memory_seed_ingested") or {},
    }


@router.post("/{dataset_id}/import")
async def import_data(
    dataset_id: UUID,
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    db: AsyncSession = Depends(get_db)
):
    """导入数据文件（JSON/JSONL/CSV）

    支持 JSON、JSONL、CSV 格式文件导入 QA 数据。
    默认同步处理，直接返回导入结果。
    """
    # 检查数据集是否存在
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")
    validate_upload_size(file)

    # 读取文件内容
    file_content = await file.read()

    # 确定文件类型（filename 可能为空，直接 split 会 AttributeError → 500）
    file_ext = file.filename.rsplit(".", 1)[-1].lower() if file.filename and "." in file.filename else ""
    if file_ext not in ["json", "jsonl", "csv"]:
        raise HTTPException(status_code=400, detail="不支持文件类型，仅支持 JSON、JSONL、CSV")

    # 同步处理导入
    records = []

    # 解析文件（格式错误转 400，不能让 JSONDecodeError/UnicodeDecodeError 冒成 500）
    try:
        if file_ext == "json":
            data = json.loads(file_content.decode("utf-8"))
            if isinstance(data, list):
                records = data
            elif isinstance(data, dict) and "test_cases" in data:
                records = data["test_cases"]

        elif file_ext == "jsonl":
            lines = file_content.decode("utf-8").strip().split("\n")
            records = [json.loads(line) for line in lines if line]

        elif file_ext == "csv":
            # 使用 utf-8-sig 解码，自动处理 BOM
            content = file_content.decode('utf-8-sig')
            logger.info(f"CSV文件内容（前200字符）: {content[:200]}")

            reader = csv.DictReader(io.StringIO(content))

            # 打印CSV字段名
            logger.info(f"CSV字段名: {reader.fieldnames}")

            records = []
            for row in reader:
                # 打印每行数据的完整内容
                logger.info(f"CSV行数据: {row}")
                records.append(row)

            logger.info(f"CSV解析完成，共 {len(records)} 条记录")
    except (json.JSONDecodeError, UnicodeDecodeError, csv.Error) as e:
        raise HTTPException(status_code=400, detail=f"文件解析失败，请检查格式：{e}")

    # 调试日志（模块级 logger 已定义，此处不可再赋值——会把 logger 变成
    # 局部变量，使上面 CSV 分支的 logger.info 触发 UnboundLocalError）
    logger.info(f"导入文件解析结果: file_type={file_ext}, total_records={len(records)}")
    if records:
        logger.info(f"第一条记录完整内容: {records[0]}")
        logger.info(f"第一条记录字段名: {list(records[0].keys())}")
        logger.info(f"第一条记录question字段值: '{records[0].get('question', '')}'")

    # 保存到数据库
    saved_count = 0
    training_saved = 0
    training_truncated = 0

    # 兼容开源基准数据集（StratRAG / CRAG 等）：字段别名 + 未知字段保留
    # - question: question|query
    # - answer: answer|answers|gold_answer
    # - ground_truth: ground_truth（CRAG 无 ground_truth 时回退 answer）
    # - contexts: contexts|gold_contexts
    # - target_chunk_ids: target_chunk_ids|gold_chunk_ids|positive_chunk_ids|positive_ids（检索解耦评测）
    # - question_type: question_type|composition_type|question_category
    # - difficulty: difficulty|level
    KNOWN_KEYS = {
        "question", "query", "answer", "answers", "gold_answer",
        "ground_truth", "contexts", "gold_contexts",
        "question_type", "composition_type", "question_category",
        "difficulty", "level",
        "target_chunk_ids", "gold_chunk_ids", "positive_chunk_ids", "positive_ids",
        "metadata", "qa_metadata",
        # 记忆评测（jq-memory）：每题可带独立 scope 与记忆种子（如 LongMemEval 的 haystack）
        "memory_seed", "memory_scope",
    }

    def _first(record: dict, *keys):
        """按优先级取第一个非空字段值"""
        for k in keys:
            v = record.get(k)
            if v not in (None, "", []):
                return v
        return None

    for record in records:
        # 打印即将保存的每条记录
        question_value = _first(record, "question", "query") or ""
        logger.info(f"准备保存记录 - question值: '{question_value}'")

        # 处理 contexts（CSV 中可能是 JSON 字符串；支持 gold_contexts 别名）
        contexts = _first(record, "contexts", "gold_contexts")
        if contexts:
            if isinstance(contexts, str):
                try:
                    contexts = json.loads(contexts)
                except Exception:
                    contexts = [contexts]
            elif not isinstance(contexts, list):
                contexts = [contexts]

        # 处理 metadata（CSV 中可能是 JSON 字符串）
        metadata = record.get("metadata") or record.get("qa_metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except Exception:
                metadata = {}

        # 目标chunk ID（检索指标 ground truth，如 StratRAG 的 gold_chunk_ids）。
        # 原样按字符串保留：基准数据集的 gold key 五花八门（UUID、"doc:p0076"、
        # "chunk_12"），只做类型校验不做 UUID 解析，否则非 UUID 的标注会被静默丢弃，
        # 导入看着成功、检索指标却全部报「缺少目标chunk ID列表」。
        # 与回填接口共用 _targets_of：两处各写一遍别名表，早晚会出现"导入认得、
        # 回填不认得"（或反过来）的口径分裂。
        target_chunk_ids = _targets_of(record)

        # 答案别名（answers 为列表时拼接）
        answer_value = _first(record, "answer", "gold_answer")
        if isinstance(answer_value, list):
            answer_value = "\n".join(str(a) for a in answer_value)

        # ground_truth 回退：CRAG 等基准只有 answer/gold_answer 字段
        ground_truth_value = record.get("ground_truth") or answer_value

        # 未识别的字段全部保留到 qa_metadata.extra，保证任意基准数据集格式可回读
        extras = {k: v for k, v in record.items() if k not in KNOWN_KEYS}

        qa_metadata = dict(metadata or {})
        # 记忆评测：memory_seed / memory_scope 是题级一等字段，必须进 qa_metadata，
        # 否则 KNOWN_KEYS 把它们挡在 extras 外，导入后种子直接丢失
        for mem_key in ("memory_seed", "memory_scope"):
            if record.get(mem_key) not in (None, "", []):
                qa_metadata[mem_key] = record[mem_key]
        if extras:
            qa_metadata["extra"] = extras

        qa_record = QARecord(
            dataset_id=dataset_id,
            question=question_value,
            answer=answer_value,
            ground_truth=ground_truth_value,
            question_type=_first(record, "question_type", "composition_type", "question_category") or "simple",
            difficulty=_first(record, "difficulty", "level"),
            target_chunk_ids=target_chunk_ids,
            qa_metadata=qa_metadata,
        )

        # 存储 contexts 到 snapshot
        if contexts:
            qa_record.snapshot = {"contexts": contexts}

        db.add(qa_record)
        saved_count += 1

        # 同步落训练数据样本：训练数据画像/分类读的是这张表，
        # 原始字段完整保留在 payload 里，归一化列供画像直接聚合
        if training_saved < MAX_TRAINING_RECORDS:
            db.add(TrainingDataRecord(
                dataset_id=dataset_id,
                **normalize_record(record, seq=training_saved),
            ))
            training_saved += 1
        else:
            training_truncated += 1

    logger.info(f"成功添加 {saved_count} 条QA记录到数据库")

    # 更新统计
    await refresh_dataset_stats(
        db, dataset_id,
        # 与保存逻辑同源：存储时 ground_truth 会回退用 answer/gold_answer
        # （见上方 ground_truth_value），标记条件必须一致，否则只含 answer 的
        # CRAG 类文件导入后每条都有标准答案、has_ground_truth 却是 False
        mark_ground_truth=any(
            r.get("ground_truth") or r.get("gold_answer") or r.get("answers")
            or r.get("answer") for r in records
        ),
        mark_contexts=any(
            r.get("contexts") or r.get("gold_contexts")
            or r.get("target_chunk_ids") or r.get("gold_chunk_ids")
            or r.get("positive_chunk_ids") or r.get("positive_ids")
            for r in records
        ),
    )
    dataset.status = "ready"

    await db.commit()

    return {
        "message": "数据导入成功",
        "imported_count": len(records),
        "training_records": training_saved,
        "training_records_truncated": training_truncated,
        "filename": file.filename,
        "dataset_id": str(dataset_id),
        "file_type": file_ext
    }


@router.post("/{dataset_id}/generate", response_model=GenerateResponse)
async def generate_dataset(
    dataset_id: UUID,
    data: GenerateRequest,
    db: AsyncSession = Depends(get_db)
):
    """生成测试数据集

    使用 Ragas 从源文档自动生成测试数据：
    - 基于解析结果（文档库文档）或直接文本生成，不涉及文件上传
    - 自动生成 question、ground_truth、contexts
    - 异步处理，返回任务 ID
    """
    # 检查数据集是否存在
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    # 防重复投递：已有生成任务在途时拒绝再次启动
    if dataset.generate_task_status in ("PENDING", "PROGRESS"):
        raise HTTPException(status_code=400, detail="该数据集已有生成任务进行中，请稍后再试")

    # 检查模型是否存在
    llm_result = await db.execute(select(Model).where(Model.id == data.llm_model_id))
    llm_model = llm_result.scalar_one_or_none()
    if not llm_model or llm_model.model_type != "llm":
        raise HTTPException(status_code=400, detail="LLM 模型不存在或类型错误")

    embedding_result = await db.execute(select(Model).where(Model.id == data.embedding_model_id))
    embedding_model = embedding_result.scalar_one_or_none()
    if not embedding_model or embedding_model.model_type != "embedding":
        raise HTTPException(status_code=400, detail="Embedding 模型不存在或类型错误")

    # 检查源配置
    if not data.sources:
        raise HTTPException(status_code=400, detail="至少需要一个文档源")

    # 验证源配置（测试集生成基于解析结果/文档库内容与文本，不再支持文件上传）
    for source in data.sources:
        source_type = source.get("source_type")
        if source_type not in ["text_input", "existing_doc"]:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的源类型: {source_type}（生成基于解析结果或文本，请使用 existing_doc/text_input）"
            )

        if source_type == "text_input" and not source.get("texts"):
            raise HTTPException(status_code=400, detail="text_input 类型需要 texts")

        if source_type == "existing_doc" and not source.get("document_ids"):
            raise HTTPException(status_code=400, detail="existing_doc 类型需要 document_ids")

        # existing_doc：校验文档存在且归属当前数据集（或为全局文档）—— 一次 in 查询批量校验
        if source_type == "existing_doc":
            doc_uuids = []
            for doc_id in source.get("document_ids", []):
                try:
                    doc_uuids.append(UUID(str(doc_id)))
                except (ValueError, TypeError):
                    raise HTTPException(status_code=400, detail=f"无效的文档 ID: {doc_id}")
            docs_result = await db.execute(select(Document).where(Document.id.in_(doc_uuids)))
            docs_by_id = {d.id: d for d in docs_result.scalars().all()}
            for doc_id in doc_uuids:
                doc = docs_by_id.get(doc_id)
                if not doc:
                    raise HTTPException(status_code=404, detail=f"文档不存在: {doc_id}")
                if doc.dataset_id and doc.dataset_id != dataset_id:
                    raise HTTPException(status_code=400, detail=f"文档 {doc.title or doc_id} 不属于当前数据集")

    # 启动异步生成任务
    from ...tasks.dataset_tasks import generate_dataset_task

    config = {
        "sources": data.sources,
        "test_size": data.test_size,
        "distributions": data.distributions,
        "llm_model_id": str(data.llm_model_id),
        "embedding_model_id": str(data.embedding_model_id),
    }

    task = generate_dataset_task.delay(str(dataset_id), config)

    # 保存任务信息到数据库（用于恢复轮询）
    dataset.generate_task_id = task.id
    dataset.generate_task_status = "PENDING"
    await db.commit()

    return GenerateResponse(
        task_id=task.id,
        dataset_id=dataset_id,
        status="pending",
        message=f"生成任务已创建，预计生成 {data.test_size} 条数据"
    )


@router.get("/{dataset_id}/generate/status/{task_id}")
async def get_generate_status(
    dataset_id: UUID,
    task_id: str,
    db: AsyncSession = Depends(get_db)
):
    """获取生成任务状态"""
    from celery.result import AsyncResult
    from ...core.celery_app import celery_app

    task_result = AsyncResult(task_id, app=celery_app)

    # 获取数据集并更新任务状态
    dataset = (await db.execute(select(Dataset).where(Dataset.id == dataset_id))).scalar_one_or_none()

    response = {
        "task_id": task_id,
        "dataset_id": str(dataset_id),
        "status": task_result.status,
        "result": None,
        "progress": None
    }

    if task_result.status == "PROGRESS":
        response["progress"] = task_result.info
        if dataset:
            dataset.generate_task_status = "PROGRESS"
            await db.commit()

    elif task_result.status == "SUCCESS":
        response["result"] = task_result.result
        if dataset:
            dataset.generate_task_status = "SUCCESS"
            dataset.generate_task_id = None  # 清除任务ID
            await db.commit()

    elif task_result.status == "FAILURE":
        response["result"] = {"error": str(task_result.info)}
        if dataset:
            dataset.generate_task_status = "FAILURE"
            dataset.generate_task_id = None  # 清除任务ID
            await db.commit()

    return response


@router.get("/{dataset_id}/generate/current")
async def get_current_generate_task(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取当前数据集的生成任务信息（用于恢复轮询）"""
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    return {
        "task_id": dataset.generate_task_id,
        "status": dataset.generate_task_status,
        "has_active_task": dataset.generate_task_id is not None
    }


@router.get("/{dataset_id}/validate")
async def validate_dataset(
    dataset_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """验证数据集完整性"""
    dataset = await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    # 统计数据
    total_count = await db.execute(
        select(func.count(QARecord.id)).where(QARecord.dataset_id == dataset_id)
    )
    with_ground_truth = await db.execute(
        select(func.count(QARecord.id))
        .where(QARecord.dataset_id == dataset_id, QARecord.ground_truth != None)
    )

    return {
        "dataset_id": str(dataset_id),
        "total_records": total_count.scalar(),
        "with_ground_truth": with_ground_truth.scalar(),
        "completeness": {
            "has_ground_truth": dataset.has_ground_truth,
            "has_contexts": dataset.has_contexts
        }
    }


@router.get("/templates/{format}")
async def download_template(format: str):
    """下载导入数据模板

    支持 JSON、JSONL、CSV 格式模板下载

    Args:
        format: 模板格式，可选值：json, jsonl, csv

    Returns:
        StreamingResponse: 模板文件流
    """
    # 示例数据（兼容 StratRAG / CRAG 等基准格式：query/gold_answer/gold_chunk_ids 等别名均可导入）
    example_data = [
        {
            "question": "什么是机器学习？",
            "answer": "机器学习是人工智能的一个分支...",
            "ground_truth": "机器学习是一种使计算机系统能够从数据中学习和改进的技术，无需明确编程。",
            "contexts": [
                "机器学习是人工智能的核心研究领域之一...",
                "机器学习算法可以从数据中识别模式..."
            ],
            "question_type": "simple",
            "difficulty": "medium",
            "metadata": {"source": "example"}
        },
        {
            "question": "深度学习和机器学习有什么区别？",
            "answer": "深度学习是机器学习的一个子集...",
            "ground_truth": "深度学习使用多层神经网络来处理数据，而机器学习包括更广泛的算法。",
            "contexts": [
                "深度学习是一种特殊的机器学习方法...",
                "机器学习包括监督学习、非监督学习等..."
            ],
            "question_type": "reasoning",
            "difficulty": "hard",
            "metadata": {"source": "example"}
        }
    ]

    if format == "json":
        # JSON 格式：整个文件是一个数组，使用纯 UTF-8 编码
        content = json.dumps(example_data, ensure_ascii=False, indent=2)
        return StreamingResponse(
            io.BytesIO(content.encode('utf-8')),
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": "attachment; filename=dataset_template.json",
                "Content-Type": "application/json; charset=utf-8"
            }
        )

    elif format == "jsonl":
        # JSONL 格式：每行一个 JSON 对象，使用纯 UTF-8 编码
        lines = [json.dumps(item, ensure_ascii=False) for item in example_data]
        content = "\n".join(lines)
        return StreamingResponse(
            io.BytesIO(content.encode('utf-8')),
            media_type="application/jsonl; charset=utf-8",
            headers={
                "Content-Disposition": "attachment; filename=dataset_template.jsonl",
                "Content-Type": "application/jsonl; charset=utf-8"
            }
        )

    elif format == "csv":
        # CSV 格式 - 使用纯 UTF-8 编码（现代 Excel 可通过 Content-Type 正确识别）
        output = io.StringIO()
        writer = csv.writer(output)

        # 写入表头
        writer.writerow([
            "question", "answer", "ground_truth", "contexts",
            "question_type", "difficulty", "metadata"
        ])

        # 写入示例数据
        for item in example_data:
            writer.writerow([
                item["question"],
                item["answer"],
                item["ground_truth"],
                json.dumps(item["contexts"], ensure_ascii=False),  # contexts 作为 JSON 字符串
                item["question_type"],
                item["difficulty"],
                json.dumps(item["metadata"], ensure_ascii=False)  # metadata 作为 JSON 字符串
            ])

        content = output.getvalue()
        # 必须用 utf-8-sig（带 BOM）：Windows Excel 打开 CSV 时不认 HTTP 头的 charset，
        # 无 BOM 一律按本地 ANSI/GBK 解码，中文全部乱码。BOM 由 Content-Type 声明 +
        # 导入侧 utf-8-sig 解码共同兜底，不会污染字段名
        return StreamingResponse(
            io.BytesIO(content.encode('utf-8-sig')),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": "attachment; filename=dataset_template.csv",
                "Content-Type": "text/csv; charset=utf-8"
            }
        )

    else:
        raise HTTPException(status_code=400, detail="不支持的格式，仅支持 json、jsonl、csv")


# 文档和分片相关API

class DocumentResponse(BaseModel):
    """文档响应"""
    id: UUID
    title: Optional[str]
    content: Optional[str]
    file_type: Optional[str]
    source_type: Optional[str]
    chunk_count: Optional[int] = None

    class Config:
        from_attributes = True


class ChunkResponse(BaseModel):
    """分片响应"""
    id: UUID
    doc_id: UUID
    content: str
    chunk_index: int
    start_char: Optional[int]
    end_char: Optional[int]
    milvus_id: Optional[str]
    document_title: Optional[str] = None

    class Config:
        from_attributes = True


class ChunkListResponse(BaseModel):
    """分片列表响应"""
    items: List[ChunkResponse]
    total: int


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    items: List[DocumentResponse]
    total: int


class DocumentCreate(BaseModel):
    """创建文档请求"""
    title: Optional[str] = None
    content: str
    source_type: Optional[str] = "upload"
    file_type: Optional[str] = None


class CreateFromNewsRequest(BaseModel):
    """从热点新闻创建文档请求"""
    article_ids: List[UUID]


@router.get("/{dataset_id}/documents", response_model=DocumentListResponse)
async def list_dataset_documents(
    dataset_id: UUID,
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=200),
    db: AsyncSession = Depends(get_db)
):
    """获取数据集关联的文档列表（按文档归属 dataset_id 查询）"""
    await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    # 查询归属该数据集的文档总数
    total = (await db.execute(
        select(func.count(Document.id)).where(Document.dataset_id == dataset_id)
    )).scalar() or 0

    # 分页查询文档
    skip = (page - 1) * size
    docs_result = await db.execute(
        select(Document)
        .where(Document.dataset_id == dataset_id)
        .order_by(Document.created_at.desc())
        .offset(skip)
        .limit(size)
    )
    documents = docs_result.scalars().all()

    # 批量查询每个文档的 chunk 数量
    doc_chunk_counts: dict = {}
    if documents:
        doc_ids = [d.id for d in documents]
        rows = await db.execute(
            select(Chunk.doc_id, func.count(Chunk.id))
            .where(Chunk.doc_id.in_(doc_ids))
            .group_by(Chunk.doc_id)
        )
        doc_chunk_counts = {row[0]: row[1] for row in rows.all()}

    items = [
        DocumentResponse(
            id=doc.id,
            title=doc.title,
            content=doc.content[:500] if doc.content and len(doc.content) > 500 else doc.content,
            file_type=doc.file_type,
            source_type=doc.source_type,
            chunk_count=doc_chunk_counts.get(doc.id, 0)
        )
        for doc in documents
    ]

    return DocumentListResponse(items=items, total=total)


@router.get("/{dataset_id}/documents/{doc_id}", response_model=DocumentResponse)
async def get_document_detail(
    dataset_id: UUID,
    doc_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取文档详情"""
    document = await _ensure_doc_in_dataset(db, dataset_id, doc_id)

    # 查询 chunk 数量
    count_result = await db.execute(
        select(func.count(Chunk.id)).where(Chunk.doc_id == doc_id)
    )
    chunk_count = count_result.scalar() or 0

    return DocumentResponse(
        id=document.id,
        title=document.title,
        content=document.content,
        file_type=document.file_type,
        source_type=document.source_type,
        chunk_count=chunk_count
    )


@router.get("/{dataset_id}/chunks", response_model=ChunkListResponse)
async def list_dataset_chunks(
    dataset_id: UUID,
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=200),
    doc_id: Optional[UUID] = None,
    db: AsyncSession = Depends(get_db)
):
    """获取数据集关联的分片列表"""
    # 如果指定了 doc_id，直接查询该文档的分片
    if doc_id:
        await _ensure_doc_in_dataset(db, dataset_id, doc_id)
        # 查询总数
        total_result = await db.execute(
            select(func.count(Chunk.id)).where(Chunk.doc_id == doc_id)
        )
        total = total_result.scalar() or 0

        # 分页查询
        skip = (page - 1) * size
        chunks_result = await db.execute(
            select(Chunk)
            .where(Chunk.doc_id == doc_id)
            .order_by(Chunk.chunk_index)
            .offset(skip)
            .limit(size)
        )
        chunks = chunks_result.scalars().all()

        # 获取文档标题
        doc_result = await db.execute(select(Document.title).where(Document.id == doc_id))
        doc_title = doc_result.scalar()

        items = [
            ChunkResponse(
                id=c.id,
                doc_id=c.doc_id,
                content=c.content,
                chunk_index=c.chunk_index,
                start_char=c.start_char,
                end_char=c.end_char,
                milvus_id=c.milvus_id,
                document_title=doc_title
            )
            for c in chunks
        ]

        return ChunkListResponse(items=items, total=total)

    # 否则从 QARecord 的 target_chunk_ids 获取
    qa_records_result = await db.execute(
        select(QARecord.target_chunk_ids).where(QARecord.dataset_id == dataset_id)
    )
    chunk_ids_lists = qa_records_result.scalars().all()

    # 收集所有唯一的 chunk_ids
    # target_chunk_ids 现在允许任意字符串 key（开源基准的 gold 标注），
    # 只有能解析成 UUID 的才是本地 Chunk 主键；其余（如 "mh_0001:p0076"）
    # 是远端系统的分片标识，本地没有对应分片正文，跳过而不是丢给 SQL——
    # UUIDType 绑定非 UUID 字符串会直接抛 ValueError。
    all_chunk_ids = set()
    for chunk_ids in chunk_ids_lists:
        for chunk_id in (chunk_ids or []):
            try:
                all_chunk_ids.add(UUID(str(chunk_id)))
            except (ValueError, AttributeError, TypeError):
                continue

    if not all_chunk_ids:
        return ChunkListResponse(items=[], total=0)

    # 去重后交给 SQL 排序分页——Python set 迭代顺序不稳定，
    # 原先 list(set)[skip:] 会让翻页结果集跨请求漂移（重复/漏行）
    id_filter = Chunk.id.in_(list(all_chunk_ids))
    total = (await db.execute(select(func.count(Chunk.id)).where(id_filter))).scalar() or 0

    skip = (page - 1) * size

    # 查询分片（确定性排序）
    chunks_result = await db.execute(
        select(Chunk).where(id_filter)
        .order_by(Chunk.created_at, Chunk.id)
        .offset(skip)
        .limit(size)
    )
    chunks = chunks_result.scalars().all()

    # 获取文档信息
    doc_ids = set(c.doc_id for c in chunks)
    docs_result = await db.execute(
        select(Document.id, Document.title).where(Document.id.in_(doc_ids))
    )
    doc_titles = {str(row.id): row.title for row in docs_result.fetchall()}

    items = [
        ChunkResponse(
            id=c.id,
            doc_id=c.doc_id,
            content=c.content[:300] if c.content and len(c.content) > 300 else c.content,
            chunk_index=c.chunk_index,
            start_char=c.start_char,
            end_char=c.end_char,
            milvus_id=c.milvus_id,
            document_title=doc_titles.get(str(c.doc_id))
        )
        for c in chunks
    ]

    return ChunkListResponse(items=items, total=total)


@router.get("/{dataset_id}/chunks/{chunk_id}", response_model=ChunkResponse)
async def get_chunk_detail(
    dataset_id: UUID,
    chunk_id: UUID,
    db: AsyncSession = Depends(get_db)
):
    """获取分片详情"""
    chunk = await _ensure_chunk_in_dataset(db, dataset_id, chunk_id)

    # 获取文档标题
    doc_result = await db.execute(
        select(Document.title).where(Document.id == chunk.doc_id)
    )
    doc_title = doc_result.scalar()

    return ChunkResponse(
        id=chunk.id,
        doc_id=chunk.doc_id,
        content=chunk.content,
        chunk_index=chunk.chunk_index,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        milvus_id=chunk.milvus_id,
        document_title=doc_title
    )


# 注：文档上传/文本创建端点原与 /doc-explanations/documents/* 重复，
# 文档解释功能下线（2026-09）后本模块成为文档 CRUD 唯一归属

@router.post("/{dataset_id}/documents/upload")
async def upload_document(
    dataset_id: UUID,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    """上传文档（仅保存原文，不做分片/解析——分片属于数据集构建环节）"""
    await get_or_404(db, Dataset, dataset_id, "数据集不存在")
    validate_upload_size(file)

    file_content = await file.read()
    content = extract_text_from_upload(file_content, file.filename)

    if not content.strip():
        raise HTTPException(status_code=400, detail="文档内容为空")

    document = await create_doc_record(
        db,
        title=file.filename or f"文档_{len(content)}字符",
        content=content,
        file_type=file.filename.rsplit(".", 1)[-1].lower() if file.filename else "txt",
        source_type="upload",
        dataset_id=dataset_id,
        doc_metadata={"original_filename": file.filename, "size": len(file_content)},
    )
    await db.commit()

    logger.info(f"上传文档成功(不分片): doc_id={document.id}, dataset_id={dataset_id}")

    return {
        "document_id": str(document.id),
        "title": document.title,
        "content_length": len(content),
        "chunk_count": 0
    }


@router.post("/{dataset_id}/documents/from-news")
async def create_documents_from_news(
    dataset_id: UUID,
    data: CreateFromNewsRequest,
    db: AsyncSession = Depends(get_db)
):
    """从热点新闻创建文档（仅保存原文，不做分片/解析）"""
    from ...models.hot_news import HotArticle

    await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    if not data.article_ids:
        raise HTTPException(status_code=400, detail="请选择至少一篇新闻文章")

    # 查询新闻文章
    articles_result = await db.execute(
        select(HotArticle).where(HotArticle.id.in_(data.article_ids))
    )
    articles = articles_result.scalars().all()

    if not articles:
        raise HTTPException(status_code=404, detail="未找到指定的新闻文章")

    created_docs = []
    for article in articles:
        # 使用文章标题和内容创建文档
        content = article.content or ""
        if not content and article.title:
            content = article.title  # 至少有标题

        if not content:
            continue

        document = Document(
            title=article.title or f"新闻_{article.id}",
            content=content,
            file_type="news",
            source_type="hot_news",
            dataset_id=dataset_id,
            doc_metadata={
                "article_id": str(article.id),
                "source_url": article.source_url,
                "published_at": article.published_at,
                "author": article.author,
                "tags": article.tags
            }
        )
        db.add(document)
        await db.flush()

        created_docs.append({
            "document_id": str(document.id),
            "title": document.title,
            "content_length": len(content),
            "chunk_count": 0,
            "article_id": str(article.id)
        })

    await db.commit()

    logger.info(f"从新闻创建文档成功: 共 {len(created_docs)} 个文档")

    return {
        "created_count": len(created_docs),
        "documents": created_docs
    }


@router.post("/{dataset_id}/documents/text")
async def create_document_from_text(
    dataset_id: UUID,
    data: DocumentCreate,
    db: AsyncSession = Depends(get_db)
):
    """从粘贴文本创建文档（仅保存原文，不做分片/解析）"""
    await get_or_404(db, Dataset, dataset_id, "数据集不存在")

    if not data.content:
        raise HTTPException(status_code=400, detail="文档内容不能为空")

    document = await create_doc_record(
        db,
        title=data.title or f"文档_{len(data.content)}字符",
        content=data.content,
        file_type=data.file_type or "text",
        source_type=data.source_type or "text_input",
        dataset_id=dataset_id,
    )
    await db.commit()

    return {
        "document_id": str(document.id),
        "title": document.title,
        "content_length": len(data.content),
        "chunk_count": 0
    }


@router.get("/{dataset_id}/documents/{doc_id}/chunks", response_model=ChunkListResponse)
async def list_document_chunks(
    dataset_id: UUID,
    doc_id: UUID,
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=200),
    db: AsyncSession = Depends(get_db)
):
    """获取指定文档的所有分片（带原文位置标注）"""
    await _ensure_doc_in_dataset(db, dataset_id, doc_id)

    # 查询总数
    total_result = await db.execute(
        select(func.count(Chunk.id)).where(Chunk.doc_id == doc_id)
    )
    total = total_result.scalar() or 0

    # 分页查询
    skip = (page - 1) * size
    chunks_result = await db.execute(
        select(Chunk)
        .where(Chunk.doc_id == doc_id)
        .order_by(Chunk.chunk_index)
        .offset(skip)
        .limit(size)
    )
    chunks = chunks_result.scalars().all()

    # 获取文档标题
    doc_result = await db.execute(select(Document.title).where(Document.id == doc_id))
    doc_row = doc_result.fetchone()
    doc_title = doc_row.title if doc_row else None

    items = [
        ChunkResponse(
            id=c.id,
            doc_id=c.doc_id,
            content=c.content,
            chunk_index=c.chunk_index,
            start_char=c.start_char,
            end_char=c.end_char,
            milvus_id=c.milvus_id,
            document_title=doc_title
        )
        for c in chunks
    ]

    return ChunkListResponse(items=items, total=total)