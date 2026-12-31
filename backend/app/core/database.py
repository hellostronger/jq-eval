# 数据库连接
import logging

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import declarative_base

from .config import settings

# 空转事务的上限。
# worker 被 SIGKILL、开发机断网重连、reload 重启都会留下"本地已经没有 socket、
# PG 侧却还挂着 idle in transaction"的幽灵连接：asyncpg 走的是纯 TCP，默认不开
# keepalive，服务端永远等不到 FIN，于是这些连接带着表锁一直留在 pg_stat_activity
# 里（实测最长 70 分钟），把后面的 ALTER TABLE 全部挡成 LockNotAvailableError。
# 设了这个 GUC，被遗弃的事务最多存活 15 分钟就会被 PG 自己回收。
# 取 15 分钟而不是更短：慢速 RAG 单条调用 8 分钟以上很常见，任务里的读事务必须
# 能撑过一次外部调用，否则正常流程会被服务端主动掐断。
IDLE_TRANSACTION_CAP_MS = 900_000


def server_settings(application_name: str) -> dict:
    """两个引擎共用的 asyncpg server_settings。

    共用一份是为了避免"改了 API 引擎忘了 worker 引擎"：worker 才是真正会留下
    幽灵连接的那个，两个引擎的口径必须一致。
    """
    return {
        # 分清连接来自 API 还是 worker：排障时 pg_stat_activity 一眼能看出该找谁
        "application_name": application_name,
        "idle_in_transaction_session_timeout": str(IDLE_TRANSACTION_CAP_MS),
    }


# 异步引擎
async_engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.APP_DEBUG,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    connect_args={"server_settings": server_settings("jq_eval_api")},
)

# 异步会话工厂
AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False
)

# 模型基类
Base = declarative_base()


# 异步数据库依赖
async def get_db() -> AsyncSession:
    """获取异步数据库会话"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db():
    """初始化数据库（创建所有表）"""
    async with async_engine.begin() as conn:
        # 导入所有模型（确保每个模型模块都注册到 Base.metadata）
        from ..models import (
            document, dataset, evaluation, invocation, annotation_correction,
            model, model_log, model_mapping, rag_system, metric, sync,
            hot_news, load_test, prompt, vibe_agent, doc_parse,
            training_data_eval, open_source_dataset, training_data_profile,
            eval_set_profile, api_ingest, agent_eval,
        )

        # 创建所有表
        await conn.run_sync(Base.metadata.create_all)

        # 添加新列（如果不存在）
        from sqlalchemy import text

        # training_data_records.round_count —— 对话轮次。
        # 既有 turn_count 存的是消息条数（一条 user+assistant 记为 2），
        # 与用户理解的「多少轮」不是一个量纲，故新增轮次列而不改旧列语义，
        # 避免存量数据被静默改写后前后画像不可比。
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'training_data_records' AND column_name = 'round_count'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE training_data_records
                ADD COLUMN round_count INTEGER DEFAULT 0
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_training_data_records_round_count
                ON training_data_records(round_count)
            """))

        # datasets.dataset_kind —— 存量行靠 DEFAULT 回填 general，不猜用途
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'datasets' AND column_name = 'dataset_kind'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE datasets
                ADD COLUMN dataset_kind VARCHAR(20) NOT NULL DEFAULT 'general'
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_datasets_dataset_kind ON datasets(dataset_kind)
            """))

        # qa_records.target_chunk_ids: uuid[] -> text[]
        # 开源基准（StratRAG / CRAG / MultiHop）的 gold 标注用的是自定义分片 key
        # （如 "mh_0001:p0076"），UUID 列在导入时会把它们全部剔到
        # invalid_target_chunk_ids，recall_k / mrr_k / hit_rate_k 因此永远算不出来。
        # UUID -> text 无损（UUID 本就是规范化字符串），存量数据无需重写语义。
        col_type = await conn.execute(text("""
            SELECT udt_name FROM information_schema.columns
            WHERE table_name = 'qa_records' AND column_name = 'target_chunk_ids'
        """))
        row = col_type.fetchone()
        if row is not None and row[0] == '_uuid':
            await conn.execute(text("""
                ALTER TABLE qa_records
                ALTER COLUMN target_chunk_ids TYPE text[]
                USING target_chunk_ids::text[]
            """))

        # models.save_logs
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'models' AND column_name = 'save_logs'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE models
                ADD COLUMN save_logs BOOLEAN DEFAULT false
            """))

        # models.is_vlm
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'models' AND column_name = 'is_vlm'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE models
                ADD COLUMN is_vlm BOOLEAN DEFAULT false
            """))

        # metric_definitions.eval_stage
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'metric_definitions' AND column_name = 'eval_stage'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE metric_definitions
                ADD COLUMN eval_stage VARCHAR(20) NOT NULL DEFAULT 'result'
            """))

        # metric_definitions.scope / data_types / default_threshold / threshold_type
        # 训练数据质量评估指标并入指标市场后，metric_definitions 成为两套体系共用的唯一数据源，
        # 需要补齐描述训练数据指标的四个字段。create_all 不会给已存在的表加列，故在此幂等 ALTER。
        for _col, _ddl in (
            ("scope", "VARCHAR(20) NOT NULL DEFAULT 'rag'"),
            ("data_types", "VARCHAR(50)[]"),
            ("default_threshold", "FLOAT"),
            ("threshold_type", "VARCHAR(20) DEFAULT 'min'"),
        ):
            result = await conn.execute(text(f"""
                SELECT column_name FROM information_schema.columns
                WHERE table_name = 'metric_definitions' AND column_name = '{_col}'
            """))
            if result.fetchone() is None:
                await conn.execute(text(
                    f"ALTER TABLE metric_definitions ADD COLUMN {_col} {_ddl}"
                ))

        # scope 查询几乎覆盖所有指标市场调用，建个索引
        await conn.execute(text("""
            CREATE INDEX IF NOT EXISTS ix_metric_definitions_scope
            ON metric_definitions (scope)
        """))

        # training_data_metric_configs.metric_id（训练数据指标配置并入指标市场后补外键）
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'training_data_metric_configs' AND column_name = 'metric_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE training_data_metric_configs
                ADD COLUMN metric_id UUID
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_training_data_metric_configs_metric_id
                ON training_data_metric_configs (metric_id)
            """))
            # 老数据按 metric_name 回填；指标市场里查不到的（已下架/改名）保持 NULL
            await conn.execute(text("""
                UPDATE training_data_metric_configs AS c
                SET metric_id = m.id
                FROM metric_definitions AS m
                WHERE c.metric_id IS NULL AND c.metric_name = m.name
            """))

        # 补 metric_id 的外键约束。裸 ADD COLUMN 只加列不建 FK——
        # create_all 遇到已存在的表会直接跳过，这张表是本次改动前就有的，
        # 不显式补上的话引用完整性形同虚设（与 eval_id 的 FK 对齐）。
        fk = await conn.execute(text("""
            SELECT constraint_name FROM information_schema.table_constraints
            WHERE table_name = 'training_data_metric_configs'
              AND constraint_type = 'FOREIGN KEY'
              AND constraint_name = 'fk_training_data_metric_configs_metric_id'
        """))
        if fk.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE training_data_metric_configs
                ADD CONSTRAINT fk_training_data_metric_configs_metric_id
                FOREIGN KEY (metric_id) REFERENCES metric_definitions (id)
            """))

        # evaluations.invocation_batch_id
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'evaluations' AND column_name = 'invocation_batch_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE evaluations
                ADD COLUMN invocation_batch_id UUID
            """))

        # evaluations.reuse_invocation
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'evaluations' AND column_name = 'reuse_invocation'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE evaluations
                ADD COLUMN reuse_invocation BOOLEAN DEFAULT true
            """))

        # evaluations.cancel_requested（协作式取消标志）
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'evaluations' AND column_name = 'cancel_requested'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE evaluations
                ADD COLUMN cancel_requested BOOLEAN NOT NULL DEFAULT false
            """))

        # invocation_batches.cancel_requested（协作式取消，与 evaluations 对齐）
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'invocation_batches' AND column_name = 'cancel_requested'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE invocation_batches
                ADD COLUMN cancel_requested BOOLEAN NOT NULL DEFAULT false
            """))

        # invocation_results.retrieval_ids
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'invocation_results' AND column_name = 'retrieval_ids'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE invocation_results
                ADD COLUMN retrieval_ids JSONB
            """))

        # invocation_results.trace
        # 被测系统回传的检索轨迹（各通道排序、树定位轮次、兜底标记）。
        # 缺它时 badcase 只能说"漏召"，分不清是没捞到还是融合排序挤掉。
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'invocation_results' AND column_name = 'trace'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE invocation_results
                ADD COLUMN trace JSONB
            """))

        # eval_results.invocation_result_id
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'eval_results' AND column_name = 'invocation_result_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE eval_results
                ADD COLUMN invocation_result_id UUID
            """))

        # model_request_logs.source
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'model_request_logs' AND column_name = 'source'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE model_request_logs
                ADD COLUMN source VARCHAR(20) NOT NULL DEFAULT 'direct'
            """))

        # model_request_logs.mapping_id
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'model_request_logs' AND column_name = 'mapping_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE model_request_logs
                ADD COLUMN mapping_id UUID
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_model_request_logs_mapping_id
                ON model_request_logs (mapping_id)
            """))

        # load_tests.target_model_id（大模型直连压测）
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'load_tests' AND column_name = 'target_model_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE load_tests
                ADD COLUMN target_model_id UUID
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_load_tests_target_model_id
                ON load_tests (target_model_id)
            """))
            # 旧数据 rag_system_id 为 NOT NULL，放宽为可空以兼容两种压测对象
            await conn.execute(text("""
                ALTER TABLE load_tests
                ALTER COLUMN rag_system_id DROP NOT NULL
            """))

        # documents.dataset_id（文档归属数据集，数据集内触发解析时填写）
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'documents' AND column_name = 'dataset_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE documents
                ADD COLUMN dataset_id UUID
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_documents_dataset_id
                ON documents (dataset_id)
            """))

        # doc_parse_batches.dataset_id（解析批次归属数据集）
        result = await conn.execute(text("""
            SELECT column_name FROM information_schema.columns
            WHERE table_name = 'doc_parse_batches' AND column_name = 'dataset_id'
        """))
        if result.fetchone() is None:
            await conn.execute(text("""
                ALTER TABLE doc_parse_batches
                ADD COLUMN dataset_id UUID
            """))
            await conn.execute(text("""
                CREATE INDEX IF NOT EXISTS ix_doc_parse_batches_dataset_id
                ON doc_parse_batches (dataset_id)
            """))


async def close_db():
    """关闭数据库连接"""
    await async_engine.dispose()


# Celery 任务专用异步引擎（独立于 FastAPI 应用）
# 注意：在 prefork 模式下，需要在每个 worker 进程中重新创建引擎
# 所以这里初始化为 None，在 worker 进程初始化时创建
celery_async_engine = None
CeleryAsyncSessionLocal = None


def _create_celery_engine():
    """在 Celery worker 进程中创建数据库引擎

    注意：Celery 任务通过 run_async() 每次使用全新的 event loop，
    asyncpg 连接绑定创建时的 event loop，跨 loop 复用池中连接会报
    'NoneType' object has no attribute 'send'。因此这里必须关闭连接池
    （poolclass=NullPool），每次借出连接都是新建，用完即真正关闭。
    """
    global celery_async_engine, CeleryAsyncSessionLocal
    if celery_async_engine is None:
        from sqlalchemy.pool import NullPool
        celery_async_engine = create_async_engine(
            settings.DATABASE_URL,
            echo=settings.APP_DEBUG,
            pool_pre_ping=True,
            poolclass=NullPool,
            # NullPool 每次借出新建连接；评估任务单条可达 10min+（思考型模型
            # 多轮 LLM 调用），若连接在任务中途被服务端/防火墙掐断，
            # 收尾落库全部失败、状态卡 running。
            #
            # 注意：这里必须用 asyncpg 的参数名，不能照抄 psycopg2 的
            # keepalives/keepalives_idle/keepalives_interval/keepalives_count——
            # 那些是 libpq 套接字选项，asyncpg.connect() 不接受，传进去直接
            # TypeError: connect() got an unexpected keyword argument 'keepalives'，
            # Celery worker 首次借连接就崩。asyncpg 暂未暴露 TCP keepalive 配置，
            # 长连接存活改由 pool_pre_ping + NullPool 每次新建 + 任务层
            # 分段落库来兜底，不在连接参数上做文章。
            connect_args={
                "timeout": 10,  # 建连超时（秒）
                "command_timeout": None,  # 语句执行不额外限时（长事务由任务层控制）
                "server_settings": server_settings("jq_eval_celery"),
            },
        )
        CeleryAsyncSessionLocal = async_sessionmaker(
            bind=celery_async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False
        )
    return celery_async_engine


def dispose_celery_engine():
    """清理 Celery 数据库引擎（在 worker 进程退出时调用）"""
    global celery_async_engine, CeleryAsyncSessionLocal
    if celery_async_engine is not None:
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(celery_async_engine.dispose())
            else:
                loop.run_until_complete(celery_async_engine.dispose())
        except Exception as e:
            # 引擎清理失败不应阻塞 worker 退出，但要留痕
            logging.getLogger(__name__).warning(f"Celery 数据库引擎清理失败: {e}")
        celery_async_engine = None
        CeleryAsyncSessionLocal = None


from contextlib import asynccontextmanager


@asynccontextmanager
async def get_db_context():
    """异步数据库上下文管理器（用于 Celery 任务等场景）

    Celery 任务使用独立的数据库引擎，避免 event loop 冲突。

    用法:
        async with get_db_context() as db:
            # 使用 db 进行数据库操作
            await db.commit()
    """
    # 确保引擎已创建
    _create_celery_engine()

    async with CeleryAsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()