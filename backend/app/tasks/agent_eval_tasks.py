# Agent 评测异步任务
import logging
from typing import Any, Dict
from uuid import UUID

from app.core.celery_app import celery_app
from app.core.database import get_db_context
from app.tasks._common import make_progress_callback, run_async
from app.services.agent_eval.engine import execute_run

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="agent_eval_task",
                 soft_time_limit=110 * 60, time_limit=115 * 60)
def agent_eval_task(self, run_id: str) -> Dict[str, Any]:
    """执行一个 Agent 评测批次

    Args:
        run_id: 评测批次 ID（UUID 字符串）
    """
    return run_async(_run_agent_eval(self, UUID(run_id)))


async def _run_agent_eval(task, run_id: UUID) -> Dict[str, Any]:
    async with get_db_context() as db:
        return await execute_run(db, run_id, make_progress_callback(task))
