# API v1 Module
from fastapi import APIRouter

from . import health, models, rag_systems, datasets, evaluations, metrics, tags, data_sources, files, graph, hot_news, invocations, load_tests, open_source_datasets, annotation_corrections, prompts, training_data_evals, training_data_profiles, eval_set_profiles, vibe_agent, model_logs, model_mappings, proxy, doc_parser, mm_embeddings, agent_evals

api_router = APIRouter()

# 注册各模块路由
api_router.include_router(health.router, tags=["Health"])
api_router.include_router(models.router, prefix="/models", tags=["Models"])
api_router.include_router(model_logs.router, prefix="/model-logs", tags=["Model Logs"])
api_router.include_router(model_mappings.router, prefix="/model-mappings", tags=["Model Mappings"])
api_router.include_router(proxy.router, prefix="/model-mappings", tags=["Model Mappings Proxy"])
api_router.include_router(rag_systems.router, prefix="/rag-systems", tags=["RAG Systems"])
api_router.include_router(datasets.router, prefix="/datasets", tags=["Datasets"])
api_router.include_router(evaluations.router, prefix="/evaluations", tags=["Evaluations"])
api_router.include_router(metrics.router, prefix="/metrics", tags=["Metrics"])
api_router.include_router(tags.router, prefix="/tags", tags=["Tags"])
api_router.include_router(data_sources.router, prefix="/data-sources", tags=["Data Sources"])
api_router.include_router(files.router, prefix="/files", tags=["Files"])
api_router.include_router(graph.router, tags=["Graph Building"])
api_router.include_router(hot_news.router, prefix="/hot-news", tags=["Hot News"])
api_router.include_router(invocations.router, prefix="/invocations", tags=["Invocations"])
api_router.include_router(load_tests.router, prefix="/load-tests", tags=["Load Tests"])
api_router.include_router(open_source_datasets.router, prefix="/open-source-datasets", tags=["Open Source Datasets"])
api_router.include_router(doc_parser.router, prefix="/doc-parser", tags=["Doc Parser"])
api_router.include_router(annotation_corrections.router, prefix="/annotation-corrections", tags=["Annotation Corrections"])
api_router.include_router(prompts.router, tags=["Prompts"])
api_router.include_router(training_data_evals.router, prefix="/training-data-evals", tags=["Training Data Evaluations"])
api_router.include_router(training_data_profiles.router, prefix="/training-data-profiles", tags=["Training Data Profiles"])
api_router.include_router(eval_set_profiles.router, prefix="/eval-set-profiles", tags=["Eval Set Profiles"])
api_router.include_router(mm_embeddings.router, prefix="/mm-embeddings", tags=["Multimodal Embeddings"])
api_router.include_router(vibe_agent.router, tags=["VibeAgent"])
api_router.include_router(agent_evals.router, prefix="/agent-evals", tags=["Agent Evals"])

__all__ = ["api_router"]