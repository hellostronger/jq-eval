# 评估引擎
from typing import Dict, List, Any, Optional, Type
import asyncio

from .base import BaseMetric, MetricResult
from .ragas_metrics import RAGAS_METRICS
from .evalscope_metrics import EVALSCOPE_METRICS
from .retrieval_metrics import RETRIEVAL_METRICS
from .benchmark_metrics import BENCHMARK_METRICS
from app.core.exceptions import format_error


# 指标注册表
METRIC_REGISTRY: Dict[str, Type[BaseMetric]] = {}
METRIC_REGISTRY.update(RAGAS_METRICS)
METRIC_REGISTRY.update(EVALSCOPE_METRICS)
METRIC_REGISTRY.update(RETRIEVAL_METRICS)
METRIC_REGISTRY.update(BENCHMARK_METRICS)


class MetricEngine:
    """统一指标计算引擎"""

    def __init__(
        self,
        llm=None,
        embedding_model=None,
        metric_configs: List[Dict[str, Any]] = None
    ):
        self.llm = llm
        self.embedding_model = embedding_model
        self.metric_configs = metric_configs or []

        # 初始化指标实例
        self.metrics: Dict[str, BaseMetric] = {}
        self._init_metrics()

    def _init_metrics(self):
        """初始化指标实例"""
        for config in self.metric_configs:
            metric_name = config.get('metric_name') or config.get('name')
            params = config.get('params', {})

            if metric_name in METRIC_REGISTRY:
                metric_class = METRIC_REGISTRY[metric_name]

                # 根据指标依赖注入模型
                kwargs = {'params': params}
                if metric_class.requires_llm:
                    kwargs['llm'] = self.llm
                if metric_class.requires_embedding:
                    kwargs['embedding_model'] = self.embedding_model

                self.metrics[metric_name] = metric_class(**kwargs)

    async def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: Optional[List[str]] = None,
        ground_truth: Optional[str] = None,
        **kwargs
    ) -> Dict[str, MetricResult]:
        """评估单个QA记录"""
        results = {}

        # 并行计算所有指标
        tasks = []
        for metric_name, metric in self.metrics.items():
            task = metric.compute(
                question=question,
                answer=answer,
                contexts=contexts,
                ground_truth=ground_truth,
                **kwargs
            )
            tasks.append((metric_name, task))

        # 执行并行计算
        for metric_name, task in tasks:
            try:
                result = await task
                results[metric_name] = result
            except Exception as e:
                results[metric_name] = MetricResult(
                    score=0.0,
                    error=f"计算失败: {format_error(e)}"
                )

        return results

    async def evaluate_batch(
        self,
        qa_records: List[Dict[str, Any]],
        batch_size: int = 10,
        progress_callback=None,
        check_cancel=None,
        on_batch=None,
    ) -> List[Dict[str, MetricResult]]:
        """批量评估

        check_cancel: 可选的异步回调，在每个批次边界被调用；
        检测到取消时抛 TaskCancelled（协作式取消，避免长任务只能 SIGKILL）。

        on_batch: 可选回调 async on_batch(batch_results, start_index)，每跑完一批就
        把这一批交出去落库。一批 ragas 要几分钟到十几分钟，全部跑完才落库时
        任何一次收尾异常都会把这几十分钟的真实分数一起丢掉（实测 622s 后
        死在一条取消标志查询的连接抖动上，5 条样本的分数全没保存）。
        """
        results = []
        total = len(qa_records)

        # 分批处理
        for i in range(0, total, batch_size):
            if check_cancel:
                await check_cancel()

            batch = qa_records[i:i + batch_size]

            # 并行处理一批
            batch_tasks = [
                self.evaluate_single(
                    question=r['question'],
                    answer=r.get('answer'),
                    contexts=r.get('contexts'),
                    ground_truth=r.get('ground_truth'),
                    retrieval_ids=r.get('retrieval_ids'),
                    target_chunk_ids=r.get('target_chunk_ids')
                )
                for r in batch
            ]

            batch_results = await asyncio.gather(*batch_tasks)
            results.extend(batch_results)

            if on_batch:
                await on_batch(list(batch_results), i)

            # 进度回调
            if progress_callback:
                progress = min((i + batch_size) / total * 100, 100)
                progress_callback(progress, i + len(batch), total)

        return results

    def get_metric_info(self) -> List[Dict[str, Any]]:
        """获取所有可用指标信息"""
        info = []
        for name, cls in METRIC_REGISTRY.items():
            info.append({
                "name": name,
                "display_name": cls.display_name,
                "category": cls.category,
                "framework": cls.framework,
                "eval_stage": cls.eval_stage,
                "requires_llm": cls.requires_llm,
                "requires_embedding": cls.requires_embedding,
                "requires_ground_truth": cls.requires_ground_truth,
                "requires_contexts": cls.requires_contexts,
            })
        return info

    @staticmethod
    def get_supported_metrics() -> List[str]:
        """获取支持的指标列表"""
        return list(METRIC_REGISTRY.keys())

    @staticmethod
    def compute_summary(results: List[Dict[str, MetricResult]]) -> Dict[str, Any]:
        """计算评估汇总

        输出同时携带 metrics_summary 与别名 metrics，并给出 overall_score
        （前端 EvaluationDetail/EvaluationCompare 按 summary.metrics / summary.overall_score 读取）。
        """
        import numpy as np

        summary = {
            "total_records": len(results),
            "metrics_summary": {},
        }

        # 获取所有指标名称
        metric_names = set()
        for r in results:
            metric_names.update(r.keys())

        # 指标计算失败的记录。此前这类结果只被静默剔除，于是"全部失败"
        # 和"一个都没算"在报告上长得一模一样：指标直接从汇总里消失，
        # 用户只看到少了几项，看不出是系统出了问题还是本来就没配。
        failures: Dict[str, List[str]] = {}

        for metric in metric_names:
            scores = [
                r[metric].score
                for r in results
                if metric in r and r[metric].error is None
            ]

            # 该指标在多少条记录上算失败了（成功但没算的不算）
            errors = [
                r[metric].error
                for r in results
                if metric in r and r[metric].error is not None
            ]
            if errors:
                # 同一原因会重复出现，去重后只留样本，避免 summary 膨胀
                seen, uniq = set(), []
                for e in errors:
                    if e not in seen:
                        seen.add(e)
                        uniq.append(e)
                failures[metric] = uniq[:5]

            # 过滤掉 NaN、None 和非数值（LLM 解析异常时可能产出字符串）
            valid_scores = [s for s in scores if isinstance(s, (int, float)) and not (isinstance(s, float) and np.isnan(s))]

            if valid_scores:
                summary["metrics_summary"][metric] = {
                    "mean": float(np.mean(valid_scores)),
                    "std": float(np.std(valid_scores)),
                    "min": float(np.min(valid_scores)),
                    "max": float(np.max(valid_scores)),
                    "median": float(np.median(valid_scores)),
                    "p25": float(np.percentile(valid_scores, 25)),
                    "p75": float(np.percentile(valid_scores, 75)),
                    "count": len(valid_scores),
                    # 分数来自有效计算的条数，failed_count 说明差额去哪了
                    "failed_count": len(errors),
                }

        if failures:
            summary["metric_errors"] = failures

        # 前端契约字段：metrics 为 metrics_summary 的别名；overall_score 为各指标均值的均值
        summary["metrics"] = summary["metrics_summary"]
        metric_means = [m["mean"] for m in summary["metrics_summary"].values() if m.get("count")]
        summary["overall_score"] = float(np.mean(metric_means)) if metric_means else 0.0

        return summary


def get_metric_engine(
    llm=None,
    embedding_model=None,
    metric_names: List[str] = None
) -> MetricEngine:
    """创建评估引擎"""
    metric_configs = []
    if metric_names:
        for name in metric_names:
            metric_configs.append({"metric_name": name})

    return MetricEngine(
        llm=llm,
        embedding_model=embedding_model,
        metric_configs=metric_configs
    )