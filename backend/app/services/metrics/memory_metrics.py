# 记忆评测指标（对齐 LoCoMo / LongMemEval 官方口径）
#
# - locomo_f1：LoCoMo 原版 token F1（小写、去标点、去冠词后按词算 P/R/F1）
# - memory_judge：LongMemEval 风格的 LLM yes/no judge（回答是否包含正确答案）
#   prompt 取自 LongMemEval 官方 evaluate_qa.py 的通用模板，可通过 params.template 覆盖
import asyncio
import re
import string
from typing import Any, Dict, List, Optional

from ...core.exceptions import format_error
from .base import BaseMetric, MetricResult


def _normalize_locomo(text: str) -> str:
    """LoCoMo 官方 normalize_answer：小写、去标点、去冠词 a/an/the、压缩空白"""
    lowered = (text or "").lower()
    lowered = lowered.translate(str.maketrans("", "", string.punctuation))
    lowered = re.sub(r"\b(a|an|the)\b", " ", lowered)
    return " ".join(lowered.split())


def _locomo_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_locomo(prediction).split()
    gt_tokens = _normalize_locomo(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)
    common = 0
    remaining = list(gt_tokens)
    for token in pred_tokens:
        if token in remaining:
            remaining.remove(token)
            common += 1
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


class LocomoF1(BaseMetric):
    """LoCoMo 官方 token F1"""

    name = "locomo_f1"
    display_name = "LoCoMo Token F1"
    category = "generation"
    framework = "custom"
    eval_stage = "result"

    requires_llm = False
    requires_embedding = False
    requires_ground_truth = True

    async def compute(
        self,
        question: str,
        answer: str,
        contexts: Optional[List[str]] = None,
        ground_truth: Optional[str] = None,
        **kwargs
    ) -> MetricResult:
        if not ground_truth:
            return MetricResult(score=0.0, error="缺少标准答案 (ground_truth)")
        score = _locomo_f1(answer or "", ground_truth)
        return MetricResult(
            score=float(score),
            details={
                "normalized_answer": _normalize_locomo(answer or ""),
                "normalized_ground_truth": _normalize_locomo(ground_truth),
            },
        )


DEFAULT_JUDGE_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate steps "
    "to get the correct answer, you should also answer yes. If the response only contains a subset "
    "of the information required by the answer, answer no.\n\n"
    "Question: {question}\n\n"
    "Correct Answer: {answer}\n\n"
    "Model Response: {response}\n\n"
    "Is the model response correct? Answer yes or no only."
)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content or "")


def _parse_yes_no(text: str) -> Optional[int]:
    lowered = (text or "").strip().lower()
    if not lowered:
        return None
    if re.search(r"\byes\b", lowered) and not re.search(r"\bno\b", lowered):
        return 1
    if re.search(r"\bno\b", lowered) and not re.search(r"\byes\b", lowered):
        return 0
    if lowered.startswith("yes"):
        return 1
    if lowered.startswith("no"):
        return 0
    return None


class MemoryJudgeCorrect(BaseMetric):
    """记忆问答 LLM Judge：回答是否包含标准答案（LongMemEval 风格 yes/no）"""

    name = "memory_judge"
    display_name = "记忆问答 Judge（含正确答案）"
    category = "generation"
    framework = "custom"
    eval_stage = "result"

    requires_llm = True
    requires_embedding = False
    requires_ground_truth = True

    def __init__(self, llm=None, embedding_model=None, params: Dict[str, Any] = None):
        super().__init__(params)
        self.llm = llm
        self.embedding_model = embedding_model

    async def compute(
        self,
        question: str,
        answer: str,
        contexts: Optional[List[str]] = None,
        ground_truth: Optional[str] = None,
        **kwargs
    ) -> MetricResult:
        if not ground_truth:
            return MetricResult(score=0.0, error="缺少标准答案 (ground_truth)")
        if not self.llm:
            return MetricResult(score=0.0, error="未配置 Judge LLM 模型")
        template = str(self.params.get("template") or DEFAULT_JUDGE_TEMPLATE)
        prompt = template.format(
            question=question or "",
            answer=ground_truth,
            response=answer or "",
        )
        try:
            raw = ""
            # 网关限流/过载时 judge 调用会 429/403/5xx；逐题重试比整条样本记 0 分可靠
            attempts = int(self.params.get("judge_retries") or 5)
            for attempt in range(attempts):
                try:
                    if hasattr(self.llm, "ainvoke"):
                        result = await self.llm.ainvoke(prompt)
                        raw = _content_to_text(getattr(result, "content", result))
                    elif hasattr(self.llm, "apredict"):
                        raw = _content_to_text(await self.llm.apredict(prompt))
                    else:
                        raw = _content_to_text(await self.llm(prompt))
                    break
                except Exception as exc:
                    text = format_error(exc)
                    retryable = any(
                        marker in text
                        for marker in ("429", "403", "500", "502", "503", "504", "overloaded", "Rate limit", "rate limit")
                    )
                    if retryable and attempt < attempts - 1:
                        await asyncio.sleep(min(2 ** attempt, 20))
                        continue
                    raise
        except Exception as exc:
            return MetricResult(score=0.0, error=f"Judge 调用失败: {exc}")

        verdict = _parse_yes_no(raw)
        if verdict is None:
            return MetricResult(
                score=0.0,
                error="Judge 返回无法解析为 yes/no",
                details={"judge_response": raw[:500]},
            )
        return MetricResult(
            score=float(verdict),
            details={"verdict": "yes" if verdict else "no", "judge_response": raw[:500]},
        )


MEMORY_METRICS = {
    "locomo_f1": LocomoF1,
    "memory_judge": MemoryJudgeCorrect,
}
