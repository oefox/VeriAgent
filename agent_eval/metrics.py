"""按名字构建 DeepEval 指标；LLM 类指标需要传入裁判模型。"""

from __future__ import annotations

from typing import Any

from deepeval.metrics import (
    AgentLoopDetectionMetric,
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    ConversationCompletenessMetric,
    ExactMatchMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    KnowledgeRetentionMetric,
    PatternMatchMetric,
    PlanAdherenceMetric,
    PlanQualityMetric,
    RoleAdherenceMetric,
    StepEfficiencyMetric,
    SummarizationMetric,
    TaskCompletionMetric,
    TopicAdherenceMetric,
    ToolCorrectnessMetric,
    TurnRelevancyMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ToolCall, ToolCallParams

from .cases import MetricSpec

NO_LLM_METRICS = {"exact_match", "pattern_match", "agent_loop_detection"}
CONVERSATIONAL_METRICS = {
    "knowledge_retention",
    "conversation_completeness",
    "role_adherence",
    "topic_adherence",
    "turn_relevancy",
}
LLM_METRICS = {
    "answer_relevancy",
    "faithfulness",
    "hallucination",
    "contextual_relevancy",
    "contextual_precision",
    "contextual_recall",
    "summarization",
    "task_completion",
    "tool_correctness",
    "step_efficiency",
    "plan_adherence",
    "plan_quality",
} | CONVERSATIONAL_METRICS
TRACE_METRICS = {
    "agent_loop_detection",
    "step_efficiency",
    "plan_adherence",
    "plan_quality",
}


def _require_llm(judge_model: Any, name: str) -> None:
    if judge_model is None:
        raise RuntimeError(
            f"指标 '{name}' 需要 LLM 裁判模型，但未配置 API Key。"
            "请在 .env 中设置 EVAL_PROVIDER / EVAL_API_KEY / EVAL_MODEL，"
            "或把 EVAL_PROVIDER 设为 none 以只跑离线冒烟用例。"
        )


def _eval_params(values: list[Any]) -> list[ToolCallParams]:
    result = []
    for value in values:
        if isinstance(value, ToolCallParams):
            result.append(value)
        elif isinstance(value, str):
            result.append(ToolCallParams[value.upper()])
        else:
            raise ValueError(f"无法识别的 tool_correctness 参数: {value!r}")
    return result


def build_metric(
    spec: MetricSpec,
    judge_model: DeepEvalBaseLLM | None = None,
    available_tools: list[ToolCall] | None = None,
):
    name = spec.name
    threshold = spec.threshold
    params = spec.params or {}

    if name == "exact_match":
        return ExactMatchMetric(threshold=threshold)

    if name == "pattern_match":
        return PatternMatchMetric(
            pattern=params["pattern"],
            ignore_case=bool(params.get("ignore_case", False)),
            threshold=threshold,
        )

    if name == "answer_relevancy":
        _require_llm(judge_model, name)
        return AnswerRelevancyMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "faithfulness":
        _require_llm(judge_model, name)
        return FaithfulnessMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "hallucination":
        _require_llm(judge_model, name)
        return HallucinationMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "contextual_relevancy":
        _require_llm(judge_model, name)
        return ContextualRelevancyMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "contextual_precision":
        _require_llm(judge_model, name)
        return ContextualPrecisionMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "contextual_recall":
        _require_llm(judge_model, name)
        return ContextualRecallMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "summarization":
        _require_llm(judge_model, name)
        return SummarizationMetric(
            threshold=threshold,
            model=judge_model,
            include_reason=True,
            assessment_questions=params.get("assessment_questions"),
        )

    if name == "task_completion":
        _require_llm(judge_model, name)
        return TaskCompletionMetric(
            threshold=threshold,
            task=params.get("task"),
            model=judge_model,
            include_reason=True,
        )

    if name == "tool_correctness":
        _require_llm(judge_model, name)
        return ToolCorrectnessMetric(
            available_tools=available_tools,
            threshold=threshold,
            evaluation_params=_eval_params(params.get("evaluation_params", [])),
            model=judge_model,
            include_reason=True,
            should_exact_match=bool(params.get("should_exact_match", False)),
            should_consider_ordering=bool(
                params.get("should_consider_ordering", False)
            ),
        )

    if name == "agent_loop_detection":
        return AgentLoopDetectionMetric(
            threshold=threshold,
            repetition_threshold=int(params.get("repetition_threshold", 3)),
            similarity_threshold=float(
                params.get("similarity_threshold", 0.85)
            ),
            check_tool_repetition=bool(
                params.get("check_tool_repetition", True)
            ),
            check_reasoning_stagnation=bool(
                params.get("check_reasoning_stagnation", True)
            ),
            check_call_graph_cycles=bool(
                params.get("check_call_graph_cycles", True)
            ),
            include_reason=True,
        )

    if name == "step_efficiency":
        _require_llm(judge_model, name)
        return StepEfficiencyMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "plan_adherence":
        _require_llm(judge_model, name)
        return PlanAdherenceMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "plan_quality":
        _require_llm(judge_model, name)
        return PlanQualityMetric(
            threshold=threshold, model=judge_model, include_reason=True
        )

    if name == "knowledge_retention":
        _require_llm(judge_model, name)
        return KnowledgeRetentionMetric(
            threshold=threshold,
            model=judge_model,
            include_reason=True,
            strict_mode=bool(params.get("strict_mode", False)),
        )

    if name == "conversation_completeness":
        _require_llm(judge_model, name)
        return ConversationCompletenessMetric(
            threshold=threshold,
            model=judge_model,
            include_reason=True,
            strict_mode=bool(params.get("strict_mode", False)),
            window_size=int(params.get("window_size", 3)),
        )

    if name == "role_adherence":
        _require_llm(judge_model, name)
        return RoleAdherenceMetric(
            threshold=threshold,
            model=judge_model,
            include_reason=True,
            strict_mode=bool(params.get("strict_mode", False)),
        )

    if name == "topic_adherence":
        _require_llm(judge_model, name)
        return TopicAdherenceMetric(
            relevant_topics=list(params.get("relevant_topics") or []),
            threshold=threshold,
            model=judge_model,
            include_reason=True,
            strict_mode=bool(params.get("strict_mode", False)),
        )

    if name == "turn_relevancy":
        _require_llm(judge_model, name)
        return TurnRelevancyMetric(
            threshold=threshold,
            model=judge_model,
            include_reason=True,
            strict_mode=bool(params.get("strict_mode", False)),
            window_size=int(params.get("window_size", 10)),
        )

    raise ValueError(
        f"未知指标: {name!r}，可用指标: "
        f"{sorted(NO_LLM_METRICS | LLM_METRICS)}"
    )
