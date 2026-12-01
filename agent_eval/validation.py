"""Pre-run validation for cases, metrics and judge availability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from agent_eval.cases import EvalCase
from agent_eval.metrics import (
    CONVERSATIONAL_METRICS,
    LLM_METRICS,
    NO_LLM_METRICS,
    TRACE_METRICS,
)

IssueLevel = Literal["error", "warning"]
KNOWN_METRICS = LLM_METRICS | NO_LLM_METRICS


@dataclass
class ValidationIssue:
    level: IssueLevel
    zh: str
    en: str
    case_name: str | None = None
    metric: str | None = None

    def text(self, lang: str = "zh") -> str:
        message = self.en if lang == "en" else self.zh
        prefix = []
        if self.case_name:
            prefix.append(self.case_name)
        if self.metric:
            prefix.append(self.metric)
        return f"{' / '.join(prefix)}: {message}" if prefix else message


def validate_cases(
    cases: list[EvalCase],
    *,
    judge_available: bool = True,
    require_judge: bool = False,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen_ids: dict[str, str] = {}

    for case in cases:
        if not case.id:
            issues.append(
                ValidationIssue(
                    "error",
                    "缺少稳定的 Case ID。",
                    "Missing stable Case ID.",
                    case_name=case.name,
                )
            )
        elif case.id in seen_ids:
            issues.append(
                ValidationIssue(
                    "error",
                    f"Case ID 与 {seen_ids[case.id]} 重复。",
                    f"Case ID duplicates {seen_ids[case.id]}.",
                    case_name=case.name,
                )
            )
        else:
            seen_ids[case.id] = case.name

        if not case.input.strip() and not case.conversation:
            issues.append(
                ValidationIssue(
                    "error",
                    "输入不能为空。",
                    "Input must not be empty.",
                    case_name=case.name,
                )
            )
        if case.is_multi_turn:
            if len(case.user_turns) < 2:
                issues.append(
                    ValidationIssue(
                        "error",
                        "多轮会话至少需要 2 个用户轮次。",
                        "A multi-turn conversation requires at least 2 user turns.",
                        case_name=case.name,
                    )
                )
            issues.append(
                ValidationIssue(
                    "warning",
                    "多轮用例需要 Agent 实现 run_conversation(queries) 或 "
                    "run_turn(query, conversation_id=...)；只有 run(query) 时"
                    "各轮不会共享会话。",
                    "Multi-turn cases should implement run_conversation(queries) "
                    "or run_turn(query, conversation_id=...). With only run(query), "
                    "turns do not share a conversation session.",
                    case_name=case.name,
                )
            )
        if not case.metrics:
            issues.append(
                ValidationIssue(
                    "error",
                    "至少配置一个指标。",
                    "Configure at least one metric.",
                    case_name=case.name,
                )
            )

        for spec in case.metrics:
            metric = spec.name
            if metric not in KNOWN_METRICS:
                issues.append(
                    ValidationIssue(
                        "error",
                        "未知指标。",
                        "Unknown metric.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
                continue

            if metric in CONVERSATIONAL_METRICS and not case.is_multi_turn:
                issues.append(
                    ValidationIssue(
                        "error",
                        "会话指标必须用于包含 conversation 的多轮用例。",
                        "Conversation metrics require a case with conversation turns.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if case.is_multi_turn and metric not in CONVERSATIONAL_METRICS:
                issues.append(
                    ValidationIssue(
                        "error",
                        "单轮指标不能直接评测整段多轮会话；"
                        "请改用 knowledge_retention / conversation_completeness "
                        "等会话指标。",
                        "Single-turn metrics cannot evaluate a whole conversation; "
                        "use a conversational metric such as knowledge_retention "
                        "or conversation_completeness.",
                        case_name=case.name,
                        metric=metric,
                    )
                )

            if metric in LLM_METRICS:
                if require_judge and not judge_available:
                    issues.append(
                        ValidationIssue(
                            "error",
                            "LLM 指标需要评测模型 Key。",
                            "LLM metrics require a judge API key.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )
                if spec.repeats == 1:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            "Judge 只跑一次，分数可能有波动；稳定性要求高时建议 repeats >= 3。",
                            "The judge runs once, so scores may fluctuate; "
                            "use repeats >= 3 when stability matters.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )

            if metric == "exact_match" and not case.expected_output:
                issues.append(
                    ValidationIssue(
                        "error",
                        "exact_match 需要 expected_output。",
                        "exact_match requires expected_output.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric == "pattern_match" and not spec.params.get("pattern"):
                issues.append(
                    ValidationIssue(
                        "error",
                        "pattern_match 缺少 params.pattern。",
                        "pattern_match requires params.pattern.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric == "hallucination" and not case.context:
                issues.append(
                    ValidationIssue(
                        "error",
                        "hallucination 需要事实上下文 context。",
                        "hallucination requires ground-truth context.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric in {"contextual_precision", "contextual_recall"}:
                if not case.expected_output:
                    issues.append(
                        ValidationIssue(
                            "error",
                            f"{metric} 需要 expected_output。",
                            f"{metric} requires expected_output.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )
                if not case.retrieval_context:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            "用例未提供 retrieval_context；运行时需要 Agent 返回检索上下文。",
                            "No retrieval_context in the case; the Agent must "
                            "provide it at runtime.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )
            if metric in {"faithfulness", "contextual_relevancy"} and not case.retrieval_context:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "用例未提供 retrieval_context；需要 Agent 在运行时返回。",
                        "No retrieval_context in the case; it must come from the Agent.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric == "tool_correctness":
                if not case.expected_tools:
                    issues.append(
                        ValidationIssue(
                            "error",
                            "tool_correctness 需要 expected_tools。",
                            "tool_correctness requires expected_tools.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )
                if not case.available_tools:
                    issues.append(
                        ValidationIssue(
                            "warning",
                            "未配置 available_tools，工具选择评估会受限。",
                            "No available_tools configured; tool-selection "
                            "evaluation will be limited.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )
            if metric in TRACE_METRICS:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "轨迹指标需要 Agent 适配器返回 trajectory/trace。",
                        "Trajectory metrics require the Agent adapter to return "
                        "trajectory/trace.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric in {"plan_adherence", "plan_quality"}:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "计划类指标只有在轨迹包含计划/推理步骤时才有意义。",
                        "Plan metrics are meaningful only when the trace "
                        "contains plan/reasoning steps.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric == "role_adherence" and not case.chatbot_role:
                issues.append(
                    ValidationIssue(
                        "error",
                        "role_adherence 需要 chatbot_role。",
                        "role_adherence requires chatbot_role.",
                        case_name=case.name,
                        metric=metric,
                    )
                )
            if metric == "topic_adherence":
                topics = spec.params.get("relevant_topics")
                if not isinstance(topics, list) or not topics:
                    issues.append(
                        ValidationIssue(
                            "error",
                            "topic_adherence 需要 params.relevant_topics 非空列表。",
                            "topic_adherence requires a non-empty "
                            "params.relevant_topics list.",
                            case_name=case.name,
                            metric=metric,
                        )
                    )
            if (
                metric == "conversation_completeness"
                and not case.expected_outcome
            ):
                issues.append(
                    ValidationIssue(
                        "warning",
                        "未填写 expected_outcome，完整性评测会缺少明确目标。",
                        "No expected_outcome configured; completeness evaluation "
                        "has no explicit target.",
                        case_name=case.name,
                        metric=metric,
                    )
                )

    return issues


def errors(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    return [issue for issue in issues if issue.level == "error"]


def warnings(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    return [issue for issue in issues if issue.level == "warning"]
