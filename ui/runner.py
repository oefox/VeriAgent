"""Run cases for the UI and return structured results."""

from __future__ import annotations

import time
from statistics import fmean, median, pvariance
from typing import Any, Callable

from agent_eval.agent import Agent
from agent_eval.cases import EvalCase
from agent_eval.harness import AgentHarness
from agent_eval.metrics import TRACE_METRICS, build_metric

ProgressCallback = Callable[[int, int, str], None]


class RunCancelled(Exception):
    """Raised when a user requests cancellation between steps."""


def run_cases(
    cases: list[EvalCase],
    agent: Agent,
    judge_model: Any = None,
    progress_cb: ProgressCallback | None = None,
    cancel_event: Any = None,
    case_done_cb: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    harness = AgentHarness(agent)
    results: list[dict[str, Any]] = []
    total = len(cases)

    for index, case in enumerate(cases, start=1):
        if cancel_event is not None and cancel_event.is_set():
            raise RunCancelled("用户取消了任务")
        if progress_cb:
            progress_cb(index - 1, total, f"开始：{case.name}")
        started = time.perf_counter()
        agent_error: str | None = None
        execution = None
        test_case = None
        try:
            execution = harness.execute_case(case)
            test_case = execution.test_case
        except Exception as exc:
            agent_error = f"{type(exc).__name__}: {exc}"

        metric_rows: list[dict[str, Any]] = []
        if test_case is not None:
            if not case.metrics:
                metric_rows.append(
                    {
                        "metric": "config",
                        "score": None,
                        "threshold": None,
                        "success": False,
                        "reason": None,
                        "error": "该用例没有配置指标",
                        "repeats": 0,
                        "aggregate": None,
                        "repeat_scores": [],
                        "variance": None,
                        "elapsed": 0.0,
                    }
                )
            for spec in case.metrics:
                if cancel_event is not None and cancel_event.is_set():
                    raise RunCancelled("用户取消了任务")
                metric_started = time.perf_counter()
                if spec.name in TRACE_METRICS and not getattr(
                    test_case, "_trace_dict", None
                ):
                    metric_rows.append(
                        {
                            "metric": spec.name,
                            "score": None,
                            "threshold": spec.threshold,
                            "success": False,
                            "reason": None,
                            "error": (
                                "该指标需要轨迹数据，但 Agent 没有返回 "
                                "trajectory/trace。请检查适配器的轨迹采集配置。"
                            ),
                            "repeats": spec.repeats,
                            "aggregate": spec.aggregate,
                            "repeat_scores": [],
                            "variance": None,
                            "elapsed": 0.0,
                        }
                    )
                    continue
                try:
                    repeat_scores = []
                    reasons = []
                    repeat_errors = []
                    for _ in range(spec.repeats):
                        metric = build_metric(
                            spec,
                            judge_model=judge_model,
                            available_tools=case.available_tools,
                        )
                        score = metric.measure(
                            test_case, _show_indicator=False
                        )
                        if score is None:
                            score = getattr(metric, "score", None)
                        if score is not None:
                            repeat_scores.append(float(score))
                        reason = getattr(metric, "reason", None)
                        if reason:
                            reasons.append(str(reason))
                        if score is None:
                            repeat_errors.append(
                                "metric returned no score"
                            )
                    if not repeat_scores:
                        raise RuntimeError(
                            "; ".join(repeat_errors)
                            or "metric returned no score"
                        )
                    numeric_score = (
                        median(repeat_scores)
                        if spec.aggregate == "median"
                        else fmean(repeat_scores)
                    )
                    variance = (
                        pvariance(repeat_scores)
                        if len(repeat_scores) > 1
                        else 0.0
                    )
                    success = numeric_score >= spec.threshold
                    unique_reasons = list(dict.fromkeys(reasons))
                    metric_rows.append(
                        {
                            "metric": spec.name,
                            "score": numeric_score,
                            "threshold": spec.threshold,
                            "success": bool(success),
                            "reason": " | ".join(unique_reasons) or None,
                            "error": (
                                "; ".join(repeat_errors)
                                if repeat_errors
                                else None
                            ),
                            "repeats": spec.repeats,
                            "aggregate": spec.aggregate,
                            "repeat_scores": repeat_scores,
                            "variance": variance,
                            "elapsed": round(
                                time.perf_counter() - metric_started, 3
                            ),
                        }
                    )
                except RunCancelled:
                    raise
                except Exception as exc:
                    metric_rows.append(
                        {
                            "metric": spec.name,
                            "score": None,
                            "threshold": spec.threshold,
                            "success": False,
                            "reason": None,
                            "error": f"{type(exc).__name__}: {exc}",
                            "repeats": spec.repeats,
                            "aggregate": spec.aggregate,
                            "repeat_scores": [],
                            "variance": None,
                            "elapsed": round(
                                time.perf_counter() - metric_started, 3
                            ),
                        }
                    )
        else:
            metric_rows.append(
                {
                    "metric": "agent.run",
                    "score": None,
                    "threshold": None,
                    "success": False,
                    "reason": None,
                    "error": agent_error,
                    "repeats": 0,
                    "aggregate": None,
                    "repeat_scores": [],
                    "variance": None,
                    "elapsed": 0.0,
                }
            )

        case_success = (
            agent_error is None
            and bool(metric_rows)
            and all(row["success"] for row in metric_rows)
        )
        case_result = {
                "case_id": case.id,
                "name": case.name,
                "input": case.input,
                "case_snapshot": case.model_dump(mode="json"),
                "actual_output": (
                    execution.actual_output if execution is not None else None
                ),
                "expected_output": case.expected_output,
                "expected_outcome": case.expected_outcome,
                "mode": "multi_turn" if case.is_multi_turn else "single_turn",
                "conversation": (
                    execution.conversation if execution is not None else []
                ),
                "adapter_mode": (
                    execution.adapter_mode if execution is not None else None
                ),
                "adapter_warning": (
                    execution.adapter_warning
                    if execution is not None
                    else None
                ),
                "success": case_success,
                "agent_error": agent_error,
                "metrics": metric_rows,
                "trace": (
                    execution.trace if execution is not None else None
                ),
                "trajectory": (
                    execution.trajectory
                    if execution is not None
                    else []
                ),
                "metadata": (
                    execution.metadata
                    if execution is not None
                    else {}
                ),
                "elapsed": round(time.perf_counter() - started, 3),
        }
        results.append(case_result)
        if case_done_cb:
            case_done_cb(case_result)
        if progress_cb:
            progress_cb(index, total, f"完成：{case.name}")

    return results
