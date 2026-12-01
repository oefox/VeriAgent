"""Pre-run validation tests."""

from __future__ import annotations

from agent_eval.cases import EvalCase, MetricSpec
from agent_eval.validation import errors, validate_cases, warnings


def test_missing_metric_parameters_are_errors():
    case = EvalCase(
        id="case-a",
        name="A",
        input="question",
        metrics=[
            MetricSpec(name="pattern_match", threshold=1.0),
            MetricSpec(name="exact_match", threshold=1.0),
            MetricSpec(name="tool_correctness", threshold=0.8),
        ],
    )
    issues = validate_cases([case], judge_available=False, require_judge=False)
    messages = [issue.text("zh") for issue in errors(issues)]
    assert any("params.pattern" in message for message in messages)
    assert any("expected_output" in message for message in messages)
    assert any("expected_tools" in message for message in messages)


def test_judge_and_trace_requirements():
    case = EvalCase(
        id="case-b",
        name="B",
        input="question",
        retrieval_context=["source"],
        metrics=[
            MetricSpec(name="answer_relevancy", threshold=0.7),
            MetricSpec(name="agent_loop_detection", threshold=0.8),
        ],
    )
    issues = validate_cases(
        [case], judge_available=False, require_judge=True
    )
    assert any(
        "API key" in issue.text("en") for issue in errors(issues)
    )
    assert any(
        "trajectory" in issue.text("en") for issue in warnings(issues)
    )


def test_duplicate_case_ids_are_rejected():
    cases = [
        EvalCase(
            id="same",
            name="A",
            input="a",
            metrics=[MetricSpec(name="exact_match")],
            expected_output="a",
        ),
        EvalCase(
            id="same",
            name="B",
            input="b",
            metrics=[MetricSpec(name="exact_match")],
            expected_output="b",
        ),
    ]
    issues = validate_cases(cases)
    assert any("重复" in issue.text("zh") for issue in errors(issues))
