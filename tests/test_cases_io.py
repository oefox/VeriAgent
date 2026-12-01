"""Case table round-trip preserves IDs, context and repeat settings."""

from __future__ import annotations

from agent_eval.cases import EvalCase, MetricSpec
from ui.cases_io import cases_to_rows, rows_to_cases


def test_case_table_roundtrip():
    case = EvalCase(
        id="case-123",
        name="A",
        input="hello",
        context=["ground truth"],
        metrics=[
            MetricSpec(
                name="answer_relevancy",
                threshold=0.7,
                repeats=3,
                aggregate="mean",
            )
        ],
    )
    rows = cases_to_rows([case])
    parsed, errors = rows_to_cases(rows)
    assert errors == []
    assert parsed[0].id == "case-123"
    assert parsed[0].context == ["ground truth"]
    assert parsed[0].metrics[0].repeats == 3
    assert parsed[0].metrics[0].aggregate == "mean"
