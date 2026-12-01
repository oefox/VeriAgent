"""Structured runner tests for snapshots and repeated metrics."""

from __future__ import annotations

from agent_eval.agent import DemoAgent
from agent_eval.cases import EvalCase, MetricSpec
import ui.runner as runner_module
from ui.runner import run_cases


def test_runner_saves_snapshot_and_aggregates_repeats():
    case = EvalCase(
        id="math-id",
        name="计算精确匹配",
        input="1+1等于几",
        expected_output="2",
        metrics=[
            MetricSpec(
                name="exact_match",
                threshold=1.0,
                repeats=3,
                aggregate="median",
            )
        ],
    )
    results = run_cases([case], DemoAgent(), None)
    result = results[0]
    metric = result["metrics"][0]

    assert result["case_id"] == "math-id"
    assert result["case_snapshot"]["id"] == "math-id"
    assert metric["repeats"] == 3
    assert metric["aggregate"] == "median"
    assert metric["repeat_scores"] == [1.0, 1.0, 1.0]
    assert metric["variance"] == 0.0
    assert result["success"] is True


def test_runner_aggregates_judge_repeats(monkeypatch):
    scores = iter([0.4, 0.7, 0.9])

    class VaryingMetric:
        def measure(self, test_case, _show_indicator=False):
            self.score = next(scores)
            self.reason = "varying"
            return None

    monkeypatch.setattr(
        runner_module,
        "build_metric",
        lambda *args, **kwargs: VaryingMetric(),
    )
    case = EvalCase(
        id="varying",
        name="varying",
        input="1+1等于几",
        metrics=[
            MetricSpec(
                name="answer_relevancy",
                threshold=0.7,
                repeats=3,
                aggregate="median",
            )
        ],
    )
    metric = run_cases([case], DemoAgent(), None)[0]["metrics"][0]
    assert metric["repeat_scores"] == [0.4, 0.7, 0.9]
    assert metric["score"] == 0.7
    assert metric["success"] is True
    assert metric["variance"] > 0
