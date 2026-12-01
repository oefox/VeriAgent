"""离线轨迹回归：验证 AgentResult.trajectory 能挂到 LLMTestCase 并被指标读取。"""

from __future__ import annotations

from pathlib import Path

import pytest
from deepeval import assert_test

from agent_eval.agent import DemoAgent
from agent_eval.cases import load_cases
from agent_eval.harness import AgentHarness
from agent_eval.metrics import build_metric
from agent_eval.trajectory import flatten_trace

_ROOT = Path(__file__).resolve().parent.parent
_CASES = load_cases(_ROOT / "testcases" / "trajectory_smoke.yaml")


@pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
def test_trajectory_smoke(case):
    test_case = AgentHarness(DemoAgent()).run_case(case)

    assert test_case._trace_dict is not None
    rows = flatten_trace(test_case._trace_dict)
    assert len(rows) == 4
    assert rows[0]["类型"] == "agent"
    assert any(row["类型"] == "tool" for row in rows)

    metrics = [build_metric(spec) for spec in case.metrics]
    assert_test(test_case, metrics)
