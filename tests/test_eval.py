"""LLM 评测测试：需要配置裁判模型，否则整组跳过。"""

from __future__ import annotations

from pathlib import Path

import pytest
from deepeval import assert_test

from agent_eval.agent import DemoAgent
from agent_eval.cases import load_cases
from agent_eval.config import get_settings
from agent_eval.harness import AgentHarness
from agent_eval.metrics import build_metric

_ROOT = Path(__file__).resolve().parent.parent
_SETTINGS = get_settings()
_CASES = load_cases(_ROOT / _SETTINGS.cases_dir / _SETTINGS.eval_cases_file)


@pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
def test_eval_case(judge_model, case):
    test_case = AgentHarness(DemoAgent()).run_case(case)
    metrics = [
        build_metric(spec, judge_model=judge_model, available_tools=case.available_tools)
        for spec in case.metrics
    ]
    assert_test(test_case, metrics)
