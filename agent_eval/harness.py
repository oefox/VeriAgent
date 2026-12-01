"""把 Agent 的输出装配成 DeepEval 可评测的 LLMTestCase。"""

from __future__ import annotations

from deepeval.test_case import LLMTestCase

from .agent import Agent, AgentResult
from .cases import EvalCase
from .trajectory import build_trace


class AgentHarness:
    def __init__(self, agent: Agent):
        self.agent = agent

    def run_case(self, case: EvalCase) -> LLMTestCase:
        result = self.agent.run(case.input)
        if isinstance(result, str):
            result = AgentResult(output=result)

        metadata = dict(case.tags and {"tags": case.tags} or {})
        metadata.update(result.metadata or {})

        test_case = LLMTestCase(
            input=case.input,
            actual_output=result.output,
            expected_output=case.expected_output,
            context=case.context or None,
            retrieval_context=result.retrieval_context
            or case.retrieval_context
            or None,
            tools_called=result.tools_called or None,
            expected_tools=case.expected_tools or None,
            name=case.name,
            metadata=metadata or None,
        )
        trace = result.trace
        if trace is None and result.trajectory:
            trace = build_trace(
                case.input,
                result.output,
                result.trajectory,
                getattr(self.agent, "name", "agent"),
            )
        if trace:
            test_case._trace_dict = trace
        return test_case

    def run_cases(self, cases: list[EvalCase]) -> list[LLMTestCase]:
        return [self.run_case(case) for case in cases]
