"""把 Agent 的单轮/多轮输出装配成 DeepEval 可评测的 TestCase。"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from uuid import uuid4

from deepeval.test_case import ConversationalTestCase, LLMTestCase, Turn

from .agent import Agent, AgentResult
from .cases import EvalCase
from .trajectory import build_trace, flatten_trace


@dataclass
class CaseExecution:
    """Executor output kept outside the DeepEval test case for UI/history."""

    test_case: LLMTestCase | ConversationalTestCase
    actual_output: str
    conversation: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    trace: dict[str, Any] | None = None
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    adapter_mode: str = "run"
    adapter_warning: str | None = None


def _normalize_result(result: AgentResult | str) -> AgentResult:
    if isinstance(result, str):
        return AgentResult(output=result)
    if not isinstance(result, AgentResult):
        raise TypeError(
            "Agent must return AgentResult or str; "
            f"received {type(result).__name__}"
        )
    return result


def _result_trace(
    result: AgentResult, query: str, agent_name: str
) -> dict[str, Any] | None:
    if result.trace is not None:
        return result.trace
    if result.trajectory:
        return build_trace(query, result.output, result.trajectory, agent_name)
    return None


def _tool_dict(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        return dict(tool)
    if hasattr(tool, "model_dump"):
        return tool.model_dump(mode="json")
    return {"value": str(tool)}


def _result_trajectory(
    result: AgentResult, trace: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if result.trajectory:
        return result.trajectory
    return flatten_trace(trace) if trace else []


class AgentHarness:
    def __init__(self, agent: Agent):
        self.agent = agent

    def execute_case(self, case: EvalCase) -> CaseExecution:
        if case.is_multi_turn:
            return self._run_conversation(case)
        return self._run_single(case)

    def _run_single(self, case: EvalCase) -> CaseExecution:
        result = self.agent.run(case.input)
        result = _normalize_result(result)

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
        trace = _result_trace(
            result,
            case.input,
            getattr(self.agent, "name", "agent"),
        )
        if trace:
            test_case._trace_dict = trace
        return CaseExecution(
            test_case=test_case,
            actual_output=result.output,
            metadata=metadata,
            trace=trace,
            trajectory=_result_trajectory(result, trace),
            adapter_mode="run",
        )

    def _run_conversation(self, case: EvalCase) -> CaseExecution:
        queries = list(case.user_turns)
        conversation_id = (
            f"{case.id or 'conversation'}-{uuid4().hex[:12]}"
        )
        adapter_warning = None
        batch_started = perf_counter()

        if callable(getattr(self.agent, "run_conversation", None)):
            adapter_mode = "run_conversation"
            raw_results = self.agent.run_conversation(queries)
            results = [_normalize_result(result) for result in raw_results]
            batch_elapsed_ms = (
                perf_counter() - batch_started
            ) * 1000 / max(len(queries), 1)
            latencies = [batch_elapsed_ms] * len(results)
        elif callable(getattr(self.agent, "run_turn", None)):
            adapter_mode = "run_turn"
            results = []
            latencies = []
            for query in queries:
                turn_started = perf_counter()
                result = self.agent.run_turn(
                    query, conversation_id=conversation_id
                )
                results.append(_normalize_result(result))
                latencies.append(
                    (perf_counter() - turn_started) * 1000
                )
        else:
            adapter_mode = "run-fallback"
            adapter_warning = (
                "The Agent only implements run(query); the platform called it "
                "without a shared conversation session. Memory metrics may "
                "fail. Implement run_conversation(queries) or "
                "run_turn(query, conversation_id=...)."
            )
            results = []
            latencies = []
            for query in queries:
                turn_started = perf_counter()
                results.append(_normalize_result(self.agent.run(query)))
                latencies.append(
                    (perf_counter() - turn_started) * 1000
                )

        if len(results) != len(queries):
            raise ValueError(
                "Agent conversation adapter returned "
                f"{len(results)} result(s) for {len(queries)} user turn(s)."
            )

        turns: list[Turn] = []
        conversation: list[dict[str, Any]] = []
        last_trace = None
        last_trajectory: list[dict[str, Any]] = []
        agent_name = getattr(self.agent, "name", "agent")
        for index, (query, result, latency_ms) in enumerate(
            zip(queries, results, latencies), start=1
        ):
            user_metadata = {
                "turn_index": index,
                "conversation_id": conversation_id,
            }
            assistant_metadata = {
                "turn_index": index,
                "conversation_id": conversation_id,
                **(result.metadata or {}),
            }
            turns.append(
                Turn(
                    role="user",
                    content=query,
                    metadata=user_metadata,
                )
            )
            turns.append(
                Turn(
                    role="assistant",
                    content=result.output,
                    latency_ms=latency_ms,
                    retrieval_context=result.retrieval_context or None,
                    tools_called=result.tools_called or None,
                    metadata=assistant_metadata,
                )
            )
            trace = _result_trace(result, query, agent_name)
            last_trace = trace or last_trace
            trajectory = _result_trajectory(result, trace)
            last_trajectory = trajectory or last_trajectory
            conversation.extend(
                [
                    {
                        "turn": index,
                        "role": "user",
                        "content": query,
                    },
                    {
                        "turn": index,
                        "role": "assistant",
                        "content": result.output,
                        "retrieval_context": result.retrieval_context,
                        "tools_called": [
                            _tool_dict(tool) for tool in result.tools_called
                        ],
                        "metadata": result.metadata,
                        "trace": trace,
                        "trajectory": trajectory,
                        "latency_ms": round(latency_ms, 3),
                        "latency_scope": (
                            "batch_average"
                            if adapter_mode == "run_conversation"
                            else "per_turn"
                        ),
                    },
                ]
            )

        metadata = {
            "tags": case.tags,
            "conversation_id": conversation_id,
            "adapter_mode": adapter_mode,
        }
        test_case = ConversationalTestCase(
            turns=turns,
            scenario=case.scenario,
            context=case.context or None,
            name=case.name,
            user_description=case.user_description,
            expected_outcome=case.expected_outcome,
            chatbot_role=case.chatbot_role,
            expected_tools=case.expected_tools or None,
            metadata=metadata,
            tags=case.tags or None,
        )
        if last_trace:
            test_case._trace_dict = last_trace
        return CaseExecution(
            test_case=test_case,
            actual_output=results[-1].output,
            conversation=conversation,
            metadata=metadata,
            trace=last_trace,
            trajectory=last_trajectory,
            adapter_mode=adapter_mode,
            adapter_warning=adapter_warning,
        )

    def run_case(
        self, case: EvalCase
    ) -> LLMTestCase | ConversationalTestCase:
        return self.execute_case(case).test_case

    def run_cases(
        self, cases: list[EvalCase]
    ) -> list[LLMTestCase | ConversationalTestCase]:
        return [self.run_case(case) for case in cases]
