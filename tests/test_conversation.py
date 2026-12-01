"""Multi-turn memory evaluation tests that do not call a judge model."""

from __future__ import annotations

from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import ConversationalTestCase

from agent_eval.agent import AgentResult
from agent_eval.cases import EvalCase, MetricSpec
from agent_eval.harness import AgentHarness
from agent_eval.metrics import (
    ConversationCompletenessMetric,
    KnowledgeRetentionMetric,
    RoleAdherenceMetric,
    TopicAdherenceMetric,
    TurnRelevancyMetric,
    build_metric,
)
from agent_eval.validation import errors, validate_cases
from ui.cases_io import cases_to_rows, rows_to_cases


class MemoryAgent:
    name = "memory-agent"

    def run_conversation(self, queries: list[str]) -> list[AgentResult]:
        assert queries == ["My name is Alex.", "What is my name?"]
        return [
            AgentResult(
                output="Nice to meet you, Alex.",
                metadata={"thread_id": "one-thread"},
            ),
            AgentResult(
                output="Your name is Alex.",
                metadata={"thread_id": "one-thread"},
            ),
        ]


class TurnAgent:
    name = "turn-agent"

    def __init__(self) -> None:
        self.conversation_ids: list[str] = []

    def run(self, query: str) -> AgentResult:
        return AgentResult(output=query)

    def run_turn(
        self, query: str, conversation_id: str
    ) -> AgentResult:
        self.conversation_ids.append(conversation_id)
        return AgentResult(output=query)


class DummyJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self) -> str:
        return "dummy-judge"

    def generate(self, prompt: str, schema=None):
        return "{}"

    async def a_generate(self, prompt: str, schema=None):
        return "{}"


def memory_case() -> EvalCase:
    return EvalCase(
        id="memory-name-001",
        name="Name memory",
        scenario="The user supplies a name in the first turn.",
        chatbot_role="A helpful assistant",
        user_description="A user testing conversation memory",
        expected_outcome="The assistant recalls Alex in the second turn.",
        conversation=["My name is Alex.", "What is my name?"],
        metrics=[
            MetricSpec(
                name="knowledge_retention",
                threshold=0.8,
                repeats=3,
            ),
            MetricSpec(
                name="conversation_completeness",
                threshold=0.7,
                repeats=3,
            ),
        ],
    )


def test_harness_builds_conversational_test_case():
    execution = AgentHarness(MemoryAgent()).execute_case(memory_case())

    assert isinstance(execution.test_case, ConversationalTestCase)
    assert execution.test_case.name == "Name memory"
    assert [turn.role for turn in execution.test_case.turns] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert execution.test_case.turns[-1].content == "Your name is Alex."
    assert execution.actual_output == "Your name is Alex."
    assert execution.adapter_mode == "run_conversation"
    assert {
        item["metadata"]["thread_id"]
        for item in execution.conversation
        if item["role"] == "assistant"
    } == {"one-thread"}


def test_run_turn_reuses_one_conversation_id():
    agent = TurnAgent()
    execution = AgentHarness(agent).execute_case(memory_case())

    assert len(agent.conversation_ids) == 2
    assert len(set(agent.conversation_ids)) == 1
    assert execution.adapter_mode == "run_turn"


def test_stateless_agent_fallback_is_reported():
    class StatelessAgent:
        name = "stateless"

        def run(self, query: str) -> AgentResult:
            return AgentResult(output=query)

    execution = AgentHarness(StatelessAgent()).execute_case(memory_case())

    assert execution.adapter_mode == "run-fallback"
    assert "without a shared conversation session" in (
        execution.adapter_warning or ""
    )


def test_conversation_metric_factory_and_validation():
    judge = DummyJudge()
    case = memory_case()
    issues = validate_cases([case])
    assert not errors(issues)

    metrics = [
        build_metric(MetricSpec(name="knowledge_retention"), judge),
        build_metric(
            MetricSpec(name="conversation_completeness"), judge
        ),
        build_metric(
            MetricSpec(
                name="role_adherence",
                params={"strict_mode": True},
            ),
            judge,
        ),
        build_metric(
            MetricSpec(
                name="topic_adherence",
                params={"relevant_topics": ["memory"]},
            ),
            judge,
        ),
        build_metric(MetricSpec(name="turn_relevancy"), judge),
    ]
    assert [type(metric) for metric in metrics] == [
        KnowledgeRetentionMetric,
        ConversationCompletenessMetric,
        RoleAdherenceMetric,
        TopicAdherenceMetric,
        TurnRelevancyMetric,
    ]


def test_mode_mismatch_and_missing_conversation_fields_are_rejected():
    single_with_conversation_metric = EvalCase(
        id="single",
        name="Single",
        input="Hello",
        metrics=[MetricSpec(name="knowledge_retention")],
    )
    conversation_with_single_metric = EvalCase(
        id="conversation",
        name="Conversation",
        conversation=["One", "Two"],
        metrics=[MetricSpec(name="answer_relevancy")],
    )
    incomplete = EvalCase(
        id="incomplete",
        name="Incomplete",
        conversation=["One", "Two"],
        metrics=[
            MetricSpec(name="role_adherence"),
            MetricSpec(name="topic_adherence"),
        ],
    )

    messages = [
        issue.text("en")
        for issue in errors(
            validate_cases(
                [
                    single_with_conversation_metric,
                    conversation_with_single_metric,
                    incomplete,
                ]
            )
        )
    ]
    assert any("require a case with conversation" in text for text in messages)
    assert any("cannot evaluate a whole conversation" in text for text in messages)
    assert any("requires chatbot_role" in text for text in messages)
    assert any("relevant_topics" in text for text in messages)


def test_case_table_round_trip_preserves_conversation():
    case = memory_case()
    parsed, error_list = rows_to_cases(cases_to_rows([case]))

    assert error_list == []
    assert parsed[0].conversation == case.conversation
    assert parsed[0].scenario == case.scenario
    assert parsed[0].chatbot_role == case.chatbot_role
    assert parsed[0].expected_outcome == case.expected_outcome
