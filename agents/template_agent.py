"""接入你自己的 Python Agent：复制本文件，改类名和 _call_your_agent 即可。"""

from __future__ import annotations

from agent_eval.agent import AgentResult
from deepeval.test_case import ToolCall


class MyAgent:
    """把这里换成你的真实 Agent 类名，并在 .env 里设置：

    AGENT_PATH=agents.template_agent:MyAgent
    """

    name = "my-agent"

    def __init__(self) -> None:
        # TODO: 在这里初始化你的客户端、模型、依赖注入等
        # 例如：self.client = YourAgentClient(api_key=...)
        pass

    def run(self, query: str) -> AgentResult:
        # 1) 调用你的真实 Agent
        answer = self._call_your_agent(query)

        # 2) 把你关心的信息填进 AgentResult
        return AgentResult(
            output=answer,
            retrieval_context=[],  # RAG：把检索到的原文放这里
            tools_called=[],       # 调了工具：把 ToolCall 放这里
            metadata={},           # 想记录的任何附加信息
        )

    # 多轮记忆评测：二选一实现即可。
    #
    # def run_conversation(self, queries: list[str]) -> list[AgentResult]:
    #     session = self.client.start_session()
    #     return [self._result(session.chat(query)) for query in queries]
    #
    # def run_turn(
    #     self, query: str, conversation_id: str
    # ) -> AgentResult:
    #     result = self.client.chat(query, thread_id=conversation_id)
    #     return self._result(result)

    def _call_your_agent(self, query: str) -> str:
        """TODO: 替换成你的真实调用，例如：

        result = self.client.chat(query)
        return result.answer

        当前是占位实现，保证框架能跑通。
        """
        return f"你的 Agent 回答：{query}"


def build_tool_call(
    name: str,
    input_parameters: dict | None = None,
    output: object | None = None,
) -> ToolCall:
    """把一次工具调用转成 DeepEval 的 ToolCall，便于评估工具正确性。"""
    return ToolCall(
        name=name,
        input_parameters=input_parameters or {},
        output=output,
    )
