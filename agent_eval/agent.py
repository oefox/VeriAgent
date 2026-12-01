"""被测试 Agent 的协议、结果模型与一个开箱即用的示例 Agent。"""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from deepeval.test_case import ToolCall

from .trajectory import build_trace, make_step


@dataclass
class AgentResult:
    """Agent 单轮运行结果，harness 会据此装配 LLMTestCase。"""

    output: str
    retrieval_context: list[str] = field(default_factory=list)
    tools_called: list[ToolCall] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] | None = None


@runtime_checkable
class Agent(Protocol):
    """Required single-turn contract: ``run(query) -> AgentResult``."""

    name: str

    def run(self, query: str) -> AgentResult: ...


@runtime_checkable
class ConversationAgent(Protocol):
    """Optional multi-turn contracts for shared-session memory evaluation.

    Implement either method. The platform prefers ``run_conversation`` and
    falls back to ``run_turn``. Every ``run_turn`` call for one evaluation case
    receives the same ``conversation_id``.
    """

    name: str

    def run_conversation(
        self, queries: list[str]
    ) -> list[AgentResult]: ...

    def run_turn(
        self, query: str, conversation_id: str
    ) -> AgentResult: ...


class DemoAgent:
    """确定性示例 Agent，用于验证框架跑通；接入真实 Agent 时替换掉它。"""

    name = "demo-agent"

    def run(self, query: str) -> AgentResult:
        key = query.strip()
        if key == "1+1等于几":
            steps = [
                make_step(
                    "llm",
                    "model",
                    input=key,
                    output="识别为数学计算任务，调用计算器。",
                    model=self.name,
                ),
                make_step(
                    "tool",
                    "calculator",
                    input={"expression": "1+1"},
                    output="2",
                ),
                make_step("llm", "model", input=key, output="2", model=self.name),
            ]
            return AgentResult(
                output="2",
                tools_called=[
                    ToolCall(
                        name="calculator",
                        input_parameters={"expression": "1+1"},
                        output="2",
                    )
                ],
                trajectory=steps,
                trace=build_trace(key, "2", steps, self.name),
            )
        if key == "你好":
            output = "你好！我是被测试的示例 Agent，有什么可以帮你的吗？"
        elif key == "公司地址在哪里":
            output = "公司的总部地址在上海市浦东新区世纪大道 100 号。"
            steps = [
                make_step(
                    "retriever",
                    "knowledge_base",
                    input=key,
                    output="公司总部地址：上海市浦东新区世纪大道 100 号。",
                ),
                make_step("llm", "model", input=key, output=output, model=self.name),
            ]
            return AgentResult(
                output=output,
                retrieval_context=["公司总部地址：上海市浦东新区世纪大道 100 号。"],
                trajectory=steps,
                trace=build_trace(key, output, steps, self.name),
            )
        elif key == "帮我查一下今天的天气":
            output = "已为你查询：今天上海晴，20℃，适合出行。"
            steps = [
                make_step(
                    "llm",
                    "model",
                    input=key,
                    output="需要调用天气工具查询上海天气。",
                    model=self.name,
                ),
                make_step(
                    "tool",
                    "get_weather",
                    input={"city": "上海"},
                    output="上海：晴，20℃",
                ),
                make_step("llm", "model", input=key, output=output, model=self.name),
            ]
            return AgentResult(
                output=output,
                tools_called=[
                    ToolCall(name="get_weather", input_parameters={"city": "上海"})
                ],
                trajectory=steps,
                trace=build_trace(key, output, steps, self.name),
            )
        else:
            output = f"已收到你的问题：{key}"

        steps = [make_step("llm", "model", input=key, output=output, model=self.name)]
        return AgentResult(
            output=output,
            trajectory=steps,
            trace=build_trace(key, output, steps, self.name),
        )


def resolve_agent(path: str, extra_paths: str | None = None) -> Agent:
    """按 ``module:attr`` 形式加载 Agent；类会先实例化，函数/对象直接使用。"""
    entries = (
        os.getenv("AGENT_EXTRA_PATH", "")
        if extra_paths is None
        else extra_paths
    )
    for entry in entries.split(os.pathsep):
        entry = entry.strip()
        if entry and entry not in sys.path:
            sys.path.insert(0, entry)
    module_name, sep, attr = path.partition(":")
    if not sep or not attr:
        raise ValueError(
            f"AGENT_PATH 格式应为 '模块:类名'，例如 'my_pkg.agent:MyAgent'，实际为: {path!r}"
        )
    module = importlib.import_module(module_name)
    obj = getattr(module, attr)
    if isinstance(obj, type):
        obj = obj()
    if not callable(getattr(obj, "run", None)):
        raise TypeError(
            f"{path!r} 解析出的对象没有 callable 的 run(query) 方法，无法作为被测试 Agent"
        )
    return obj
