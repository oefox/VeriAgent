"""通用 HTTP Agent 适配器：通过 REST API 调用被测 Agent。

需要配置以下环境变量（可写在 .env）：

    ACTIVATE: 在 .env 设置 AGENT_PATH=agents.http_agent:HttpAgent
    AGENT_HTTP_URL=https://your-agent.example.com/chat
    AGENT_HTTP_API_KEY=xxx            # 可选，Bearer Token
    AGENT_HTTP_INPUT_FIELD=input      # 请求体里放用户问题的字段名
    AGENT_HTTP_OUTPUT_FIELD=output    # 响应里取回答的字段路径，支持 a.b.c
    AGENT_HTTP_CONTEXT_FIELD=retrieval_context
    AGENT_HTTP_TOOLS_FIELD=tools_called
    AGENT_HTTP_SESSION_FIELD=thread_id  # 可选；多轮时每轮发送同一个会话 ID
    AGENT_HTTP_TIMEOUT=120            # 秒
"""

from __future__ import annotations

import os
from typing import Any

import requests

from agent_eval.agent import AgentResult
from deepeval.test_case import ToolCall


class HttpAgent:
    name = "http-agent"

    def __init__(self) -> None:
        self.url = os.getenv("AGENT_HTTP_URL", "").strip()
        self.api_key = os.getenv("AGENT_HTTP_API_KEY", "").strip()
        self.input_field = os.getenv("AGENT_HTTP_INPUT_FIELD", "input")
        self.output_field = os.getenv("AGENT_HTTP_OUTPUT_FIELD", "output")
        self.context_field = os.getenv(
            "AGENT_HTTP_CONTEXT_FIELD", "retrieval_context"
        )
        self.tools_field = os.getenv("AGENT_HTTP_TOOLS_FIELD", "tools_called")
        self.session_field = os.getenv(
            "AGENT_HTTP_SESSION_FIELD", ""
        ).strip()
        self.timeout = float(os.getenv("AGENT_HTTP_TIMEOUT", "120"))

    def run(self, query: str) -> AgentResult:
        return self._invoke(query)

    def run_turn(self, query: str, conversation_id: str) -> AgentResult:
        """Continue one conversation by reusing the same upstream session ID."""
        if not self.session_field:
            raise RuntimeError(
                "多轮 HTTP 评测需要配置 AGENT_HTTP_SESSION_FIELD，"
                "并把被测 API 的会话字段名填入该变量。"
            )
        return self._invoke(query, conversation_id=conversation_id)

    def _invoke(
        self, query: str, conversation_id: str | None = None
    ) -> AgentResult:
        if not self.url:
            raise RuntimeError(
                "未配置 AGENT_HTTP_URL。请在 .env 中设置被测 Agent 的 HTTP 地址。"
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request_body: dict[str, Any] = {self.input_field: query}
        if conversation_id and self.session_field:
            request_body[self.session_field] = conversation_id
        response = requests.post(
            self.url,
            json=request_body,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()

        output = self._get_path(payload, self.output_field)
        if output is None:
            raise ValueError(
                f"响应里找不到输出字段 {self.output_field!r}，完整响应: {payload!r}"
            )

        context = self._get_path(payload, self.context_field) or []
        raw_tools = self._get_path(payload, self.tools_field) or []
        tools = [
            ToolCall(**item) if isinstance(item, dict) else item
            for item in raw_tools
        ]

        return AgentResult(
            output=str(output),
            retrieval_context=[str(item) for item in context],
            tools_called=tools,
            metadata={
                "http_status": response.status_code,
                "conversation_id": conversation_id,
            },
        )

    @staticmethod
    def _get_path(payload: Any, dotted_path: str) -> Any:
        current = payload
        for part in dotted_path.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        return current
