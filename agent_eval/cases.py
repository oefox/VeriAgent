"""测试用例的数据模型与 YAML/JSON 加载器。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from deepeval.test_case import ToolCall


def make_case_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    if slug:
        return slug[:60]
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:10]
    return f"case-{digest}"


class MetricSpec(BaseModel):
    name: str
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    params: dict[str, Any] = Field(default_factory=dict)
    repeats: int = Field(default=1, ge=1, le=10)
    aggregate: Literal["median", "mean"] = "median"


class EvalCase(BaseModel):
    id: str | None = None
    name: str
    input: str = ""
    conversation: list[str] = Field(default_factory=list)
    scenario: str | None = None
    chatbot_role: str | None = None
    user_description: str | None = None
    expected_outcome: str | None = None
    expected_output: str | None = None
    context: list[str] = Field(default_factory=list)
    retrieval_context: list[str] = Field(default_factory=list)
    expected_tools: list[ToolCall] = Field(default_factory=list)
    available_tools: list[ToolCall] = Field(default_factory=list)
    metrics: list[MetricSpec] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def assign_default_id(self):
        if not self.id:
            self.id = make_case_id(self.name)
        conversation = [str(turn).strip() for turn in self.conversation]
        if any(not turn for turn in conversation):
            raise ValueError("conversation turns must not be empty")
        self.conversation = conversation
        if self.conversation:
            self.input = self.conversation[0]
        return self

    @property
    def is_multi_turn(self) -> bool:
        return bool(self.conversation)

    @property
    def user_turns(self) -> list[str]:
        return self.conversation if self.conversation else [self.input]


def load_cases(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"用例文件顶层必须是列表: {path}")
    cases = [EvalCase.model_validate(item) for item in raw]
    seen: set[str] = set()
    for case in cases:
        assert case.id is not None
        if case.id in seen:
            raise ValueError(
                f"Duplicate case id {case.id!r} in {path}. "
                "Case ids must be unique."
            )
        seen.add(case.id)
    return cases
