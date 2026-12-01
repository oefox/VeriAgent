"""测试用例的数据模型与 YAML/JSON 加载器。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from deepeval.test_case import ToolCall


class MetricSpec(BaseModel):
    name: str
    threshold: float = 0.5
    params: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    name: str
    input: str
    expected_output: str | None = None
    retrieval_context: list[str] = Field(default_factory=list)
    expected_tools: list[ToolCall] = Field(default_factory=list)
    available_tools: list[ToolCall] = Field(default_factory=list)
    metrics: list[MetricSpec] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


def load_cases(path: str | Path) -> list[EvalCase]:
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"用例文件顶层必须是列表: {path}")
    return [EvalCase.model_validate(item) for item in raw]
