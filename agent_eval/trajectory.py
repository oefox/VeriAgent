"""Trajectory helpers for agent step/tool evaluation."""

from __future__ import annotations

import json
from typing import Any

from deepeval.test_case import ToolCall


def make_step(
    type_: str,
    name: str,
    *,
    input: Any = None,
    output: Any = None,
    children: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "type": type_,
        "name": name,
        "input": input,
        "output": output,
        "children": children or [],
    }
    step.update(extra)
    return step


def build_trace(
    input: Any,
    output: Any,
    steps: list[dict[str, Any]],
    name: str = "agent",
) -> dict[str, Any]:
    """Build the nested trace dict consumed by DeepEval's trace metrics."""
    normalized = []
    for step in steps:
        item = dict(step)
        item.setdefault("children", [])
        normalized.append(item)
    return make_step(
        "agent",
        name,
        input=input,
        output=output,
        children=normalized,
    )


def _short(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def flatten_trace(trace: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not trace:
        return []
    rows: list[dict[str, Any]] = []

    def walk(span: dict[str, Any], depth: int) -> None:
        rows.append(
            {
                "序号": len(rows) + 1,
                "层级": depth,
                "类型": span.get("type") or "step",
                "名称": span.get("name") or "",
                "输入": _short(span.get("input")),
                "输出": _short(span.get("output")),
            }
        )
        for child in span.get("children") or []:
            walk(child, depth + 1)

    walk(trace, 0)
    return rows


def count_trace_spans(trace: dict[str, Any] | None) -> int:
    return max(len(flatten_trace(trace)) - 1, 0)


def iter_spans(trace: dict[str, Any] | None):
    if not trace:
        return
    yield trace
    for child in trace.get("children") or []:
        yield from iter_spans(child)


def extract_tool_calls(trace: dict[str, Any] | None) -> list[ToolCall]:
    argument_index: dict[str, list[dict[str, Any]]] = {}
    for span in iter_spans(trace):
        metadata = span.get("metadata") or {}
        for key, value in metadata.items():
            if not (
                key.endswith(".tool_call.function.name")
                and ".tool_calls." in key
            ):
                continue
            arguments_key = key[:-4] + "arguments"
            call_id_key = key[:-4] + "id"
            name = str(value)
            arguments = metadata.get(arguments_key)
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    pass
            argument_index.setdefault(name, []).append(
                {
                    "id": metadata.get(call_id_key),
                    "arguments": arguments,
                }
            )

    calls: list[ToolCall] = []
    used: dict[str, int] = {}
    for span in iter_spans(trace):
        if span.get("type") != "tool":
            continue
        name = str(span.get("name") or "tool")
        params = span.get("input")
        candidates = argument_index.get(name) or []
        offset = used.get(name, 0)
        if offset < len(candidates):
            candidate_params = candidates[offset].get("arguments")
            if isinstance(candidate_params, dict):
                params = candidate_params
        used[name] = offset + 1
        if not isinstance(params, dict):
            params = {"input": params} if params is not None else {}
        output = span.get("output")
        if isinstance(output, dict):
            data = output.get("data") if isinstance(output.get("data"), dict) else output
            if isinstance(data, dict) and "content" in data:
                output = data["content"]
        calls.append(
            ToolCall(
                name=name,
                input_parameters=params,
                output=output,
            )
        )
    return calls


def _document_text(document: Any) -> str | None:
    if isinstance(document, str):
        return document
    if isinstance(document, dict):
        for key in ("page_content", "content", "text", "document"):
            if document.get(key):
                return str(document[key])
        if document.get("metadata"):
            return json.dumps(document, ensure_ascii=False, default=str)
    if document is not None:
        return str(document)
    return None


def extract_retrieval_context(trace: dict[str, Any] | None) -> list[str]:
    documents: list[str] = []

    def add(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith(("[", "{")):
                try:
                    add(json.loads(stripped))
                    return
                except Exception:
                    pass
            if stripped:
                documents.append(stripped)
            return
        if isinstance(value, dict):
            if "documents" in value:
                add(value["documents"])
                return
            text = _document_text(value)
            if text:
                documents.append(text)
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                add(item)

    for span in iter_spans(trace):
        metadata = span.get("metadata") or {}
        if span.get("type") == "retriever":
            add(span.get("output"))
            add(metadata.get("retrieval.documents"))
            for key, value in metadata.items():
                if key.startswith("retrieval.documents") and (
                    key.endswith(".document.content")
                    or key.endswith(".document.text")
                ):
                    add(value)
        elif span.get("type") == "tool":
            name = str(span.get("name") or "").lower()
            if "search" in name or "retriev" in name:
                add(span.get("output"))

    # De-duplicate while preserving order.
    return list(dict.fromkeys(documents))
