"""Convert cases between the YAML model and a Streamlit-friendly table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from agent_eval.cases import EvalCase, MetricSpec

CASE_COLUMNS = [
    "ID",
    "用例名称",
    "输入",
    "会话(JSON)",
    "场景",
    "助手角色",
    "用户描述",
    "期望结果",
    "期望输出",
    "上下文(JSON)",
    "指标",
    "阈值",
    "重复次数",
    "聚合方式",
    "参数(JSON)",
    "标签",
]


def cases_to_rows(cases: list[EvalCase]) -> pd.DataFrame:
    rows = []
    for case in cases:
        metrics = case.metrics or [
            MetricSpec(name="", threshold=0.5, params={})
        ]
        for metric in metrics:
            rows.append(
                {
                    "ID": case.id or "",
                    "用例名称": case.name,
                    "输入": case.input,
                    "会话(JSON)": (
                        json.dumps(case.conversation, ensure_ascii=False)
                        if case.conversation
                        else ""
                    ),
                    "场景": case.scenario or "",
                    "助手角色": case.chatbot_role or "",
                    "用户描述": case.user_description or "",
                    "期望结果": case.expected_outcome or "",
                    "期望输出": case.expected_output or "",
                    "上下文(JSON)": (
                        json.dumps(case.context, ensure_ascii=False)
                        if case.context
                        else ""
                    ),
                    "指标": metric.name,
                    "阈值": metric.threshold,
                    "重复次数": metric.repeats,
                    "聚合方式": metric.aggregate,
                    "参数(JSON)": (
                        json.dumps(metric.params, ensure_ascii=False)
                        if metric.params
                        else ""
                    ),
                    "标签": ", ".join(case.tags),
                }
            )
    return pd.DataFrame(rows, columns=CASE_COLUMNS)


def rows_to_cases(df: pd.DataFrame) -> tuple[list[EvalCase], list[str]]:
    if df is None or len(df) == 0:
        return [], ["没有可保存的行"]

    frame = df.fillna("").copy()
    frame["用例名称"] = frame["用例名称"].astype(str).str.strip()
    frame = frame[frame["用例名称"] != ""]
    if frame.empty:
        return [], ["请至少填写一条用例名称"]

    cases: list[EvalCase] = []
    errors: list[str] = []
    for name, group in frame.groupby("用例名称", sort=False):
        first = group.iloc[0]
        input_text = str(first["输入"]).strip()
        raw_conversation = str(first["会话(JSON)"]).strip()
        conversation: list[str] = []
        if raw_conversation:
            try:
                parsed_conversation = json.loads(raw_conversation)
                if not isinstance(parsed_conversation, list) or not all(
                    isinstance(turn, str)
                    for turn in parsed_conversation
                ):
                    raise ValueError(
                        "会话必须是 JSON 字符串列表，例如 "
                        '["第一轮问题", "第二轮问题"]'
                    )
                conversation = [
                    turn.strip() for turn in parsed_conversation
                ]
                if any(not turn for turn in conversation):
                    raise ValueError("会话轮次不能为空")
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{name}: 会话 JSON 无效（{exc}）")
                continue
        if not input_text and not conversation:
            errors.append(f"{name}: 输入不能为空")
            continue

        metrics: list[MetricSpec] = []
        for _, row in group.iterrows():
            metric_name = str(row["指标"]).strip()
            if not metric_name:
                continue
            raw_params = str(row["参数(JSON)"]).strip()
            try:
                params = json.loads(raw_params) if raw_params else {}
            except json.JSONDecodeError as exc:
                errors.append(f"{name}: 参数 JSON 无效（{exc}）")
                continue
            try:
                threshold = (
                    float(row["阈值"]) if str(row["阈值"]).strip() else 0.5
                )
            except (TypeError, ValueError):
                errors.append(f"{name}: 阈值必须是数字")
                continue
            try:
                repeats = (
                    int(float(row["重复次数"]))
                    if str(row["重复次数"]).strip()
                    else 1
                )
            except (TypeError, ValueError):
                errors.append(f"{name}: 重复次数必须是整数")
                continue
            aggregate = str(row["聚合方式"]).strip() or "median"
            try:
                metrics.append(
                    MetricSpec(
                        name=metric_name,
                        threshold=threshold,
                        params=params,
                        repeats=repeats,
                        aggregate=aggregate,
                    )
                )
            except Exception as exc:
                errors.append(f"{name}: 指标参数错误：{exc}")

        if not metrics:
            errors.append(f"{name}: 至少配置一个指标")
            continue

        tags = [
            tag.strip()
            for tag in str(first["标签"]).replace("，", ",").split(",")
            if tag.strip()
        ]
        try:
            raw_context = str(first["上下文(JSON)"]).strip()
            context = json.loads(raw_context) if raw_context else []
            if not isinstance(context, list):
                raise ValueError("上下文必须是 JSON 列表")
            cases.append(
                EvalCase(
                    id=str(first["ID"]).strip() or None,
                    name=name,
                    input=input_text,
                    conversation=conversation,
                    scenario=(
                        str(first["场景"]).strip() or None
                    ),
                    chatbot_role=(
                        str(first["助手角色"]).strip() or None
                    ),
                    user_description=(
                        str(first["用户描述"]).strip() or None
                    ),
                    expected_outcome=(
                        str(first["期望结果"]).strip() or None
                    ),
                    expected_output=str(first["期望输出"]).strip() or None,
                    context=[str(item) for item in context],
                    metrics=metrics,
                    tags=tags,
                )
            )
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return cases, errors


def has_advanced_fields(cases: list[EvalCase]) -> bool:
    return any(
        case.retrieval_context
        or case.expected_tools
        or case.available_tools
        for case in cases
    )


def _prune(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            pruned = _prune(item)
            if pruned not in (None, "", [], {}):
                result[key] = pruned
        return result
    if isinstance(value, list):
        return [_prune(item) for item in value]
    return value


def save_cases_yaml(path: str | Path, cases: list[EvalCase]) -> None:
    data = [
        _prune(case.model_dump(mode="json", exclude_none=True))
        for case in cases
    ]
    text = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    Path(path).write_text(text, encoding="utf-8")
