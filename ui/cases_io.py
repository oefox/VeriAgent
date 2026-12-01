"""Convert cases between the YAML model and a Streamlit-friendly table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from agent_eval.cases import EvalCase, MetricSpec

CASE_COLUMNS = [
    "用例名称",
    "输入",
    "期望输出",
    "指标",
    "阈值",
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
                    "用例名称": case.name,
                    "输入": case.input,
                    "期望输出": case.expected_output or "",
                    "指标": metric.name,
                    "阈值": metric.threshold,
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
        if not input_text:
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
            metrics.append(
                MetricSpec(
                    name=metric_name,
                    threshold=threshold,
                    params=params,
                )
            )

        if not metrics:
            errors.append(f"{name}: 至少配置一个指标")
            continue

        tags = [
            tag.strip()
            for tag in str(first["标签"]).replace("，", ",").split(",")
            if tag.strip()
        ]
        try:
            cases.append(
                EvalCase(
                    name=name,
                    input=input_text,
                    expected_output=str(first["期望输出"]).strip() or None,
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
