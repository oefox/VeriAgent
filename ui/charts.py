"""Altair charts for VeriAgent results and history."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ui.i18n import t

PASS_COLOR = "#2e8b57"
FAIL_COLOR = "#d64545"


def _run_rows(run: dict) -> pd.DataFrame:
    rows = []
    for case in run.get("results") or []:
        for metric in case.get("metrics") or []:
            score = metric.get("score")
            if score is None:
                continue
            passed = bool(metric.get("success"))
            rows.append(
                {
                    t("用例/指标", "Case / Metric"): (
                        f"{case.get('name', '')} / {metric.get('metric', '')}"
                    ),
                    t("分数", "Score"): float(score),
                    t("结果", "Result"): (
                        t("通过", "Passed") if passed else t("失败", "Failed")
                    ),
                }
            )
    return pd.DataFrame(rows)


def render_run_charts(run: dict) -> None:
    frame = _run_rows(run)
    if not frame.empty:
        st.subheader(t("指标分数", "Metric scores"))
        score_field = t("分数", "Score")
        result_field = t("结果", "Result")
        label_field = t("用例/指标", "Case / Metric")
        chart = (
            alt.Chart(frame)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(
                    f"{label_field}:N",
                    sort=None,
                    title=None,
                    axis=alt.Axis(labelAngle=-25),
                ),
                y=alt.Y(
                    f"{score_field}:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    title=score_field,
                ),
                color=alt.Color(
                    f"{result_field}:N",
                    scale=alt.Scale(
                        domain=[t("通过", "Passed"), t("失败", "Failed")],
                        range=[PASS_COLOR, FAIL_COLOR],
                    ),
                ),
                tooltip=[
                    label_field,
                    alt.Tooltip(f"{score_field}:Q", format=".3f"),
                    result_field,
                ],
            )
            .properties(height=280, width="container")
        )
        st.altair_chart(chart)

    trace_rows = []
    for case in run.get("results") or []:
        for step in case.get("trajectory") or []:
            trace_rows.append(
                str(step.get("类型") or step.get("type") or "step")
            )
    if trace_rows:
        counts = pd.DataFrame(
            {t("类型", "Type"): trace_rows}
        ).value_counts().reset_index(name=t("数量", "Count"))
        type_field = t("类型", "Type")
        count_field = t("数量", "Count")
        st.subheader(t("轨迹步骤分布", "Trajectory step distribution"))
        chart = (
            alt.Chart(counts)
            .mark_bar(color="#4c78a8", cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X(f"{type_field}:N", title=None),
                y=alt.Y(f"{count_field}:Q", title=count_field),
                tooltip=[type_field, count_field],
            )
            .properties(height=220, width="container")
        )
        st.altair_chart(chart)


def render_history_charts(runs: list[dict]) -> None:
    if len(runs) < 1:
        return

    latest_file = runs[0]["data"].get("cases_file")
    comparable = [
        item
        for item in runs
        if item["data"].get("cases_file") == latest_file
    ]
    if not comparable:
        return

    trend_rows = []
    metric_rows = []
    for item in comparable:
        data = item["data"]
        summary = data.get("summary") or {}
        created_at = pd.to_datetime(data.get("created_at"), errors="coerce")
        if pd.isna(created_at):
            continue
        trend_rows.append(
            {
                t("时间", "Time"): created_at,
                t("通过率", "Pass rate"): float(
                    summary.get("pass_rate") or 0.0
                ),
                t("运行", "Run"): data.get("run_id", ""),
            }
        )
        for case in data.get("results") or []:
            for metric in case.get("metrics") or []:
                score = metric.get("score")
                if score is None:
                    continue
                metric_rows.append(
                    {
                        t("时间", "Time"): created_at,
                        t("指标", "Metric"): metric.get("metric", ""),
                        t("平均分", "Average score"): float(score),
                    }
                )

    if not trend_rows:
        return

    st.subheader(t("运行趋势", "Run trends"))
    st.caption(
        t(
            f"趋势仅统计用例文件：{latest_file}",
            f"Trends include only case file: {latest_file}",
        )
    )
    trend = pd.DataFrame(trend_rows).sort_values(t("时间", "Time"))
    time_field = t("时间", "Time")
    rate_field = t("通过率", "Pass rate")
    pass_chart = (
        alt.Chart(trend)
        .mark_line(point=True, color="#4c78a8")
        .encode(
            x=alt.X(f"{time_field}:T", title=None),
            y=alt.Y(
                f"{rate_field}:Q",
                scale=alt.Scale(domain=[0, 1]),
                title=rate_field,
            ),
            tooltip=[
                alt.Tooltip(f"{time_field}:T"),
                alt.Tooltip(f"{rate_field}:Q", format=".1%"),
                t("运行", "Run"),
            ],
        )
        .properties(height=250, width="container")
    )

    left, right = st.columns(2)
    with left:
        st.caption(t("通过率趋势", "Pass-rate trend"))
        st.altair_chart(pass_chart)

    with right:
        if metric_rows:
            metric_frame = (
                pd.DataFrame(metric_rows)
                .groupby([t("时间", "Time"), t("指标", "Metric")])
                .mean(numeric_only=True)
                .reset_index()
            )
            metric_field = t("指标", "Metric")
            average_field = t("平均分", "Average score")
            metric_chart = (
                alt.Chart(metric_frame)
                .mark_line(point=True)
                .encode(
                    x=alt.X(f"{time_field}:T", title=None),
                    y=alt.Y(
                        f"{average_field}:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        title=average_field,
                    ),
                    color=alt.Color(f"{metric_field}:N", title=metric_field),
                    tooltip=[
                        alt.Tooltip(f"{metric_field}:N"),
                        alt.Tooltip(f"{average_field}:Q", format=".3f"),
                    ],
                )
                .properties(height=250, width="container")
            )
            st.caption(t("指标平均分趋势", "Metric average trend"))
            st.altair_chart(metric_chart)


def render_comparison_chart(rows: list[dict]) -> None:
    chart_rows = []
    for row in rows:
        delta = row.get("变化")
        if delta is None:
            continue
        chart_rows.append(
            {
                t("用例/指标", "Case / Metric"): (
                    f"{row.get('用例', '')} / {row.get('指标', '')}"
                ),
                t("变化", "Delta"): float(delta),
            }
        )
    if not chart_rows:
        return

    frame = pd.DataFrame(chart_rows)
    label_field = t("用例/指标", "Case / Metric")
    delta_field = t("变化", "Delta")
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X(
                f"{label_field}:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelAngle=-25),
            ),
            y=alt.Y(f"{delta_field}:Q", title=delta_field),
            color=alt.condition(
                alt.datum[delta_field] >= 0,
                alt.value(PASS_COLOR),
                alt.value(FAIL_COLOR),
            ),
            tooltip=[
                label_field,
                alt.Tooltip(f"{delta_field}:Q", format="+.3f"),
            ],
        )
        .properties(
            height=260,
            width="container",
            title=t("指标变化", "Metric deltas"),
        )
    )
    st.altair_chart(chart)
