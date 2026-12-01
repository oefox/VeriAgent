"""Compare two evaluation runs by case name and metric."""

from __future__ import annotations

from typing import Any


def _metric_index(run: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for case in run.get("results") or []:
        case_name = case.get("name") or ""
        for metric in case.get("metrics") or []:
            key = (case_name, metric.get("metric") or "")
            index[key] = metric
    return index


def compare_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_index = _metric_index(baseline)
    cand_index = _metric_index(candidate)
    keys = sorted(set(base_index) | set(cand_index))

    rows: list[dict[str, Any]] = []
    improved = regressed = unchanged = missing = 0
    for case_name, metric_name in keys:
        base = base_index.get((case_name, metric_name))
        cand = cand_index.get((case_name, metric_name))
        base_score = base.get("score") if base else None
        cand_score = cand.get("score") if cand else None
        delta = (
            round(float(cand_score) - float(base_score), 4)
            if base_score is not None and cand_score is not None
            else None
        )
        if base is None:
            missing += 1
            state = "新增指标"
        elif cand is None:
            missing += 1
            state = "缺失指标"
        elif delta is None:
            state = "无法比较"
        elif delta > 0:
            improved += 1
            state = "提升"
        elif delta < 0:
            regressed += 1
            state = "回归"
        else:
            unchanged += 1
            state = "持平"
        rows.append(
            {
                "用例": case_name,
                "指标": metric_name,
                "基线分数": base_score,
                "候选分数": cand_score,
                "变化": delta,
                "基线结果": (
                    None
                    if base is None
                    else ("通过" if base.get("success") else "失败")
                ),
                "候选结果": (
                    None
                    if cand is None
                    else ("通过" if cand.get("success") else "失败")
                ),
                "状态": state,
            }
        )

    base_summary = baseline.get("summary") or {}
    cand_summary = candidate.get("summary") or {}
    base_rate = float(base_summary.get("pass_rate") or 0.0)
    cand_rate = float(cand_summary.get("pass_rate") or 0.0)
    summary = {
        "baseline_pass_rate": base_rate,
        "candidate_pass_rate": cand_rate,
        "pass_rate_delta": round(cand_rate - base_rate, 4),
        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,
        "missing": missing,
        "baseline_agent": baseline.get("agent"),
        "candidate_agent": candidate.get("agent"),
        "baseline_judge": baseline.get("judge"),
        "candidate_judge": candidate.get("judge"),
        "baseline_cases_file": baseline.get("cases_file"),
        "candidate_cases_file": candidate.get("cases_file"),
    }
    return rows, summary
