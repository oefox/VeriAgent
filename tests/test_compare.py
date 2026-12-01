"""Run comparison uses stable case IDs."""

from __future__ import annotations

from ui.compare import compare_runs


def _run(case_id, case_name, score):
    return {
        "results": [
            {
                "case_id": case_id,
                "name": case_name,
                "metrics": [
                    {
                        "metric": "answer_relevancy",
                        "score": score,
                        "success": score >= 0.7,
                    }
                ],
            }
        ],
        "summary": {"pass_rate": 1.0 if score >= 0.7 else 0.0},
    }


def test_compare_matches_renamed_case_by_id():
    rows, summary = compare_runs(
        _run("case-1", "旧名称", 0.5),
        _run("case-1", "新名称", 0.9),
    )
    assert len(rows) == 1
    assert rows[0]["用例"] == "新名称"
    assert rows[0]["变化"] == 0.4
    assert summary["improved"] == 1
