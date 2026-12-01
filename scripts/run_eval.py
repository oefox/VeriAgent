"""独立评测入口：不依赖 pytest，逐用例运行并输出 JSON 报告。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent_eval.agent import resolve_agent
from agent_eval.cases import load_cases
from agent_eval.metrics import LLM_METRICS
from agent_eval.profiles import apply_project_env, load_project
from agent_eval.validation import (
    errors as validation_errors,
    validate_cases,
    warnings as validation_warnings,
)
from ui.preferences import active_project_name
from ui.runner import run_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 Agent 评测并生成报告")
    parser.add_argument(
        "cases",
        nargs="?",
        default=None,
        help="用例文件名（默认读取配置里的 eval_cases_file）",
    )
    args = parser.parse_args(argv)

    profile = load_project(
        os.getenv("VERIAGENT_PROJECT") or active_project_name()
    )
    settings = apply_project_env(profile)
    case_file = args.cases or settings.eval_cases_file
    case_path = settings.project_path(settings.cases_dir, case_file)
    cases = load_cases(case_path)
    if not cases:
        print(f"未加载到用例: {case_path}")
        return 2

    needs_llm = any(
        spec.name in LLM_METRICS for case in cases for spec in case.metrics
    )
    issues = validate_cases(
        cases,
        judge_available=settings.judge_available(),
        require_judge=needs_llm,
    )
    pre_errors = validation_errors(issues)
    if pre_errors:
        print("运行前预检失败：")
        for issue in pre_errors:
            print(f"- {issue.text('zh')}")
        return 2
    pre_warnings = validation_warnings(issues)
    if pre_warnings:
        print("运行前提示：")
        for issue in pre_warnings:
            print(f"- {issue.text('zh')}")

    agent = resolve_agent(settings.agent_path, settings.agent_extra_path)
    judge_model = settings.build_judge_model()
    results = run_cases(cases, agent, judge_model=judge_model)

    report = _build_report(results, agent, profile.name, case_path)
    results_dir = settings.project_path(settings.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = report["summary"]
    print(
        f"评测完成：共 {summary['total']} 例，通过 {summary['passed']} 例，"
        f"失败 {summary['failed']} 例。报告已写入 {report_path}"
    )
    return 0 if summary["failed"] == 0 else 1


def _build_report(results, agent, project: str, case_path: Path) -> dict:
    passed = sum(1 for result in results if result.get("success"))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "agent": getattr(agent, "name", "unknown"),
        "project": project,
        "case_file": str(case_path),
        "case_snapshots": [
            result.get("case_snapshot") for result in results
        ],
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": len(results) - passed,
        },
        "results": results,
    }


if __name__ == "__main__":
    raise SystemExit(main())
