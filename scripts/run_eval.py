"""独立评测入口：不依赖 pytest，逐用例运行并输出 JSON 报告。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deepeval import evaluate
from deepeval.evaluate.configs import CacheConfig

from agent_eval.agent import resolve_agent
from agent_eval.cases import load_cases
from agent_eval.config import get_settings
from agent_eval.harness import AgentHarness
from agent_eval.metrics import LLM_METRICS, build_metric


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 Agent 评测并生成报告")
    parser.add_argument(
        "cases",
        nargs="?",
        default=None,
        help="用例文件名（默认读取配置里的 eval_cases_file）",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    case_file = args.cases or settings.eval_cases_file
    case_path = settings.project_path(settings.cases_dir, case_file)
    cases = load_cases(case_path)
    if not cases:
        print(f"未加载到用例: {case_path}")
        return 2

    agent = resolve_agent(settings.agent_path)
    harness = AgentHarness(agent)
    judge_model = settings.build_judge_model()

    needs_llm = any(
        spec.name in LLM_METRICS for case in cases for spec in case.metrics
    )
    if needs_llm and judge_model is None:
        print(
            "用例中包含 LLM 评测指标，但未配置裁判模型。"
            "请在 .env 中设置 EVAL_PROVIDER / EVAL_API_KEY / EVAL_MODEL。"
        )
        return 2

    test_results = []
    for case in cases:
        test_case = harness.run_case(case)
        metrics = [
            build_metric(
                spec,
                judge_model=judge_model,
                available_tools=case.available_tools,
            )
            for spec in case.metrics
        ]
        evaluation_result = evaluate(
            [test_case],
            metrics,
            cache_config=CacheConfig(write_cache=False, use_cache=False),
        )
        test_results.extend(evaluation_result.test_results)

    report = _build_report(test_results, agent, case_path)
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


def _build_report(test_results, agent, case_path: Path) -> dict:
    rows = []
    passed = 0
    for tr in test_results:
        if tr.success:
            passed += 1
        rows.append(
            {
                "name": tr.name,
                "success": tr.success,
                "input": tr.input,
                "actual_output": tr.actual_output,
                "expected_output": tr.expected_output,
                "metrics": [
                    {
                        "name": md.name,
                        "score": md.score,
                        "threshold": md.threshold,
                        "success": md.success,
                        "reason": md.reason,
                        "error": str(md.error) if md.error else None,
                    }
                    for md in (tr.metrics_data or [])
                ],
            }
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "agent": getattr(agent, "name", "unknown"),
        "case_file": str(case_path),
        "summary": {
            "total": len(rows),
            "passed": passed,
            "failed": len(rows) - passed,
        },
        "results": rows,
    }


if __name__ == "__main__":
    raise SystemExit(main())
