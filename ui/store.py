"""Local persistence for UI config and run history."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import set_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"


def results_dir() -> Path:
    configured = os.getenv("RESULTS_DIR", "results").strip() or "results"
    path = Path(configured)
    return path if path.is_absolute() else PROJECT_ROOT / path


def runs_dir() -> Path:
    return results_dir() / "runs"


def env_value(key: str, default: str = "") -> str:
    return os.getenv(key, default) or default


def mask_secret(value: str | None) -> str:
    if not value:
        return "未配置"
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}…{value[-4:]}"


def save_env_values(updates: dict[str, str | None]) -> None:
    """Update .env while preserving unrelated keys/comments."""
    ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")
    for key, value in updates.items():
        text = "" if value is None else str(value)
        set_key(str(ENV_PATH), key, text, quote_mode="auto")
        if text:
            os.environ[key] = text
        else:
            os.environ.pop(key, None)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_run_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{uuid4().hex[:6]}"


def save_run(
    run: dict[str, Any],
    results_dir_override: str | Path | None = None,
) -> Path:
    base = (
        Path(results_dir_override)
        if results_dir_override is not None
        else results_dir()
    )
    target_dir = base / "runs"
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{run['run_id']}.json"
    path.write_text(
        json.dumps(run, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def load_run(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def list_runs() -> list[dict[str, Any]]:
    if not runs_dir().exists():
        return []
    runs = []
    for path in sorted(
        runs_dir().glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        try:
            runs.append({"path": path, "data": load_run(path)})
        except Exception:
            continue
    return runs


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    metric_rows = [
        m
        for r in results
        for m in (r.get("metrics") or [])
        if m.get("metric") not in {"agent.run", "config"}
    ]
    passed_cases = sum(1 for r in results if r.get("success"))
    passed_metrics = sum(1 for m in metric_rows if m.get("success"))
    return {
        "total_cases": len(results),
        "passed_cases": passed_cases,
        "failed_cases": len(results) - passed_cases,
        "pass_rate": round(passed_cases / len(results), 4) if results else 0.0,
        "total_metrics": len(metric_rows),
        "passed_metrics": passed_metrics,
        "failed_metrics": len(metric_rows) - passed_metrics,
    }
