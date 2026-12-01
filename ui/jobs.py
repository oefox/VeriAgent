"""Background evaluation jobs with persistence, cancellation and resume."""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

from agent_eval.cases import EvalCase
from ui.runner import RunCancelled, run_cases
from ui.store import now_iso, results_dir, save_run, summarize


def jobs_dir() -> Path:
    return results_dir() / "jobs"

_LOCK = threading.RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_EXECUTOR = ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="agent-eval-job"
)
_RECOVERED_DIR: str | None = None


def _new_job_id() -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{uuid4().hex[:6]}"


def _job_path(job: dict[str, Any]) -> Path:
    base = Path(job.get("results_dir") or results_dir())
    return base / "jobs" / f"{job['job_id']}.json"


def _write_job(job: dict[str, Any]) -> None:
    path = _job_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(job, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def recover_jobs() -> None:
    """Load jobs from disk and mark old in-flight jobs interrupted."""
    global _RECOVERED_DIR
    with _LOCK:
        current_dir = str(results_dir().resolve())
        if _RECOVERED_DIR == current_dir:
            return
        jobs_dir().mkdir(parents=True, exist_ok=True)
        for path in jobs_dir().glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            job_id = job.get("job_id") or path.stem
            job["job_id"] = job_id
            job.setdefault("project", "default")
            job.setdefault("results_dir", str(results_dir()))
            if job_id in _JOBS:
                continue
            if job.get("status") in {"running", "cancelling"}:
                job["status"] = "interrupted"
                job["message"] = (
                    "服务重启或页面会话结束后任务中断，可继续运行剩余用例"
                )
                job["updated_at"] = now_iso()
                _write_job(job)
            _JOBS[job_id] = job
        _RECOVERED_DIR = current_dir


def start_job(
    cases: list[EvalCase],
    agent: Any,
    judge_model: Any,
    *,
    case_file: str,
    agent_label: str,
    judge_label: str,
    project: str = "default",
    results_dir_snapshot: str | Path | None = None,
    initial_results: list[dict[str, Any]] | None = None,
    total_cases: int | None = None,
) -> dict[str, Any]:
    recover_jobs()
    initial_results = initial_results or []
    total = total_cases or len(cases)
    job_id = _new_job_id()
    with _LOCK:
        job = {
            "job_id": job_id,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "status": "running",
            "progress": (
                len(initial_results) / total if total else 0.0
            ),
            "completed": len(initial_results),
            "total": total,
            "current_case": None,
            "message": "任务已创建",
            "case_file": case_file,
            "project": project,
            "results_dir": str(
                Path(results_dir_snapshot).expanduser()
                if results_dir_snapshot is not None
                else results_dir()
            ),
            "agent": agent_label,
            "judge": judge_label,
            "case_snapshots": [
                case.model_dump(mode="json") for case in cases
            ],
            "results": initial_results,
            "summary": summarize(initial_results),
            "cancel_requested": False,
            "elapsed": 0.0,
            "run_id": None,
            "error": None,
        }
        _JOBS[job_id] = job
        _write_job(job)
        cancel_event = threading.Event()
        _CANCEL_EVENTS[job_id] = cancel_event

    _EXECUTOR.submit(
        _run_job,
        job_id,
        list(cases),
        agent,
        judge_model,
        cancel_event,
    )
    return dict(job)


def _run_job(
    job_id: str,
    cases: list[EvalCase],
    agent: Any,
    judge_model: Any,
    cancel_event: threading.Event,
) -> None:
    started = time.perf_counter()

    def on_case_done(result: dict[str, Any]) -> None:
        with _LOCK:
            job = _JOBS[job_id]
            job["results"].append(result)
            job["completed"] = len(job["results"])
            job["progress"] = min(
                job["completed"] / job["total"], 1.0
            ) if job["total"] else 0.0
            job["summary"] = summarize(job["results"])
            job["current_case"] = result.get("name")
            job["message"] = f"已完成：{result.get('name')}"
            job["updated_at"] = now_iso()
            snapshots = job.get("case_snapshots") or []
            for idx, snapshot in enumerate(snapshots):
                if snapshot.get("name") == result.get("name"):
                    snapshots.pop(idx)
                    break
            _write_job(job)

    def on_progress(done: int, total: int, label: str) -> None:
        with _LOCK:
            job = _JOBS[job_id]
            job["current_case"] = label
            job["message"] = label
            job["updated_at"] = now_iso()
            _write_job(job)

    try:
        run_cases(
            cases,
            agent,
            judge_model=judge_model,
            progress_cb=on_progress,
            cancel_event=cancel_event,
            case_done_cb=on_case_done,
        )
        with _LOCK:
            job = _JOBS[job_id]
            if cancel_event.is_set():
                job["status"] = "cancelled"
                job["message"] = "任务已取消"
            else:
                job["status"] = "completed"
                job["message"] = "任务完成"
                job["progress"] = 1.0
            job["elapsed"] = round(time.perf_counter() - started, 2)
            job["updated_at"] = now_iso()
            if job["status"] == "completed":
                run = _job_run_payload(job)
                save_run(
                    run,
                    results_dir_override=job.get("results_dir"),
                )
                job["run_id"] = run["run_id"]
            _write_job(job)
    except RunCancelled:
        with _LOCK:
            job = _JOBS[job_id]
            job["status"] = "cancelled"
            job["message"] = "任务已取消"
            job["elapsed"] = round(time.perf_counter() - started, 2)
            job["updated_at"] = now_iso()
            _write_job(job)
    except Exception as exc:
        with _LOCK:
            job = _JOBS[job_id]
            job["status"] = "failed"
            job["message"] = f"任务失败：{type(exc).__name__}: {exc}"
            job["error"] = traceback.format_exc()
            job["elapsed"] = round(time.perf_counter() - started, 2)
            job["updated_at"] = now_iso()
            _write_job(job)
    finally:
        _CANCEL_EVENTS.pop(job_id, None)


def _job_run_payload(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": job.get("run_id") or job["job_id"],
        "created_at": job.get("created_at") or now_iso(),
        "agent": job.get("agent"),
        "judge": job.get("judge"),
        "project": job.get("project", "default"),
        "cases_file": job.get("case_file"),
        "elapsed": job.get("elapsed", 0.0),
        "summary": job.get("summary") or summarize(job.get("results") or []),
        "results": job.get("results") or [],
    }


def get_job(job_id: str) -> dict[str, Any] | None:
    recover_jobs()
    with _LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def list_jobs(
    limit: int = 20,
    project: str | None = None,
) -> list[dict[str, Any]]:
    recover_jobs()
    with _LOCK:
        jobs = [
            dict(job)
            for job in _JOBS.values()
            if project is None or job.get("project", "default") == project
        ]
    jobs.sort(key=lambda job: job.get("updated_at", ""), reverse=True)
    return jobs[:limit]


def cancel_job(job_id: str) -> dict[str, Any] | None:
    recover_jobs()
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        status = job.get("status")
        if status in {"running", "cancelling"}:
            job["status"] = "cancelling"
            job["cancel_requested"] = True
            job["message"] = "正在取消..."
            job["updated_at"] = now_iso()
            _write_job(job)
            event = _CANCEL_EVENTS.get(job_id)
            if event:
                event.set()
        elif status in {"interrupted", "failed"}:
            job["status"] = "cancelled"
            job["cancel_requested"] = True
            job["message"] = "任务已取消"
            job["updated_at"] = now_iso()
            _write_job(job)
        return dict(job)


def resume_job(job_id: str, agent: Any, judge_model: Any) -> dict[str, Any]:
    recover_jobs()
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise ValueError("任务不存在")
        if job.get("status") not in {"interrupted", "cancelled", "failed"}:
            raise ValueError("只有中断、取消或失败的任务可以继续")
        pending = [
            EvalCase.model_validate(item)
            for item in (job.get("case_snapshots") or [])
        ]
        if not pending:
            raise ValueError("没有剩余用例可继续")
        return start_job(
            pending,
            agent,
            judge_model,
            case_file=job["case_file"],
            agent_label=job["agent"],
            judge_label=job["judge"],
            project=job.get("project", "default"),
            results_dir_snapshot=job.get("results_dir"),
            initial_results=job.get("results") or [],
            total_cases=job.get("total"),
        )


def job_as_run(job: dict[str, Any]) -> dict[str, Any]:
    return _job_run_payload(job)
