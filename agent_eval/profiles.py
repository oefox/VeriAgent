"""Project profiles: non-secret Agent configuration stored as YAML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from agent_eval.config import PROJECT_ROOT, Settings

SECRET_MARKERS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")


class AgentConfig(BaseModel):
    type: Literal["demo", "http", "python"] = "demo"
    path: str = "agent_eval.agent:DemoAgent"
    extra_paths: str = ""
    env: dict[str, str] = Field(default_factory=dict)


class JudgeConfig(BaseModel):
    provider: Literal["openai", "deepseek", "none"] = "openai"
    model: str | None = None
    base_url: str | None = None
    temperature: float = 0.0


class ProjectConfig(BaseModel):
    name: str
    agent: AgentConfig = Field(default_factory=AgentConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    cases_dir: str = "testcases"
    results_dir: str = "results"
    smoke_cases_file: str = "smoke.yaml"
    eval_cases_file: str = "eval.yaml"


def projects_dir() -> Path:
    configured = os.getenv("VERIAGENT_PROJECTS_DIR", "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path
    return PROJECT_ROOT / "projects"


def project_base_dir() -> Path:
    return projects_dir().parent


def project_path(name: str) -> Path:
    return projects_dir() / f"{name}.yaml"


def _is_secret_key(key: str) -> bool:
    upper = key.upper()
    return any(marker in upper for marker in SECRET_MARKERS)


def _safe_env(env: dict[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in env.items()
        if not _is_secret_key(key)
    }


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_base_dir() / path


def _resolve_extra_paths(value: str) -> str:
    paths = []
    for entry in value.split(os.pathsep):
        entry = entry.strip()
        if entry:
            paths.append(str(_resolve_path(entry)))
    return os.pathsep.join(paths)


def _default_project() -> ProjectConfig:
    agent_path = os.getenv("AGENT_PATH", "agent_eval.agent:DemoAgent")
    if "http_agent" in agent_path:
        agent_type = "http"
    elif "DemoAgent" in agent_path:
        agent_type = "demo"
    else:
        agent_type = "python"

    agent_env = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(("AGENT_HTTP_", "AGENTQA_"))
        and not _is_secret_key(key)
    }
    provider = os.getenv("EVAL_PROVIDER", "openai")
    if provider not in {"openai", "deepseek", "none"}:
        provider = "openai"
    return ProjectConfig(
        name="default",
        agent=AgentConfig(
            type=agent_type,
            path=agent_path,
            extra_paths=os.getenv("AGENT_EXTRA_PATH", ""),
            env=agent_env,
        ),
        judge=JudgeConfig(
            provider=provider,
            model=os.getenv("EVAL_MODEL") or None,
            base_url=os.getenv("EVAL_BASE_URL") or None,
            temperature=float(os.getenv("TEMPERATURE", "0.0") or 0.0),
        ),
        cases_dir=os.getenv("CASES_DIR", "testcases"),
        results_dir=os.getenv("RESULTS_DIR", "results"),
        smoke_cases_file=os.getenv("SMOKE_CASES_FILE", "smoke.yaml"),
        eval_cases_file=os.getenv("EVAL_CASES_FILE", "eval.yaml"),
    )


def _ensure_projects() -> None:
    projects_dir().mkdir(parents=True, exist_ok=True)
    if not list(projects_dir().glob("*.yaml")):
        save_project(_default_project())


def list_projects() -> list[ProjectConfig]:
    _ensure_projects()
    projects = []
    for path in sorted(projects_dir().glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            data.setdefault("name", path.stem)
            profile = ProjectConfig.model_validate(data)
            profile.agent.env = _safe_env(profile.agent.env)
            projects.append(profile)
        except Exception:
            continue
    return projects


def load_project(name: str | None = None) -> ProjectConfig:
    _ensure_projects()
    requested = name or os.getenv("VERIAGENT_PROJECT") or "default"
    path = project_path(requested)
    if not path.exists():
        candidates = list_projects()
        if not candidates:
            raise RuntimeError("No VeriAgent project profiles found")
        return candidates[0]
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("name", requested)
    profile = ProjectConfig.model_validate(data)
    profile.agent.env = _safe_env(profile.agent.env)
    return profile


def save_project(profile: ProjectConfig) -> Path:
    projects_dir().mkdir(parents=True, exist_ok=True)
    path = project_path(profile.name)
    data = profile.model_dump(mode="json", exclude_none=True)
    data["agent"]["env"] = _safe_env(data["agent"].get("env", {}))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def settings_from_project(profile: ProjectConfig) -> Settings:
    return Settings(
        agent_path=profile.agent.path,
        agent_extra_path=_resolve_extra_paths(profile.agent.extra_paths),
        cases_dir=str(_resolve_path(profile.cases_dir)),
        results_dir=str(_resolve_path(profile.results_dir)),
        smoke_cases_file=profile.smoke_cases_file,
        eval_cases_file=profile.eval_cases_file,
        eval_provider=profile.judge.provider,
        eval_model=profile.judge.model,
        eval_base_url=profile.judge.base_url,
        temperature=profile.judge.temperature,
    )


def apply_project_env(profile: ProjectConfig) -> Settings:
    settings = settings_from_project(profile)
    # Remove stale non-secret adapter config before applying a new profile.
    for key in list(os.environ):
        if key.startswith(("AGENT_HTTP_", "AGENTQA_")) and not _is_secret_key(key):
            os.environ.pop(key, None)
    for key, value in _safe_env(profile.agent.env).items():
        os.environ[key] = str(value)
    os.environ.update(
        {
            "AGENT_PATH": profile.agent.path,
            "AGENT_EXTRA_PATH": settings.agent_extra_path,
            "CASES_DIR": settings.cases_dir,
            "RESULTS_DIR": settings.results_dir,
            "EVAL_PROVIDER": profile.judge.provider,
            "EVAL_MODEL": profile.judge.model or "",
            "EVAL_BASE_URL": profile.judge.base_url or "",
            "TEMPERATURE": str(profile.judge.temperature),
            "VERIAGENT_PROJECT": profile.name,
        }
    )
    return settings
