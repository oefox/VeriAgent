"""Profile storage, migration and effective-settings tests."""

from __future__ import annotations

from agent_eval.profiles import (
    AgentConfig,
    JudgeConfig,
    ProjectConfig,
    load_project,
    save_project,
    settings_from_project,
)


def test_default_profile_and_effective_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIAGENT_PROJECTS_DIR", str(tmp_path / "profiles"))
    monkeypatch.setenv("AGENT_PATH", "agent_eval.agent:DemoAgent")
    monkeypatch.setenv("CASES_DIR", "testcases")
    monkeypatch.setenv("RESULTS_DIR", "results")
    monkeypatch.setenv("EVAL_PROVIDER", "deepseek")
    monkeypatch.setenv("EVAL_MODEL", "deepseek-flash")

    profile = load_project()
    assert profile.name == "default"
    assert profile.agent.type == "demo"
    assert (tmp_path / "profiles" / "default.yaml").exists()

    settings = settings_from_project(profile)
    assert settings.agent_path == "agent_eval.agent:DemoAgent"
    assert settings.cases_dir.endswith("testcases")
    assert settings.results_dir.endswith("results")
    assert settings.eval_provider == "deepseek"
    assert settings.eval_model == "deepseek-flash"


def test_save_project_strips_secret_env(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIAGENT_PROJECTS_DIR", str(tmp_path / "profiles"))
    profile = ProjectConfig(
        name="custom",
        agent=AgentConfig(
            type="http",
            path="agents.http_agent:HttpAgent",
            env={
                "AGENT_HTTP_URL": "http://127.0.0.1:9000/chat",
                "AGENT_HTTP_API_KEY": "should-not-be-saved",
            },
        ),
        judge=JudgeConfig(provider="deepseek", model="deepseek-flash"),
    )
    path = save_project(profile)
    text = path.read_text(encoding="utf-8")
    assert "AGENT_HTTP_URL" in text
    assert "should-not-be-saved" not in text
    assert "AGENT_HTTP_API_KEY" not in text
