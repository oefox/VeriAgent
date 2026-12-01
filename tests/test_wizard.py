"""Tests for quick-start guidance and generated integration templates."""

from __future__ import annotations

from pathlib import Path

from agent_eval.cases import EvalCase, MetricSpec, load_cases
from streamlit.testing.v1 import AppTest

import ui.preferences as preferences
from ui.cases_io import save_cases_yaml
from ui.templates import generate_integration_files

ROOT = Path(__file__).resolve().parent.parent


def test_generate_python_integration(tmp_path):
    created = generate_integration_files(tmp_path, "python")

    adapter = tmp_path / "agent_adapter.py"
    smoke = tmp_path / "testcases" / "smoke.yaml"
    eval_cases = tmp_path / "testcases" / "eval.yaml"
    memory_cases = tmp_path / "testcases" / "memory.yaml"
    assert adapter.exists()
    assert smoke.exists()
    assert eval_cases.exists()
    assert memory_cases.exists()
    assert adapter in created
    assert "AgentResult" in adapter.read_text(encoding="utf-8")
    assert load_cases(smoke)[0].metrics[0].name == "pattern_match"
    assert load_cases(eval_cases)[0].metrics[0].name == "answer_relevancy"
    assert load_cases(memory_cases)[0].conversation
    assert (tmp_path / "results").is_dir()


def test_generate_http_integration_does_not_overwrite(tmp_path):
    generate_integration_files(tmp_path, "http")
    adapter = tmp_path / "agent_adapter.py"
    assert not adapter.exists()

    smoke = tmp_path / "testcases" / "smoke.yaml"
    original = smoke.read_text(encoding="utf-8")
    generate_integration_files(tmp_path, "http")
    assert smoke.read_text(encoding="utf-8") == original


def test_quickstart_does_not_duplicate_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIAGENT_PROJECTS_DIR", str(tmp_path / "profiles"))
    monkeypatch.setenv("UI_LANG", "zh")
    monkeypatch.setattr(
        preferences,
        "PREFERENCES_PATH",
        tmp_path / "ui_preferences.json",
    )

    app = AppTest.from_file(ROOT / "ui" / "app.py", default_timeout=60)
    app.run()
    app.sidebar.radio[0].set_value("快速开始").run()

    assert [header.value for header in app.header] == ["快速开始"]
    assert {
        "打开配置",
        "打开用例",
        "打开运行",
    }.issubset({button.label for button in app.button})
    # Connection fields belong to Settings, not the quick-start page.
    assert "Python 模块路径" not in {field.label for field in app.text_input}
    assert "Agent HTTP 地址" not in {field.label for field in app.text_input}
    assert (tmp_path / "profiles" / "default.yaml").exists()

    for label, expected_header, page_label in (
        ("打开配置", "配置", "快速开始"),
        ("打开用例", "用例", "快速开始"),
        ("打开运行", "运行", "快速开始"),
    ):
        app.sidebar.radio[0].set_value(page_label).run()
        [button for button in app.button if button.label == label][0].click().run()
        assert [header.value for header in app.header] == [expected_header]


def test_cases_page_renders_multi_turn_fields(tmp_path, monkeypatch):
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir(parents=True)
    save_cases_yaml(
        cases_dir / "memory.yaml",
        [
            EvalCase(
                id="memory-001",
                name="Memory",
                conversation=["My name is Alex", "What is my name?"],
                metrics=[
                    MetricSpec(name="knowledge_retention")
                ],
            )
        ],
    )
    monkeypatch.setenv(
        "VERIAGENT_PROJECTS_DIR", str(tmp_path / "profiles")
    )
    monkeypatch.setenv("VERIAGENT_PROJECT", "default")
    monkeypatch.setenv("CASES_DIR", str(cases_dir))
    monkeypatch.setenv("UI_LANG", "zh")
    monkeypatch.setattr(
        preferences,
        "PREFERENCES_PATH",
        tmp_path / "ui_preferences.json",
    )

    app = AppTest.from_file(ROOT / "ui" / "app.py", default_timeout=60)
    app.run()
    app.sidebar.radio[0].set_value("用例").run()

    assert not list(app.exception)
    assert [header.value for header in app.header] == ["用例"]
    assert any(
        "多轮记忆指标" in caption.value for caption in app.caption
    )


def test_run_page_preflights_multi_turn_case(tmp_path, monkeypatch):
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir(parents=True)
    save_cases_yaml(
        cases_dir / "memory.yaml",
        [
            EvalCase(
                id="memory-001",
                name="Memory",
                conversation=["My name is Alex", "What is my name?"],
                metrics=[
                    MetricSpec(name="knowledge_retention")
                ],
            )
        ],
    )
    monkeypatch.setenv(
        "VERIAGENT_PROJECTS_DIR", str(tmp_path / "profiles")
    )
    monkeypatch.setenv("VERIAGENT_PROJECT", "default")
    monkeypatch.setenv("CASES_DIR", str(cases_dir))
    monkeypatch.setenv("UI_LANG", "zh")
    monkeypatch.setattr(
        preferences,
        "PREFERENCES_PATH",
        tmp_path / "ui_preferences.json",
    )

    app = AppTest.from_file(ROOT / "ui" / "app.py", default_timeout=60)
    app.run()
    app.sidebar.radio[0].set_value("运行").run()

    assert not list(app.exception)
    assert [header.value for header in app.header] == ["运行"]
    assert app.button
