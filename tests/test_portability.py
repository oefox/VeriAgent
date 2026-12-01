"""Guard against hard-coded developer paths and secret-file regressions."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = (
    "D:\\auto_test",
    "C:\\Users\\ES",
    "C:\\work",
)


def test_docs_do_not_hardcode_local_paths():
    files = [ROOT / "README.md", ROOT / ".env.example"]
    files.extend(sorted((ROOT / "docs").glob("*.md")))

    for path in files:
        text = path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN:
            assert forbidden not in text, (
                f"{path.relative_to(ROOT)} contains a hard-coded path: "
                f"{forbidden}"
            )


def test_gitignore_protects_local_secrets_and_runtime_data():
    content = (ROOT / ".gitignore").read_text(encoding="utf-8")
    required = (
        ".env",
        ".venv/",
        "results/",
        "projects/",
        "ui_preferences.json",
        ".streamlit/secrets.toml",
    )
    for entry in required:
        assert entry in content, f".gitignore must protect {entry}"


def test_env_example_contains_secrets_only():
    content = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "EVAL_API_KEY" in content
    for non_secret in (
        "AGENT_PATH",
        "CASES_DIR",
        "RESULTS_DIR",
        "EVAL_PROVIDER",
        "EVAL_MODEL",
        "UI_LANG",
    ):
        assert non_secret not in content, (
            f".env.example should not contain project setting {non_secret}"
        )
