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
        ".streamlit/secrets.toml",
    )
    for entry in required:
        assert entry in content, f".gitignore must protect {entry}"
