"""UI-only preferences stored outside .env and secrets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agent_eval.config import PROJECT_ROOT

PREFERENCES_PATH = PROJECT_ROOT / "ui_preferences.json"


def load_preferences() -> dict[str, Any]:
    if not PREFERENCES_PATH.exists():
        return {}
    try:
        data = json.loads(PREFERENCES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_preferences(updates: dict[str, Any]) -> None:
    data = load_preferences()
    data.update(updates)
    tmp = PREFERENCES_PATH.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, PREFERENCES_PATH)


def active_project_name() -> str | None:
    return load_preferences().get("active_project")


def set_active_project(name: str) -> None:
    save_preferences({"active_project": name})


def language_preference() -> str:
    return load_preferences().get("lang", "zh")


def set_language_preference(lang: str) -> None:
    save_preferences({"lang": lang if lang in {"zh", "en"} else "zh"})
