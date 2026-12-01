"""Small Chinese/English UI translation helper."""

from __future__ import annotations

import streamlit as st

LANG_OPTIONS = {"中文": "zh", "English": "en"}
PAGES = {
    "wizard": ("快速开始", "Getting Started"),
    "settings": ("配置", "Settings"),
    "cases": ("用例", "Cases"),
    "run": ("运行", "Run"),
    "history": ("历史", "History"),
}
AGENT_TYPES = {
    "demo": ("内置 Demo", "Built-in Demo"),
    "http": ("通用 HTTP", "Generic HTTP"),
    "python": ("Python 模块", "Python module"),
}


def get_lang() -> str:
    return st.session_state.get("lang", "zh")


def set_lang(code: str) -> None:
    st.session_state["lang"] = code if code in LANG_OPTIONS.values() else "zh"


def t(zh: str, en: str) -> str:
    return en if get_lang() == "en" else zh


def status_label(status: str) -> str:
    zh = {
        "running": "运行中",
        "cancelling": "取消中",
        "completed": "已完成",
        "cancelled": "已取消",
        "interrupted": "已中断",
        "failed": "失败",
    }.get(status, status)
    en = status.replace("_", " ").title()
    return t(zh, en)


def translate_case_error(text: str) -> str:
    if get_lang() == "zh" or not text:
        return text
    replacements = {
        "没有可保存的行": "No rows to save",
        "请至少填写一条用例名称": "Fill in at least one case name",
        ": 输入不能为空": ": Input cannot be empty",
        ": 会话 JSON 无效（": ": Invalid conversation JSON (",
        ": 参数 JSON 无效（": ": Invalid params JSON (",
        ": 阈值必须是数字": ": Threshold must be numeric",
        ": 至少配置一个指标": ": Configure at least one metric",
    }
    result = text
    for zh, en in replacements.items():
        result = result.replace(zh, en)
    return result


def translate_runtime_error(text: str | None) -> str:
    if not text or get_lang() == "zh":
        return text or ""
    return text.replace(
        "该指标需要轨迹数据，但 Agent 没有返回 trajectory/trace。"
        "请检查适配器的轨迹采集配置。",
        "This metric requires trajectory data, but the Agent did not return "
        "trajectory/trace. Check the adapter's trajectory capture settings.",
    ).replace(
        "该用例没有配置指标",
        "No metrics configured for this case",
    )


def localize_columns(frame, mapping: dict[str, str]):
    """Rename a DataFrame's Chinese display columns for English mode."""
    return frame.rename(
        columns={
            zh: (en if get_lang() == "en" else zh)
            for zh, en in mapping.items()
        }
    )
