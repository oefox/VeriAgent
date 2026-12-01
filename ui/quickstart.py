"""VeriAgent quick-start guide.

This page only creates a project shell and navigates to the real work pages.
Configuration, case generation and test execution stay on their own pages.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from agent_eval.profiles import (
    AgentConfig,
    ProjectConfig,
    apply_project_env,
    load_project,
    project_path,
    save_project,
)
from ui.i18n import PAGES, get_lang, t
from ui.preferences import active_project_name, set_active_project
from ui.store import list_runs


def _current_profile() -> ProjectConfig:
    return load_project(
        os.getenv("VERIAGENT_PROJECT") or active_project_name()
    )


def _navigate(page: str) -> None:
    st.session_state["nav_page_key"] = page
    st.session_state[f"nav_page_{get_lang()}"] = t(*PAGES[page])


def _valid_project_name(name: str) -> bool:
    return bool(name) and Path(name).name == name and name not in {".", ".."}


def render_quickstart() -> None:
    profile = _current_profile()
    settings = apply_project_env(profile)
    st.header(t("快速开始", "Getting Started"))
    st.caption(
        t(
            "这里是流程导航，不在本页重复配置。配置、用例、运行分别到对应页面完成。",
            "This page is a walkthrough only. Configuration, cases and runs "
            "stay on their dedicated pages.",
        )
    )
    st.caption(
        f"{t('当前项目', 'Current project')}: {profile.name}"
    )

    with st.expander(t("新建项目", "Create project")):
        new_name = st.text_input(
            t("项目名称", "Project name"),
            value="my-agent",
            key="quickstart_project_name",
        )
        if st.button(t("创建项目", "Create project")):
            if not _valid_project_name(new_name.strip()):
                st.error(
                    t(
                        "项目名称不能包含路径。",
                        "Project name cannot contain a path.",
                    )
                )
            elif project_path(new_name.strip()).exists():
                st.error(t("项目已存在。", "Project already exists."))
            else:
                new_profile = ProjectConfig(
                    name=new_name.strip(),
                    agent=AgentConfig(
                        type="demo",
                        path="agent_eval.agent:DemoAgent",
                    ),
                    judge=profile.judge.model_copy(deep=True),
                    cases_dir="testcases",
                    results_dir="results",
                    smoke_cases_file="smoke.yaml",
                    eval_cases_file="eval.yaml",
                )
                save_project(new_profile)
                set_active_project(new_profile.name)
                os.environ["VERIAGENT_PROJECT"] = new_profile.name
                st.rerun()

    cases_dir = Path(settings.cases_dir)
    case_files = (
        sorted(cases_dir.glob("*.yaml")) if cases_dir.exists() else []
    )
    run_count = len(list_runs())

    st.subheader(t("接入检查清单", "Onboarding checklist"))
    config_col, cases_col, run_col = st.columns(3)
    with config_col:
        with st.container(border=True):
            st.markdown(f"### 1. {t('配置模型和 Agent', 'Configure judge and Agent')}")
            st.caption(
                t(
                    "配置评测模型、Agent 地址/模块和连接测试。",
                    "Configure the judge model, Agent endpoint/module and connection test.",
                )
            )
            if settings.judge_available():
                st.success(t("评测模型已配置", "Judge model configured"))
            else:
                st.warning(t("评测模型未配置", "Judge model not configured"))
            st.caption(f"Agent: {settings.agent_path}")
            st.button(
                t("打开配置", "Open Settings"),
                key="quickstart_settings",
                on_click=_navigate,
                args=("settings",),
            )

    with cases_col:
        with st.container(border=True):
            st.markdown(f"### 2. {t('准备用例', 'Prepare cases')}")
            st.caption(
                t(
                    "在用例页新建、导入或生成示例用例。",
                    "Create, import or generate starter cases on the Cases page.",
                )
            )
            st.metric(t("用例文件", "Case files"), len(case_files))
            st.button(
                t("打开用例", "Open Cases"),
                key="quickstart_cases",
                on_click=_navigate,
                args=("cases",),
            )

    with run_col:
        with st.container(border=True):
            st.markdown(f"### 3. {t('运行评测', 'Run evaluation')}")
            st.caption(
                t(
                    "选择用例、启动后台任务并查看结果。",
                    "Select cases, start a background job and inspect results.",
                )
            )
            st.metric(t("已有运行", "Existing runs"), run_count)
            st.button(
                t("打开运行", "Open Run"),
                key="quickstart_run",
                on_click=_navigate,
                args=("run",),
            )

    with st.expander(t("接入文档", "Integration docs")):
        st.markdown(
            t(
                "详细说明见 `docs/ONBOARDING_AGENT.md`。",
                "See `docs/ONBOARDING_AGENT.md` for the full guide.",
            )
        )
