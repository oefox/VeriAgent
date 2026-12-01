"""VeriAgent: DeepEval + Streamlit local evaluation platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_eval.agent import resolve_agent
from agent_eval.cases import EvalCase, MetricSpec, load_cases
from agent_eval.config import Settings
from agent_eval.metrics import LLM_METRICS, NO_LLM_METRICS, TRACE_METRICS
from ui.cases_io import (
    CASE_COLUMNS,
    cases_to_rows,
    has_advanced_fields,
    rows_to_cases,
    save_cases_yaml,
)
from ui.compare import compare_runs
from ui.i18n import (
    AGENT_TYPES,
    LANG_OPTIONS,
    PAGES,
    get_lang,
    localize_columns,
    set_lang,
    status_label,
    t,
    translate_case_error,
    translate_runtime_error,
)
from ui.jobs import (
    cancel_job,
    get_job,
    job_as_run,
    list_jobs,
    resume_job,
    start_job,
)
from ui.store import (
    env_value,
    list_runs,
    load_run,
    mask_secret,
    save_env_values,
)

st.set_page_config(
    page_title="VeriAgent",
    page_icon="🧪",
    layout="wide",
)

METRIC_OPTIONS = sorted(LLM_METRICS | NO_LLM_METRICS)
EVAL_PROVIDERS = ["openai", "deepseek", "none"]
STATUS_ICONS = {
    "running": "🟡",
    "cancelling": "⏳",
    "completed": "✅",
    "cancelled": "⚪",
    "interrupted": "⏸️",
    "failed": "❌",
}

CASE_COLUMN_LABELS = {
    "用例名称": "Case name",
    "输入": "Input",
    "期望输出": "Expected output",
    "指标": "Metric",
    "阈值": "Threshold",
    "参数(JSON)": "Params (JSON)",
    "标签": "Tags",
}
TRAJECTORY_COLUMN_LABELS = {
    "序号": "No.",
    "层级": "Depth",
    "类型": "Type",
    "名称": "Name",
    "输入": "Input",
    "输出": "Output",
}
COMPARE_COLUMN_LABELS = {
    "用例": "Case",
    "指标": "Metric",
    "基线分数": "Baseline score",
    "候选分数": "Candidate score",
    "变化": "Delta",
    "基线结果": "Baseline result",
    "候选结果": "Candidate result",
    "状态": "Status",
}


def current_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()


def judge_label(settings: Settings) -> str:
    model = settings.resolved_model() or t("默认", "default")
    return f"{settings.eval_provider} / {model}"


def localize_compare_frame(frame):
    if get_lang() == "zh":
        return frame
    localized = frame.copy()
    if "状态" in localized.columns:
        localized["状态"] = localized["状态"].map(
            {
                "提升": "Improved",
                "回归": "Regressed",
                "持平": "Unchanged",
                "新增指标": "Added",
                "缺失指标": "Missing",
                "无法比较": "Incomparable",
            }
        ).fillna(localized["状态"])
    for column in ("基线结果", "候选结果"):
        if column in localized.columns:
            localized[column] = localized[column].map(
                {"通过": "Passed", "失败": "Failed"}
            ).fillna(localized[column])
    return localize_columns(localized, COMPARE_COLUMN_LABELS)


def case_dir(settings: Settings) -> Path:
    return settings.project_path(settings.cases_dir)


def case_files(settings: Settings) -> list[Path]:
    directory = case_dir(settings)
    return sorted(directory.glob("*.yaml")) if directory.exists() else []


def preferred_case_name(files: list[Path], settings: Settings | None) -> str:
    names = [path.name for path in files]
    for candidate in ("smoke.yaml", "eval.yaml", "trajectory_smoke.yaml"):
        if candidate in names:
            return candidate
    return names[0]


def load_cases_safe(path: Path) -> list[EvalCase] | None:
    try:
        return load_cases(path)
    except Exception as exc:
        st.error(
            f"{t('用例加载失败', 'Failed to load cases')}: "
            f"{type(exc).__name__}: {exc}"
        )
        return None


def key_for_provider(provider: str) -> str:
    if env_value("EVAL_API_KEY"):
        return env_value("EVAL_API_KEY")
    if provider == "deepseek":
        return env_value("DEEPSEEK_API_KEY")
    return env_value("OPENAI_API_KEY")


def model_text(value: object) -> str:
    if isinstance(value, tuple):
        return str(value[0])
    return str(value)


def float_env(key: str, default: float) -> float:
    try:
        return float(env_value(key, str(default)) or default)
    except ValueError:
        return default


def page_config(settings: Settings) -> None:
    st.header(t("配置", "Settings"))
    st.caption(
        t(
            "Key 只写入本机 .env；界面和运行结果都不会展示完整 Key。",
            "API keys are written only to the local .env. "
            "The UI and run results never display the full key.",
        )
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.subheader(t("评测模型", "Judge model"))
        st.caption(
            f"{t('当前', 'Current')}: {judge_label(settings)} · "
            f"Key: {mask_secret(key_for_provider(settings.eval_provider))}"
        )
        with st.form("eval_model_form"):
            provider = st.selectbox(
                t("提供方", "Provider"),
                EVAL_PROVIDERS,
                index=(
                    EVAL_PROVIDERS.index(settings.eval_provider)
                    if settings.eval_provider in EVAL_PROVIDERS
                    else 0
                ),
                key="eval_provider_select",
            )
            model = st.text_input(
                t("模型名", "Model"),
                value=env_value("EVAL_MODEL", settings.eval_model or ""),
                placeholder=t(
                    "留空使用默认模型", "Leave empty for default model"
                ),
            )
            api_key = st.text_input(
                "API Key",
                value="",
                type="password",
                placeholder=t(
                    "已配置时留空保持不变",
                    "Leave blank to keep existing key",
                ),
            )
            base_url = st.text_input(
                t("Base URL（可选）", "Base URL (optional)"),
                value=env_value("EVAL_BASE_URL", settings.eval_base_url or ""),
            )
            temperature = st.number_input(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=float_env("TEMPERATURE", 0.0),
                step=0.1,
            )
            save_eval = st.form_submit_button(
                t("保存评测配置", "Save judge config"), type="primary"
            )

        if save_eval:
            updates = {
                "EVAL_PROVIDER": provider,
                "EVAL_MODEL": model.strip(),
                "EVAL_BASE_URL": base_url.strip(),
                "TEMPERATURE": str(temperature),
            }
            if api_key.strip():
                updates["EVAL_API_KEY"] = api_key.strip()
            save_env_values(updates)
            st.success(t("评测配置已保存", "Judge config saved"))
            st.rerun()

        if st.button(t("清除已保存的评测 Key", "Clear saved judge key")):
            save_env_values({"EVAL_API_KEY": ""})
            st.success(t("已清除", "Cleared"))
            st.rerun()

        if st.button(
            t(
                "测试评测模型连接（会产生一次调用）",
                "Test judge connection (makes one API call)",
            )
        ):
            try:
                current = current_settings()
                judge = current.build_judge_model()
                if judge is None:
                    st.error(
                        t(
                            "当前没有可用的评测模型配置，请先填写提供方和 Key。",
                            "No judge model is configured. "
                            "Fill in the provider and API key first.",
                        )
                    )
                else:
                    with st.spinner(
                        t("正在调用评测模型...", "Calling judge model...")
                    ):
                        result = judge.generate(
                            "Reply with the single word OK."
                        )
                    st.success(
                        t("评测模型连接成功", "Judge connection successful")
                    )
                    st.code(model_text(result))
            except Exception as exc:
                st.error(
                    f"{t('连接失败', 'Connection failed')}: "
                    f"{type(exc).__name__}: {exc}"
                )

    with right:
        st.subheader(t("被测 Agent", "Agent under test"))
        current_agent_path = env_value("AGENT_PATH", settings.agent_path)
        if "http_agent" in current_agent_path:
            current_type = "http"
        elif "DemoAgent" in current_agent_path:
            current_type = "demo"
        else:
            current_type = "python"
        agent_type = st.selectbox(
            t("接入方式", "Integration type"),
            [
                t(*AGENT_TYPES[key])
                for key in AGENT_TYPES
            ],
            index=list(AGENT_TYPES).index(current_type),
            key=f"agent_type_select_{get_lang()}",
        )
        agent_type = list(AGENT_TYPES)[
            [
                t(*AGENT_TYPES[key])
                for key in AGENT_TYPES
            ].index(agent_type)
        ]
        st.caption(f"{t('当前', 'Current')}: {current_agent_path}")

        with st.form("agent_form"):
            updates: dict[str, str] = {}
            if agent_type == "demo":
                updates = {
                    "AGENT_PATH": "agent_eval.agent:DemoAgent",
                }
            elif agent_type == "http":
                http_url = st.text_input(
                    t("Agent HTTP 地址", "Agent HTTP URL"),
                    value=env_value("AGENT_HTTP_URL"),
                    placeholder="http://127.0.0.1:8000/chat",
                )
                http_key = st.text_input(
                    t("HTTP Bearer Token（可选）", "HTTP Bearer Token (optional)"),
                    value="",
                    type="password",
                    placeholder=t(
                        "已配置时留空保持不变",
                        "Leave blank to keep existing token",
                    ),
                )
                http_input = st.text_input(
                    t("请求问题字段", "Request input field"),
                    value=env_value("AGENT_HTTP_INPUT_FIELD", "input"),
                )
                http_output = st.text_input(
                    t("响应回答路径", "Response output path"),
                    value=env_value("AGENT_HTTP_OUTPUT_FIELD", "output"),
                )
                http_context = st.text_input(
                    t("响应上下文路径", "Response context path"),
                    value=env_value(
                        "AGENT_HTTP_CONTEXT_FIELD", "retrieval_context"
                    ),
                )
                http_tools = st.text_input(
                    t("响应工具路径", "Response tools path"),
                    value=env_value(
                        "AGENT_HTTP_TOOLS_FIELD", "tools_called"
                    ),
                )
                updates = {
                    "AGENT_PATH": "agents.http_agent:HttpAgent",
                    "AGENT_HTTP_URL": http_url.strip(),
                    "AGENT_HTTP_INPUT_FIELD": http_input.strip(),
                    "AGENT_HTTP_OUTPUT_FIELD": http_output.strip(),
                    "AGENT_HTTP_CONTEXT_FIELD": http_context.strip(),
                    "AGENT_HTTP_TOOLS_FIELD": http_tools.strip(),
                }
                if http_key.strip():
                    updates["AGENT_HTTP_API_KEY"] = http_key.strip()
            else:
                agent_path = st.text_input(
                    t("Python 模块路径", "Python module path"),
                    value=current_agent_path,
                    placeholder="my_package.agent:MyAgent",
                )
                extra_path = st.text_input(
                    t("外部集成路径", "External integration path"),
                    value=env_value("AGENT_EXTRA_PATH"),
                    placeholder=r"C:\path\to\integration",
                    help=t(
                        "多个路径用分号 ; 分隔；平台会把这些目录加入 import 路径。",
                        "Separate multiple paths with ';'. "
                        "These directories are added to Python's import path.",
                    ),
                )
                updates = {
                    "AGENT_PATH": agent_path.strip(),
                    "AGENT_EXTRA_PATH": extra_path.strip(),
                }

            save_agent = st.form_submit_button(
                t("保存 Agent 配置", "Save Agent config"), type="primary"
            )

        if save_agent:
            save_env_values(updates)
            st.success(t("Agent 配置已保存", "Agent config saved"))
            st.rerun()

        if st.button(
            t(
                "测试 Agent 连接（会发送一条测试消息）",
                "Test Agent connection (sends one test message)",
            )
        ):
            try:
                current = current_settings()
                agent = resolve_agent(current.agent_path)
                if hasattr(agent, "is_ready") and not agent.is_ready():
                    st.error(
                        t(
                            "被测 Agent 服务未就绪，请先启动对应服务或检查连接配置。",
                            "The Agent service is not ready. "
                            "Start it or check the connection settings.",
                        )
                    )
                else:
                    with st.spinner(
                        t("正在调用被测 Agent...", "Calling Agent...")
                    ):
                        result = agent.run(
                            t(
                                "你好，请只回复 OK",
                                "Hello, reply with OK only",
                            )
                        )
                    st.success(t("Agent 连接成功", "Agent connection successful"))
                    st.code(result.output)
                    st.caption(
                        f"{t('工具调用', 'Tool calls')}: "
                        f"{len(result.tools_called)}"
                    )
            except Exception as exc:
                st.error(
                    f"{t('Agent 调用失败', 'Agent call failed')}: "
                    f"{type(exc).__name__}: {exc}"
                )

    st.divider()
    st.subheader(t("平台设置", "Platform settings"))
    with st.form("paths_form"):
        cases_dir_value = st.text_input(
            t("用例目录", "Cases directory"),
            value=env_value("CASES_DIR", settings.cases_dir),
            help=t(
                "相对路径按平台目录解析；外部集成可以使用绝对路径。",
                "Relative paths are resolved from the platform directory. "
                "External integrations may use absolute paths.",
            ),
        )
        save_paths = st.form_submit_button(
            t("保存用例目录", "Save cases directory")
        )
    if save_paths:
        save_env_values(
            {"CASES_DIR": cases_dir_value.strip() or "testcases"}
        )
        st.success(t("用例目录已保存", "Cases directory saved"))
        st.rerun()


def page_cases(settings: Settings) -> None:
    st.header(t("用例", "Cases"))
    files = case_files(settings)
    if not files:
        st.warning(
            t(
                "用例目录下没有 YAML 用例文件。",
                "No YAML case files found in the cases directory.",
            )
        )
        return

    file_names = [p.name for p in files]
    selected_name = st.selectbox(
        t("用例文件", "Case file"),
        file_names,
        index=file_names.index(preferred_case_name(files, settings)),
        key="cases_file_select",
    )
    path = case_dir(settings) / selected_name
    cases = load_cases_safe(path)
    if cases is None:
        return

    st.caption(
        f"{t('共', 'Total')} {len(cases)} {t('条用例', 'case(s)')}"
    )
    st.caption(
        t(
            "轨迹指标：agent_loop_detection / step_efficiency / "
            "plan_adherence / plan_quality。外部 Agent 需要返回 trajectory/trace；"
            "plan_adherence / plan_quality 需要轨迹里有计划或推理信息。",
            "Trajectory metrics: agent_loop_detection / step_efficiency / "
            "plan_adherence / plan_quality. The Agent adapter must return "
            "trajectory/trace. plan_adherence / plan_quality require plan or "
            "reasoning information in the trace.",
        )
    )
    if has_advanced_fields(cases):
        st.warning(
            t(
                "该文件包含 retrieval_context / tools 等高级字段。"
                "表格编辑不会丢失它们（按用例名保留），但新增用例需要通过 YAML 添加高级字段。",
                "This file contains advanced fields such as retrieval_context/tools. "
                "Table editing preserves them by case name, but new cases must use "
                "YAML to add advanced fields.",
            )
        )

    edit_modes = {
        "table": ("表格编辑", "Table editor"),
        "yaml": ("YAML 高级编辑", "YAML advanced editor"),
    }
    mode_labels = [t(*edit_modes[key]) for key in edit_modes]
    selected_mode = st.radio(
        t("编辑方式", "Edit mode"),
        mode_labels,
        horizontal=True,
        key=f"edit_mode_{get_lang()}",
    )
    mode = list(edit_modes)[mode_labels.index(selected_mode)]

    if mode == "table":
        frame = cases_to_rows(cases)
        edited = st.data_editor(
            frame,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "用例名称": st.column_config.TextColumn(
                    t("用例名称", CASE_COLUMN_LABELS["用例名称"])
                ),
                "输入": st.column_config.TextColumn(
                    t("输入", CASE_COLUMN_LABELS["输入"]), width="large"
                ),
                "期望输出": st.column_config.TextColumn(
                    t("期望输出", CASE_COLUMN_LABELS["期望输出"]),
                    width="medium",
                ),
                "指标": st.column_config.SelectboxColumn(
                    t("指标", CASE_COLUMN_LABELS["指标"]),
                    options=METRIC_OPTIONS,
                ),
                "阈值": st.column_config.NumberColumn(
                    t("阈值", CASE_COLUMN_LABELS["阈值"]),
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    format="%.2f",
                ),
                "参数(JSON)": st.column_config.TextColumn(
                    t("参数(JSON)", CASE_COLUMN_LABELS["参数(JSON)"]),
                    width="medium",
                ),
                "标签": st.column_config.TextColumn(
                    t("标签", CASE_COLUMN_LABELS["标签"])
                ),
            },
        )
        st.caption(
            t(
                "一行一个指标；同一用例可重复填写多行来配置多个指标。"
                'pattern_match 需要参数 {"pattern": ".*"}。',
                "One row per metric. Repeat a case name to add multiple metrics. "
                'pattern_match requires {"pattern": ".*"}.',
            )
        )
        if st.button(t("保存表格", "Save table"), type="primary"):
            new_cases, errors = rows_to_cases(edited)
            if errors:
                st.error(
                    "\n\n".join(
                        translate_case_error(error) for error in errors
                    )
                )
            else:
                old_by_name = {case.name: case for case in cases}
                for case in new_cases:
                    old = old_by_name.get(case.name)
                    if old:
                        case.retrieval_context = old.retrieval_context
                        case.expected_tools = old.expected_tools
                        case.available_tools = old.available_tools
                save_cases_yaml(path, new_cases)
                st.success(
                    f"{t('已保存', 'Saved')} {len(new_cases)} "
                    f"{t('条用例', 'case(s)')}"
                )
                st.rerun()
    else:
        text = st.text_area(
            t("YAML 内容", "YAML content"),
            value=path.read_text(encoding="utf-8"),
            height=520,
        )
        check_col, save_col = st.columns(2)
        with check_col:
            if st.button(t("校验 YAML", "Validate YAML")):
                try:
                    raw = yaml.safe_load(text) or []
                    if not isinstance(raw, list):
                        raise ValueError(
                            t(
                                "YAML 顶层必须是列表",
                                "YAML root must be a list",
                            )
                        )
                    parsed = [EvalCase.model_validate(item) for item in raw]
                    st.success(
                        t(
                            f"校验通过，共 {len(parsed)} 条用例",
                            f"Validation passed: {len(parsed)} case(s)",
                        )
                    )
                    st.dataframe(
                        localize_columns(
                            cases_to_rows(parsed), CASE_COLUMN_LABELS
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                except Exception as exc:
                    st.error(
                        f"{t('校验失败', 'Validation failed')}: "
                        f"{type(exc).__name__}: {exc}"
                    )
        with save_col:
            if st.button(t("保存 YAML", "Save YAML"), type="primary"):
                try:
                    raw = yaml.safe_load(text) or []
                    if not isinstance(raw, list):
                        raise ValueError(
                            t(
                                "YAML 顶层必须是列表",
                                "YAML root must be a list",
                            )
                        )
                    [EvalCase.model_validate(item) for item in raw]
                    path.write_text(text, encoding="utf-8")
                    st.success(t("已保存", "Saved"))
                    st.rerun()
                except Exception as exc:
                    st.error(
                        f"{t('保存失败', 'Save failed')}: "
                        f"{type(exc).__name__}: {exc}"
                    )

    with st.expander(t("新建用例文件", "Create case file")):
        new_name = st.text_input(
            t("文件名", "File name"),
            value="new_cases.yaml",
            key="new_case_file",
        )
        if st.button(t("创建文件", "Create file")):
            if not new_name.endswith((".yaml", ".yml")):
                st.error(
                    t(
                        "文件名必须以 .yaml 或 .yml 结尾",
                        "File name must end with .yaml or .yml",
                    )
                )
            elif Path(new_name).name != new_name:
                st.error(t("文件名不能包含路径", "File name cannot contain a path"))
            else:
                new_path = case_dir(settings) / new_name
                if new_path.exists():
                    st.error(t("文件已存在", "File already exists"))
                else:
                    save_cases_yaml(
                        new_path,
                        [
                            EvalCase(
                                name=t("新用例", "New case"),
                                input=t("你好", "Hello"),
                                metrics=[
                                    MetricSpec(
                                        name="pattern_match",
                                        threshold=1.0,
                                        params={"pattern": ".*"},
                                    )
                                ],
                                tags=["new"],
                            )
                        ],
                    )
                    st.success(
                        f"{t('已创建', 'Created')} {new_name}"
                    )
                    st.rerun()


def render_run(run: dict) -> None:
    summary = run.get("summary", {})
    st.subheader(f"{t('运行结果', 'Run results')} · {run['created_at']}")
    st.caption(
        f"Agent: {run['agent']} · {t('评测模型', 'Judge')}: {run['judge']} · "
        f"{t('用例文件', 'Case file')}: {run['cases_file']}"
    )

    labels = {
        "case": t("用例", "Case"),
        "input": t("输入", "Input"),
        "output": t("Agent 输出", "Agent output"),
        "metric": t("指标", "Metric"),
        "score": t("分数", "Score"),
        "threshold": t("阈值", "Threshold"),
        "result": t("结果", "Result"),
        "reason": t("原因/错误", "Reason/Error"),
        "elapsed": t("耗时(s)", "Elapsed(s)"),
    }
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        t("通过率", "Pass rate"),
        f"{(summary.get('pass_rate') or 0):.0%}",
    )
    c2.metric(
        t("用例", "Cases"),
        f"{summary.get('passed_cases', 0)}/{summary.get('total_cases', 0)}",
    )
    c3.metric(
        t("指标", "Metrics"),
        f"{summary.get('passed_metrics', 0)}/{summary.get('total_metrics', 0)}",
    )
    c4.metric(t("耗时", "Elapsed"), f"{run.get('elapsed', 0):.1f}s")

    rows = []
    for case_result in run["results"]:
        for metric in case_result["metrics"]:
            rows.append(
                {
                    labels["case"]: case_result["name"],
                    labels["input"]: case_result["input"],
                    labels["output"]: case_result.get("actual_output") or "",
                    labels["metric"]: metric["metric"],
                    labels["score"]: metric["score"],
                    labels["threshold"]: metric["threshold"],
                    labels["result"]: (
                        t("通过", "Passed")
                        if metric["success"]
                        else t("失败", "Failed")
                    ),
                    labels["reason"]: metric.get("reason")
                    or translate_runtime_error(metric.get("error"))
                    or "",
                    labels["elapsed"]: metric.get("elapsed", 0.0),
                }
            )
    frame = pd.DataFrame(rows)
    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
        column_config={
            labels["input"]: st.column_config.TextColumn(
                labels["input"], width="large"
            ),
            labels["output"]: st.column_config.TextColumn(
                labels["output"], width="large"
            ),
            labels["score"]: st.column_config.NumberColumn(
                labels["score"], format="%.2f"
            ),
            labels["threshold"]: st.column_config.NumberColumn(
                labels["threshold"], format="%.2f"
            ),
            labels["reason"]: st.column_config.TextColumn(
                labels["reason"], width="large"
            ),
            labels["elapsed"]: st.column_config.NumberColumn(
                labels["elapsed"], format="%.2f"
            ),
        },
    )

    failed = [r for r in run["results"] if not r["success"]]
    if failed:
        with st.expander(
            t(
                f"失败详情（{len(failed)} 条用例）",
                f"Failure details ({len(failed)} case(s))",
            )
        ):
            for case_result in failed:
                st.markdown(f"**{case_result['name']}**")
                if case_result.get("agent_error"):
                    st.error(case_result["agent_error"])
                for metric in case_result["metrics"]:
                    if not metric["success"]:
                        st.caption(
                            f"{metric['metric']}: "
                            f"{translate_runtime_error(metric.get('error')) or metric.get('reason') or t('未通过', 'Failed')}"
                        )

    trace_cases = [
        case for case in run["results"] if case.get("trace")
    ]
    with st.expander(
        t(
            f"查看轨迹（{len(trace_cases)} 条）",
            f"View trajectories ({len(trace_cases)})",
        )
    ):
        if not trace_cases:
            st.info(
                t(
                    "这次运行没有轨迹数据。"
                    "请让 Agent 适配器返回 AgentResult.trajectory 或 trace。",
                    "This run has no trajectory data. "
                    "Make the Agent adapter return AgentResult.trajectory or trace.",
                )
            )
        else:
            trace_labels = [
                f"{idx + 1}. {case['name']}"
                for idx, case in enumerate(trace_cases)
            ]
            selected_trace = st.selectbox(
                t("选择要查看的轨迹", "Select trajectory"),
                trace_labels,
                key=f"trace_select_{run['run_id']}",
            )
            trace_case = trace_cases[trace_labels.index(selected_trace)]
            trajectory = trace_case.get("trajectory") or []
            st.caption(
                f"{t('步骤数', 'Steps')}: {max(len(trajectory) - 1, 0)} · "
                f"{t('Agent 输出', 'Agent output')}: {trace_case.get('actual_output') or ''}"
            )
            if trajectory:
                trajectory_frame = localize_columns(
                    pd.DataFrame(trajectory), TRAJECTORY_COLUMN_LABELS
                )
                st.dataframe(
                    trajectory_frame,
                    width="stretch",
                    hide_index=True,
                )
            with st.expander(t("查看原始轨迹 JSON", "View raw trajectory JSON")):
                st.json(trace_case.get("trace"))
            st.download_button(
                t("下载轨迹 JSON", "Download trajectory JSON"),
                data=json.dumps(
                    trace_case.get("trace"),
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                file_name=f"{run['run_id']}_{trace_case['name']}_trace.json",
                mime="application/json",
            )

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            t("下载 JSON", "Download JSON"),
            data=json.dumps(run, ensure_ascii=False, indent=2, default=str),
            file_name=f"{run['run_id']}.json",
            mime="application/json",
            width="stretch",
        )
    with download_col2:
        st.download_button(
            t("下载 CSV", "Download CSV"),
            data=frame.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{run['run_id']}.csv",
            mime="text/csv",
            width="stretch",
        )


@st.fragment(run_every="2s")
def render_job_monitor(job_id: str) -> None:
    job = get_job(job_id)
    if not job:
        st.warning(
            t(
                "任务不存在或已被清理。",
                "Job not found or has been cleaned up.",
            )
        )
        return

    status = job.get("status", "unknown")
    icon = STATUS_ICONS.get(status, "•")
    st.subheader(
        f"{icon} {t('后台任务', 'Background job')} · {job_id}"
    )
    progress_text = (
        job.get("message") or status_label(status)
        if get_lang() == "zh"
        else f"{status_label(status)} · {job.get('current_case') or ''}"
    )
    st.progress(
        min(max(float(job.get("progress") or 0.0), 0.0), 1.0),
        text=progress_text,
    )

    summary = job.get("summary") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("状态", "Status"), status_label(status))
    c2.metric(
        t("进度", "Progress"),
        f"{job.get('completed', 0)}/{job.get('total', 0)}",
    )
    c3.metric(
        t("通过率", "Pass rate"),
        f"{(summary.get('pass_rate') or 0):.0%}",
    )
    c4.metric(t("耗时", "Elapsed"), f"{job.get('elapsed', 0.0):.1f}s")
    st.caption(
        f"{t('当前', 'Current')}: {job.get('current_case') or '—'}"
    )

    action_col1, action_col2 = st.columns(2)
    with action_col1:
        if status in {"running", "cancelling"}:
            if st.button(
                t("取消任务", "Cancel job"),
                key=f"cancel_{job_id}",
                disabled=status == "cancelling",
            ):
                cancel_job(job_id)
                st.rerun()
    with action_col2:
        pending = job.get("case_snapshots") or []
        if status in {"interrupted", "cancelled", "failed"} and pending:
            if st.button(
                t("继续剩余用例", "Resume remaining cases"),
                key=f"resume_{job_id}",
                type="primary",
            ):
                try:
                    current = current_settings()
                    needs_llm = any(
                        metric.get("name") in LLM_METRICS
                        for case in pending
                        for metric in (case.get("metrics") or [])
                    )
                    judge_model = current.build_judge_model()
                    if needs_llm and judge_model is None:
                        st.error(
                            t(
                                "剩余用例包含 LLM 指标，但当前没有可用的评测模型。",
                                "Remaining cases use LLM metrics, "
                                "but no judge model is available.",
                            )
                        )
                        return
                    agent = resolve_agent(current.agent_path)
                    if hasattr(agent, "is_ready") and not agent.is_ready():
                        st.error(
                            t(
                                "被测 Agent 服务未就绪，无法继续任务。",
                                "The Agent service is not ready; cannot resume.",
                            )
                        )
                        return
                    resumed = resume_job(job_id, agent, judge_model)
                    st.session_state["active_job_id"] = resumed["job_id"]
                    st.rerun()
                except Exception as exc:
                    st.error(
                        f"{t('继续任务失败', 'Resume failed')}: "
                        f"{type(exc).__name__}: {exc}"
                    )

    if job.get("error"):
        with st.expander(t("任务错误", "Job error")):
            st.code(job["error"])

    if job.get("results"):
        st.divider()
        if status != "completed":
            st.caption(
                t(
                    "以下是已完成的部分结果",
                    "Partial results from completed cases",
                )
            )
        render_run(job_as_run(job))


def page_run(settings: Settings) -> None:
    st.header(t("运行", "Run"))
    files = case_files(settings)
    if not files:
        st.warning(
            t(
                "用例目录下没有 YAML 用例文件。",
                "No YAML case files found in the cases directory.",
            )
        )
        return

    file_names = [p.name for p in files]
    selected_name = st.selectbox(
        t("用例文件", "Case file"),
        file_names,
        index=file_names.index(preferred_case_name(files, settings)),
        key="run_file_select",
    )
    path = case_dir(settings) / selected_name
    cases = load_cases_safe(path)
    if cases is None:
        return

    labels = [f"{idx + 1}. {case.name}" for idx, case in enumerate(cases)]
    selected_labels = st.multiselect(
        t("选择要运行的用例", "Select cases to run"),
        labels,
        default=labels,
    )
    selected_cases = [
        cases[labels.index(label)] for label in selected_labels
    ]
    needs_trace = any(
        metric.name in TRACE_METRICS
        for case in selected_cases
        for metric in case.metrics
    )
    if needs_trace:
        st.caption(
            t(
                "轨迹指标需要被测 Agent 返回 trajectory/trace；"
                "请确认外部适配器支持轨迹采集。",
                "Trajectory metrics require the Agent to return trajectory/trace. "
                "Confirm that the adapter supports trajectory capture.",
            )
        )
    if any(
        metric.name in {"plan_adherence", "plan_quality"}
        for case in selected_cases
        for metric in case.metrics
    ):
        st.info(
            t(
                "plan_adherence / plan_quality 只有在轨迹中包含计划或推理步骤时才有意义；"
                "没有显式计划时可能返回“无计划”的结果。",
                "plan_adherence / plan_quality are meaningful only when the "
                "trajectory contains plan or reasoning steps. Without an explicit "
                "plan they may report 'no plan'.",
            )
        )

    if selected_cases:
        preview_rows = []
        preview_labels = {
            "case": t("用例", "Case"),
            "input": t("输入", "Input"),
            "metric": t("指标", "Metric"),
            "threshold": t("阈值", "Threshold"),
        }
        for case in selected_cases:
            for metric in case.metrics:
                preview_rows.append(
                    {
                        preview_labels["case"]: case.name,
                        preview_labels["input"]: case.input,
                        preview_labels["metric"]: metric.name,
                        preview_labels["threshold"]: metric.threshold,
                    }
                )
        st.dataframe(
            pd.DataFrame(preview_rows),
            width="stretch",
            hide_index=True,
        )

    if st.button(
        t(
            f"开始后台运行（{len(selected_cases)} 条用例）",
            f"Start background run ({len(selected_cases)} case(s))",
        ),
        type="primary",
        disabled=not selected_cases,
    ):
        needs_llm = any(
            metric.name in LLM_METRICS
            for case in selected_cases
            for metric in case.metrics
        )
        try:
            judge_model = settings.build_judge_model()
        except Exception as exc:
            st.error(
                f"{t('评测模型初始化失败', 'Judge model initialization failed')}: "
                f"{type(exc).__name__}: {exc}"
            )
            return
        if needs_llm and judge_model is None:
            st.error(
                t(
                    "当前用例包含 LLM 评测指标，但没有可用的评测模型。"
                    "请先到“配置”页填写 EVAL_PROVIDER / EVAL_API_KEY。",
                    "The selected cases use LLM metrics, but no judge model is "
                    "available. Configure EVAL_PROVIDER / EVAL_API_KEY on Settings.",
                )
            )
            return

        try:
            agent = resolve_agent(settings.agent_path)
            if hasattr(agent, "is_ready") and not agent.is_ready():
                st.error(
                    t(
                        "被测 Agent 服务未就绪，请先启动服务再运行。",
                        "The Agent service is not ready. Start it before running.",
                    )
                )
                return
        except Exception as exc:
            st.error(
                f"{t('Agent 加载失败', 'Agent load failed')}: "
                f"{type(exc).__name__}: {exc}"
            )
            return

        try:
            job = start_job(
                selected_cases,
                agent,
                judge_model,
                case_file=selected_name,
                agent_label=settings.agent_path,
                judge_label=judge_label(settings),
            )
        except Exception as exc:
            st.error(
                f"{t('创建后台任务失败', 'Failed to create background job')}: "
                f"{type(exc).__name__}: {exc}"
            )
            return
        st.session_state["active_job_id"] = job["job_id"]
        st.rerun()

    jobs = list_jobs(15)
    if not jobs:
        st.info(
            t(
                "还没有后台任务。点击“开始后台运行”创建。",
                "No background jobs yet. Click 'Start background run' to create one.",
            )
        )
        return

    active_id = st.session_state.get("active_job_id")
    active_job = next(
        (job for job in jobs if job["job_id"] == active_id), jobs[0]
    )
    st.session_state["active_job_id"] = active_job["job_id"]
    st.divider()
    render_job_monitor(active_job["job_id"])

    others = [
        job for job in jobs if job["job_id"] != active_job["job_id"]
    ]
    if others:
        with st.expander(t("查看其他后台任务", "View other background jobs")):
            other_labels = [
                f"{STATUS_ICONS.get(job.get('status'), '•')} "
                f"{job['job_id']} · {job.get('case_file')} · "
                f"{job.get('completed', 0)}/{job.get('total', 0)} · "
                f"{status_label(job.get('status'))}"
                for job in others
            ]
            selected_other = st.selectbox(
                t("选择任务", "Select job"),
                other_labels,
                key=f"other_job_select_{active_job['job_id']}",
            )
            if st.button(t("切换到这个任务", "Switch to this job")):
                selected_job = others[other_labels.index(selected_other)]
                st.session_state["active_job_id"] = selected_job["job_id"]
                st.rerun()


def page_history() -> None:
    st.header(t("历史", "History"))
    runs = list_runs()
    if not runs:
        st.info(t("还没有运行记录。", "No run history yet."))
        return

    summary_rows = []
    for item in runs:
        data = item["data"]
        summary = data.get("summary", {})
        summary_rows.append(
            {
                t("运行 ID", "Run ID"): data.get("run_id", ""),
                t("时间", "Time"): data.get("created_at", ""),
                "Agent": data.get("agent", ""),
                t("用例文件", "Case file"): data.get("cases_file", ""),
                t("用例数", "Cases"): summary.get("total_cases", 0),
                t("通过率", "Pass rate"): (
                    f"{(summary.get('pass_rate') or 0):.0%}"
                ),
                t("失败用例", "Failed cases"): summary.get("failed_cases", 0),
            }
        )
    st.dataframe(
        pd.DataFrame(summary_rows),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader(t("运行对比", "Run comparison"))
    if len(runs) < 2:
        st.info(
            t(
                "至少需要两次运行记录才能对比。",
                "At least two runs are required for comparison.",
            )
        )
    else:
        run_labels = []
        for item in runs:
            data = item["data"]
            summary = data.get("summary") or {}
            run_labels.append(
                f"{data.get('created_at', '')} · "
                f"{data.get('cases_file', '')} · "
                f"{t('通过率', 'Pass rate')} "
                f"{(summary.get('pass_rate') or 0):.0%} · "
                f"{data.get('run_id', item['path'].stem)}"
            )

        base_label = st.selectbox(
            t("基线运行", "Baseline run"),
            run_labels,
            index=min(1, len(run_labels) - 1),
        )
        cand_label = st.selectbox(
            t("候选运行", "Candidate run"),
            run_labels,
            index=0,
        )
        baseline = runs[run_labels.index(base_label)]["data"]
        candidate = runs[run_labels.index(cand_label)]["data"]

        st.caption(
            f"{t('基线', 'Baseline')}: {baseline.get('agent')} · "
            f"{baseline.get('judge')} · {baseline.get('cases_file')}"
        )
        st.caption(
            f"{t('候选', 'Candidate')}: {candidate.get('agent')} · "
            f"{candidate.get('judge')} · {candidate.get('cases_file')}"
        )
        if base_label == cand_label:
            st.info(
                t(
                    "基线和候选是同一个运行，变化会显示为 0。",
                    "Baseline and candidate are the same run; deltas will be 0.",
                )
            )

        rows, comparison = compare_runs(baseline, candidate)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            t("通过率变化", "Pass rate change"),
            f"{comparison['candidate_pass_rate']:.0%}",
            delta=f"{comparison['pass_rate_delta'] * 100:+.0f}pp",
        )
        c2.metric(t("提升指标", "Improved metrics"), comparison["improved"])
        c3.metric(t("回归指标", "Regressed metrics"), comparison["regressed"])
        c4.metric(t("缺失/新增", "Added/Missing"), comparison["missing"])

        compare_frame = pd.DataFrame(rows)
        if compare_frame.empty:
            st.info(
                t(
                    "两次运行没有可对比的指标。",
                    "The two runs have no comparable metrics.",
                )
            )
        else:
            display_compare = localize_compare_frame(compare_frame)
            baseline_score_label = t("基线分数", "Baseline score")
            candidate_score_label = t("候选分数", "Candidate score")
            delta_label = t("变化", "Delta")
            st.dataframe(
                display_compare,
                width="stretch",
                hide_index=True,
                column_config={
                    baseline_score_label: st.column_config.NumberColumn(
                        baseline_score_label, format="%.2f"
                    ),
                    candidate_score_label: st.column_config.NumberColumn(
                        candidate_score_label, format="%.2f"
                    ),
                    delta_label: st.column_config.NumberColumn(
                        delta_label, format="%+.2f"
                    ),
                },
            )
            st.download_button(
                t("下载对比 CSV", "Download comparison CSV"),
                data=display_compare.to_csv(index=False).encode("utf-8-sig"),
                file_name="run_comparison.csv",
                mime="text/csv",
            )

    st.divider()
    st.subheader(t("运行详情", "Run details"))
    run_ids = [item["data"].get("run_id", item["path"].stem) for item in runs]
    selected_id = st.selectbox(t("查看运行详情", "View run details"), run_ids)
    selected = next(
        (
            item
            for item in runs
            if item["data"].get("run_id", item["path"].stem) == selected_id
        ),
        None,
    )
    if selected:
        render_run(load_run(selected["path"]))


def main() -> None:
    st.sidebar.title("🧪 VeriAgent")
    if "lang" not in st.session_state:
        st.session_state["lang"] = env_value("UI_LANG", "zh")
    current_language_label = next(
        (
            label
            for label, code in LANG_OPTIONS.items()
            if code == get_lang()
        ),
        "中文",
    )
    language_label = st.sidebar.selectbox(
        "Language / 语言",
        list(LANG_OPTIONS),
        index=list(LANG_OPTIONS).index(current_language_label),
        key="language_select",
    )
    set_lang(LANG_OPTIONS[language_label])
    if st.session_state.get("lang_saved") != get_lang():
        save_env_values({"UI_LANG": get_lang()})
        st.session_state["lang_saved"] = get_lang()
    st.sidebar.caption(
        t(
            "DeepEval × Streamlit · 本地 MVP",
            "DeepEval × Streamlit · Local MVP",
        )
    )
    try:
        settings = current_settings()
    except Exception as exc:
        st.error(
            f"{t('配置读取失败', 'Failed to read configuration')}: "
            f"{type(exc).__name__}: {exc}"
        )
        st.stop()

    page_keys = list(PAGES)
    page_labels = [t(*PAGES[key]) for key in page_keys]
    current_page_key = st.session_state.get("nav_page_key", "settings")
    if current_page_key not in page_keys:
        current_page_key = "settings"
    selected_page_label = st.sidebar.radio(
        t("导航", "Navigation"),
        page_labels,
        index=page_keys.index(current_page_key),
        label_visibility="collapsed",
        key=f"nav_page_{get_lang()}",
    )
    page = page_keys[page_labels.index(selected_page_label)]
    st.session_state["nav_page_key"] = page
    st.sidebar.divider()
    st.sidebar.caption(
        f"{t('评测模型', 'Judge model')}: {judge_label(settings)}"
    )
    st.sidebar.caption(f"{t('Agent', 'Agent')}: {settings.agent_path}")
    if settings.judge_available():
        st.sidebar.success(t("评测模型已配置", "Judge model configured"))
    else:
        st.sidebar.warning(t("评测模型未配置", "Judge model not configured"))

    if page == "settings":
        page_config(settings)
    elif page == "cases":
        page_cases(settings)
    elif page == "run":
        page_run(settings)
    else:
        page_history()


if __name__ == "__main__":
    main()
