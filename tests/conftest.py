"""pytest 会话级 fixture：Agent、harness、用例与裁判模型。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_eval.config import get_settings


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def judge_model(settings):
    if os.getenv("RUN_LLM_EVALS") != "1":
        pytest.skip(
            "真实 LLM 评测默认跳过；设置 RUN_LLM_EVALS=1 后再运行。"
        )
    model = settings.build_judge_model()
    if model is None:
        pytest.skip(
            "未配置评测 LLM（EVAL_PROVIDER=none 或缺少 API Key），跳过 LLM 评测。"
        )
    return model
