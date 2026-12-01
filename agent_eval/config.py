"""框架配置：从环境变量 / .env 读取评测模型与运行参数。"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# 静默加载 .env（文件不存在时忽略）
load_dotenv(ENV_FILE, override=False)

Provider = Literal["openai", "deepseek", "none"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    # 裁判模型
    eval_provider: Provider = "openai"
    eval_model: Optional[str] = None
    eval_api_key: Optional[str] = None
    eval_base_url: Optional[str] = None
    temperature: float = 0.0

    # 被测试 Agent
    agent_path: str = "agent_eval.agent:DemoAgent"
    agent_extra_path: str = ""

    # 用例与结果
    cases_dir: str = "testcases"
    results_dir: str = "results"
    smoke_cases_file: str = "smoke.yaml"
    eval_cases_file: str = "eval.yaml"

    def resolved_api_key(self) -> Optional[str]:
        if self.eval_api_key:
            return self.eval_api_key
        if self.eval_provider == "deepseek":
            return os.getenv("DEEPSEEK_API_KEY")
        return os.getenv("OPENAI_API_KEY")

    def resolved_model(self) -> Optional[str]:
        if self.eval_model:
            return self.eval_model
        if self.eval_provider == "deepseek":
            return os.getenv("DEEPSEEK_MODEL_NAME") or "deepseek-chat"
        if self.eval_provider == "openai":
            return os.getenv("OPENAI_MODEL_NAME")
        return None

    def resolved_base_url(self) -> Optional[str]:
        if self.eval_base_url:
            return self.eval_base_url
        return os.getenv("OPENAI_BASE_URL")

    def judge_available(self) -> bool:
        """是否已具备运行 LLM 评测的条件。"""
        return self.eval_provider != "none" and bool(self.resolved_api_key())

    def build_judge_model(self):
        """构建评测 LLM；provider 为 none 或缺少 Key 时返回 None。"""
        if self.eval_provider == "none":
            return None

        api_key = self.resolved_api_key()
        if not api_key:
            return None

        model = self.resolved_model()
        if self.eval_provider == "deepseek":
            from deepeval.models import DeepSeekModel

            return DeepSeekModel(
                model=model, api_key=api_key, temperature=self.temperature
            )

        from deepeval.models import OpenAIModel

        return OpenAIModel(
            model=model,
            api_key=api_key,
            base_url=self.resolved_base_url(),
            temperature=self.temperature,
        )

    def project_path(self, *parts: str) -> Path:
        path = Path(*parts)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
