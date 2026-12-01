"""基于 DeepEval 的测试 Agent 评测框架。

核心组件：
- ``agent``：被测试 Agent 的协议与示例实现
- ``cases``：数据驱动的测试用例模型与加载器
- ``harness``：把 Agent 输出装配成 DeepEval 的 LLMTestCase
- ``metrics``：按名字构建评测指标的工厂
- ``config``：通过 .env 配置评测 LLM 与运行参数
"""

from .agent import Agent, AgentResult, DemoAgent, resolve_agent
from .cases import EvalCase, MetricSpec, load_cases
from .harness import AgentHarness
from .config import Settings, get_settings
from .trajectory import build_trace, flatten_trace, make_step

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "DemoAgent",
    "resolve_agent",
    "EvalCase",
    "MetricSpec",
    "load_cases",
    "AgentHarness",
    "Settings",
    "get_settings",
    "build_trace",
    "flatten_trace",
    "make_step",
    "__version__",
]
