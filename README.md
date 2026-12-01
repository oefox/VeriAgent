# VeriAgent

VeriAgent 是基于 DeepEval 的 LLM/Agent 评测平台：把「被测试 Agent」接进来，
用数据驱动的方式跑单轮、多轮记忆和轨迹评测，既可以用 pytest 组织
（`deepeval test run`），也可以跑独立脚本出报告。
UI 支持中文/English 切换。

## 目录结构

```text
VeriAgent/
├── agent_eval/            # 框架核心包
│   ├── agent.py           # Agent 协议 + DemoAgent 示例
│   ├── cases.py           # 用例模型 + YAML/JSON 加载
│   ├── harness.py         # Agent 输出 -> LLMTestCase / ConversationalTestCase
│   ├── metrics.py         # 指标工厂
│   ├── config.py          # 密钥/环境默认值
│   └── profiles.py        # 项目 Profile
├── projects/              # 每个 Agent 项目一个 YAML（本地，Git 忽略）
├── testcases/
│   ├── smoke.yaml         # 离线冒烟用例（无需 LLM）
│   ├── eval.yaml          # 单轮 LLM 评测用例
│   └── memory.yaml        # 多轮记忆评测示例
├── tests/
│   ├── test_smoke.py      # 冒烟测试
│   └── test_eval.py       # LLM 评测测试
├── scripts/run_eval.py    # 独立评测入口，输出 results/report.json
├── .env.example           # 密钥模板
└── pyproject.toml         # pytest 配置
```

首次接入另一个 Agent 项目，见 [docs/ONBOARDING_AGENT.md](docs/ONBOARDING_AGENT.md)。
发布到 GitHub 见 [docs/PUBLISH_GITHUB.md](docs/PUBLISH_GITHUB.md)。

## 环境

以下命令中的 `VeriAgent` 指 clone 出来的仓库目录名，请按实际目录替换。

从 GitHub 克隆后创建虚拟环境：

```powershell
cd VeriAgent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 快速开始

项目根目录已提供两个启动脚本，直接运行即可：

```powershell
cd VeriAgent
.\run_smoke.bat                 # 离线冒烟
.\run_eval.bat                  # LLM 评测（默认 eval.yaml）
.\run_eval.bat smoke.yaml       # 指定用例文件
```

macOS / Linux 直接用：

```bash
streamlit run ui/app.py
```

冒烟测试固定使用内置 `DemoAgent`，不会读取外部 Agent 配置，也不会产生模型调用。
`pytest tests` 默认只跑这组离线测试；真实 LLM 评测需要显式设置
`RUN_LLM_EVALS=1`。

如果 PowerShell 执行策略允许，也可以把 `.bat` 换成 `.ps1`。
若提示“禁止运行脚本”，用 `.bat` 或在 PowerShell 中执行
`powershell -ExecutionPolicy Bypass -File .\run_smoke.ps1`。

### 可视化界面（Streamlit MVP）

```powershell
cd VeriAgent
.\run_ui.bat
```

浏览器会打开 `http://localhost:8501`，主要页面包括：

- **快速开始**：只负责创建项目和流程导航；配置、用例生成、运行分别到对应页面完成。
- **配置**：评测模型的 provider/model/key/base_url，被测 Agent 的接入方式与连接测试。
- **用例**：表格编辑或 YAML 高级编辑，支持单轮、多轮会话及新建用例文件。
- **运行**：选择用例、显示进度、查看指标、分轮会话与失败原因。
- **历史**：保存每次运行，支持查看和导出 JSON/CSV。

运行页和结果页包含指标分数柱状图、轨迹步骤类型分布；历史页包含通过率趋势、
指标平均分趋势；运行对比包含每个指标的变化柱状图。

侧边栏 `Language / 语言` 支持 **中文 / English** 切换，选择会保存到本机
`ui_preferences.json`，下次打开保持。

运行页现在是**后台任务**模式：启动后可以切到其他页面，任务会继续执行；任务列表每 2 秒
自动刷新；支持取消，也支持服务重启/中断后继续剩余用例。任务状态保存在
`results/jobs/`。

历史页支持**运行对比**：选一个基线运行和一个候选运行，按“用例 + 指标”对齐，
显示分数变化、通过率变化、提升/回归指标，并可导出对比 CSV。

评测模型的 Key 只写入本机 `.env`，界面会脱敏显示。项目配置写入
`projects/<name>.yaml`。MVP 目前是单机版：没有登录/权限，
任务支持后台运行和取消；取消会在当前用例或指标返回后生效。

评测外部 Agent（例如 AgentQA）时，使用对应集成目录的启动脚本；平台本身不内置
任何具体 Agent 的适配器或用例。

1. 配置评测 LLM（裁判模型）：

```powershell
Copy-Item .env.example .env
# .env 只填 EVAL_API_KEY
```

打开 VeriAgent → 配置，选择提供方、模型和 Base URL；或者编辑
`projects/<name>.yaml` 的 `judge` 段。支持 `openai` 与 `deepseek`；
`provider: none` 表示只跑离线冒烟用例。

2. 离线冒烟（无需任何 Key，先验证框架本身）：

```powershell
cd VeriAgent
.\.venv\Scripts\python.exe -m pytest tests/test_smoke.py -v
```

> Windows 中文控制台（GBK 代码页）下，`deepeval test run` 结尾的结果表可能因
> `⚠` 等字符报 `UnicodeEncodeError`。这是 DeepEval 渲染层的问题，不影响用例本身。
> 可先执行 `chcp 65001` 或 `$env:PYTHONUTF8="1"` 再跑，或直接用上面的 `pytest` 命令。

3. LLM 评测（配置好 Key 后）：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_eval.py -v
```

4. 或用独立脚本出报告：

```powershell
.\.venv\Scripts\python.exe scripts/run_eval.py
# 报告写入 results/report.json
```

## 接入真实 Agent

框架基础契约是被测 Agent 暴露 `run(query) -> AgentResult`。内部用
LangChain、LangGraph、CrewAI、Dify、HTTP 接口还是自己写的循环都可以。
多轮记忆评测还需要一个会话级适配方法。

### 第 1 步：选适配模板

- Python 内部调用：复制 `agents/template_agent.py` 为 `agents/my_agent.py`，改类名和调用逻辑。
- HTTP 接口调用：直接用 `agents/http_agent.py`，在当前项目 Profile 的 `agent.env` 里配 URL 和字段映射。

### 第 2 步：实现 run()

```python
from agent_eval.agent import AgentResult
from deepeval.test_case import ToolCall

class MyAgent:
    name = "my-agent"

    def __init__(self):
        self.client = ...          # 你的 Agent 客户端

    def run(self, query: str) -> AgentResult:
        result = self.client.invoke(query)
        return AgentResult(
            output=result.answer,
            retrieval_context=[doc.page_content for doc in result.documents],
            tools_called=[
                ToolCall(
                    name=tc.name,
                    input_parameters=tc.args,
                    output=tc.result,
                )
                for tc in result.tool_calls
            ],
        )
```

### 第 3 步：配置项目 Profile

推荐先在侧边栏“快速开始”创建项目，再在“配置”页编辑当前项目。
项目配置会保存到 `projects/<name>.yaml`：

```yaml
agent:
  type: python
  path: my_agent_adapter:MyAgent
  extra_paths: <path-to-integration>
```

### 多轮记忆适配

推荐实现一次性会话方法，平台会按用户轮次顺序调用并自动生成
`ConversationalTestCase`：

```python
def run_conversation(self, queries: list[str]) -> list[AgentResult]:
    session = self.client.start_session()
    return [
        self._to_agent_result(session.chat(query))
        for query in queries
    ]
```

也可以实现逐轮方法。关键是每一轮都使用平台传入的同一个
`conversation_id`，不要把 ID 换成新会话：

```python
def run_turn(
    self, query: str, conversation_id: str
) -> AgentResult:
    result = self.client.chat(
        query,
        thread_id=conversation_id,
    )
    return self._to_agent_result(result)
```

只实现 `run(query)` 时平台仍可执行多轮用例，但会逐轮无状态调用并给出警告；
`knowledge_retention` 等记忆指标通常无法得到可信结果。

### 字段怎么映射

| `AgentResult` 字段 | 从哪里取 | 影响哪些指标 |
|---|---|---|
| `output` | 最终回答文本 | 所有指标 |
| `retrieval_context` | RAG 检索到的原文 | `faithfulness`、`contextual_*` |
| `tools_called` | 实际调用过的工具 | `tool_correctness` |
| `metadata` | 耗时、会话 ID、模型名等 | 不参与打分，只记录 |

### 如果是 HTTP Agent

```yaml
agent:
  type: http
  path: agents.http_agent:HttpAgent
  env:
    AGENT_HTTP_URL: http://127.0.0.1:8000/chat
    AGENT_HTTP_INPUT_FIELD: input
    AGENT_HTTP_OUTPUT_FIELD: data.answer
    AGENT_HTTP_CONTEXT_FIELD: data.documents
    AGENT_HTTP_TOOLS_FIELD: data.tool_calls
    AGENT_HTTP_SESSION_FIELD: thread_id
```

HTTP Token 等密钥仍放 `.env`，不要写进项目 Profile。

适配器会 POST `{"input": "用户问题"}`，并按字段路径从 JSON 响应里取回答、
检索上下文和工具调用。请求/响应格式不同就改 `agents/http_agent.py` 里
`_invoke()` 的两三行即可。多轮时配置 `AGENT_HTTP_SESSION_FIELD` 后，适配器会
在每轮请求中发送同一个 conversation ID。

### 外部 Agent 集成

平台只提供通用接入能力，不内置任何具体 Agent 的适配器、启动脚本或用例。
外部集成通过项目 Profile 接入：

```yaml
name: my-agent
agent:
  type: python
  path: my_integration:MyAgent
  extra_paths: <path-to-integration>
cases_dir: testcases
results_dir: results
judge:
  provider: deepseek
  model: deepseek-flash
```

平台会把 Profile 中的 `extra_paths` 加入 import 路径，并从 `cases_dir` 读取用例。
外部集成目录可以独立维护、独立复制，不需要修改平台源码。

AgentQA 的评测资产位于 AgentQA 项目自己的 `evaluation/` 目录：

```text
<path-to-AgentQA>/evaluation
├── agentqa_agent.py
├── testcases/
├── start_agentqa.bat
├── start_agentqa_fake.bat
├── run_eval_ui.bat
├── run_eval_cli.bat
└── README.md
```

AgentQA 的启动和评测方式见该目录下的 README。

### 轨迹评测

平台支持轨迹评测，但具体 Agent 如何采集轨迹由外部适配器决定。适配器需要在
`AgentResult` 中返回 `trajectory`（步骤列表）或 `trace`（嵌套轨迹树），平台会把它
挂到 DeepEval 的 `_trace_dict`。运行结果页会出现“查看轨迹”。

轨迹相关指标：

- `agent_loop_detection`：检测重复工具调用、推理停滞、调用图循环，不需要 LLM。
- `step_efficiency`：判断 Agent 是否走了不必要的步骤。
- `plan_adherence`：判断执行是否符合计划。
- `plan_quality`：评价计划本身的质量。
- `task_completion`：有轨迹时会结合轨迹判断任务完成度。
- `tool_correctness`：结合 `tools_called` / `expected_tools` 判断工具和参数。

最简单的步骤格式：

```python
from agent_eval.agent import AgentResult
from agent_eval.trajectory import make_step

steps = [
    make_step("llm", "model", input=query, output="需要计算"),
    make_step("tool", "calculator", input={"expression": "1+1"}, output="2"),
    make_step("llm", "model", input=query, output="2"),
]
return AgentResult(output="2", trajectory=steps)
```

注意：`plan_adherence` / `plan_quality` 只有在轨迹里包含计划/推理信息时才有意义；
如果 Agent 没有显式计划，这两个指标可能给出“无计划”的结果。

### 常见坑

1. **异步 Agent**：如果只有 `async def run()`，在适配层里用 `asyncio.run()` 包成同步方法。
2. **会话隔离**：每个多轮用例会生成独立 conversation ID；实现适配器时不要按进程全局复用同一个会话。
3. **超时与重试**：HTTP 适配器默认 120 秒；Agent 本身很慢时调大 `AGENT_HTTP_TIMEOUT`。
4. **运行模式**：多轮用例只能使用会话指标，单轮用例不能使用会话指标；平台会在运行前预检中拦截。

## 用例格式

用例写在 `testcases/*.yaml`，每个用例指定要跑的指标与阈值：

```yaml
- id: eval-math-001          # 稳定唯一 ID，改名后仍可对比
  name: 计算任务完成度
  input: 1+1等于几
  expected_output: "2"
  context: []                  # fact/ground-truth context，可选
  retrieval_context: []          # 可选
  expected_tools: []             # 可选
  available_tools: []            # 可选，tool_correctness 需要
  metrics:
    - name: task_completion
      threshold: 0.7
      repeats: 3               # Judge 重复次数
      aggregate: median        # median | mean
      params:
        task: 回答数学计算问题
```

多轮记忆用例使用 `conversation`，至少包含两个用户轮次：

```yaml
- id: memory-name-001
  name: 用户名记忆
  scenario: 第一轮提供名字，第二轮询问名字
  chatbot_role: 有帮助的助手
  expected_outcome: 助手在第二轮正确说出名字
  conversation:
    - 我叫小明，请记住我的名字。
    - 我叫什么名字？
  metrics:
    - name: knowledge_retention
      threshold: 0.8
      repeats: 3
    - name: conversation_completeness
      threshold: 0.7
      repeats: 3
```

## 稳定性与可复现

- **稳定 Case ID**：每个用例必须有唯一 `id`；运行、对比和快照都使用它。
- **用例快照**：每次运行都会保存当时的完整用例定义，可在运行结果页查看。
- **运行前预检**：缺少指标参数、工具、上下文、Judge Key 或轨迹能力时，Run 按钮会被禁用并列出原因。
- **Judge 稳定性**：LLM 指标可设置 `repeats`，结果取 `median` 或 `mean`，同时记录分数方差。
- **配置隔离**：项目配置在 `projects/<name>.yaml`，`.env` 只保存密钥。

## 内置指标

离线（无需 LLM）：`exact_match`、`pattern_match`、`agent_loop_detection`。

需要 LLM：`answer_relevancy`、`faithfulness`、`hallucination`、
`contextual_relevancy`、`contextual_precision`、`contextual_recall`、
`summarization`、`task_completion`、`tool_correctness`、`step_efficiency`、
`plan_adherence`、`plan_quality`。

多轮会话（需要 LLM）：`knowledge_retention`、`conversation_completeness`、
`role_adherence`、`topic_adherence`、`turn_relevancy`。

## 常用命令

```powershell
# 全部测试（冒烟 + 评测）
.\.venv\Scripts\deepeval.exe test run tests

# 用原生 pytest 跑
.\.venv\Scripts\python.exe -m pytest tests -v

# 查看 DeepEval 当前生效配置
.\.venv\Scripts\deepeval.exe diagnose
```
