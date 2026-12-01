# VeriAgent 首次接入另一个 Agent 项目

VeriAgent 不要求把 Agent 源码搬进来。你只需要把“怎么调用这个 Agent”封装成一个
平台能调用的接口。

先选接入方式：

| 方式 | 适合 | 是否需要写 Python 适配器 |
|---|---|---|
| 通用 HTTP | Agent 已经有 API；或使用独立 venv/框架 | 不需要 |
| Python 模块 | Agent 是简单函数/SDK，依赖与平台兼容 | 需要 |

如果 Agent 项目有自己的 LangGraph、torch、数据库等重依赖，优先用 HTTP，
避免和平台 venv 冲突。

## 方式一：通用 HTTP

### 1. Agent 侧提供接口

平台会 POST：

```json
{"input": "用户问题", "thread_id": "同一条会话的稳定 ID"}
```

最简单的返回：

```json
{"output": "Agent 回答"}
```

例如用 FastAPI：

```python
from fastapi import FastAPI

app = FastAPI()

@app.post("/chat")
def chat(body: dict):
    answer = my_agent.invoke(body["input"])
    return {"output": answer}
```

如果 Agent 也想支持轨迹/检索指标，可以额外返回：

```json
{
  "output": "回答",
  "retrieval_context": ["检索原文1", "检索原文2"],
  "tools_called": [
    {"name": "search", "input_parameters": {"query": "..."}, "output": "..."}
  ]
}
```

### 2. 平台侧配置

打开平台 UI，进入“配置”：

- 接入方式选 **通用 HTTP**
- Agent HTTP 地址：例如 `http://127.0.0.1:9000/chat`
- 请求问题字段：`input`
- 响应回答路径：`output`
- 响应上下文路径：`retrieval_context`
- 响应工具路径：`tools_called`
- 多轮会话字段：例如 `thread_id`（按被测 API 的字段名填写）
- 如果有鉴权，填 Bearer Token
- 点“保存 Agent 配置”，再点“测试 Agent 连接”

如果响应是嵌套结构，例如：

```json
{"data": {"answer": "..."}}
```

回答路径填 `data.answer`。

### 3. 写用例

在“用例”页新建 YAML，例如：

```yaml
- name: 基础问答
  input: 请介绍一下你自己
  metrics:
    - name: answer_relevancy
      threshold: 0.7
    - name: task_completion
      threshold: 0.7
      params:
        task: 介绍自己的用途和能力
```

第一次建议先写一条不需要裁判模型的连通性用例：

```yaml
- name: 连通性
  input: 你好
  metrics:
    - name: pattern_match
      threshold: 1.0
      params:
        pattern: ".*"
```

注意：`pattern_match` 是整段 fullmatch，不是“包含”。

## 方式二：Python 模块适配器

适合简单 Python 项目。适配器运行在平台的 Python 进程里，所以不要导入
Agent 项目里与平台冲突的重依赖。

### 1. 建一个独立集成目录

```text
<path-to-integration>/
├── my_agent_adapter.py
├── testcases\
│   └── smoke.yaml
└── results\
```

### 2. 实现 run(query)

```python
from agent_eval.agent import AgentResult
from deepeval.test_case import ToolCall

class MyAgent:
    name = "my-agent"

    def run(self, query: str) -> AgentResult:
        result = my_agent_client.invoke(query)
        return AgentResult(
            output=result.answer,
            retrieval_context=result.documents,
            tools_called=[
                ToolCall(
                    name=call.name,
                    input_parameters=call.args,
                    output=call.result,
                )
                for call in result.tool_calls
            ],
        )
```

### 3. 需要记忆评测时实现会话方法

优先实现 `run_conversation`，让客户端对一个用户用例只创建一个上游会话：

```python
def run_conversation(self, queries: list[str]) -> list[AgentResult]:
    session = my_agent_client.open_conversation()
    return [
        self._to_agent_result(session.chat(query))
        for query in queries
    ]
```

或者实现 `run_turn`，并始终复用平台传入的 ID：

```python
def run_turn(
    self, query: str, conversation_id: str
) -> AgentResult:
    return self._to_agent_result(
        my_agent_client.chat(
            query,
            thread_id=conversation_id,
        )
    )
```

如果有步骤轨迹，再返回：

```python
from agent_eval.trajectory import make_step

trajectory = [
    make_step("llm", "model", input=query, output="需要调用工具"),
    make_step("tool", "search", input={"query": query}, output="搜索结果"),
    make_step("llm", "model", input=query, output=result.answer),
]
return AgentResult(output=result.answer, trajectory=trajectory)
```

### 4. 配置平台

推荐先在侧边栏“快速开始”创建项目。它会创建 `projects/<name>.yaml`；
Agent/模型配置仍然在“配置”页完成：

```yaml
name: my-agent
agent:
  type: python
  path: my_agent_adapter:MyAgent
  extra_paths: <path-to-integration>
cases_dir: <path-to-integration>/testcases
results_dir: <path-to-integration>/results
judge:
  provider: deepseek
  model: deepseek-flash
```

也可以进入 UI 的“配置”页编辑当前项目：

- 接入方式选 **Python 模块**
- 填 Python 模块路径：`my_agent_adapter:MyAgent`
- 填外部集成路径：`<path-to-integration>`
- 在“平台设置”里填用例目录
- 保存后点“测试 Agent 连接”

## 评测模型 Key

评测模型不是被测 Agent 的模型，它是 DeepEval 的裁判模型。

在平台“配置”页或当前项目 Profile 的 `judge` 段填：

- 提供方：OpenAI / DeepSeek
- 模型名
- API Key
- Base URL（可选）

Key 只会写入平台本机 `.env`，界面会脱敏显示；provider/model 写在 Profile。
被测 Agent 自己的模型 Key
仍然放在它自己的项目配置里，不要混在一起。

## 第一次接入的推荐顺序

1. 先用 `pattern_match: ".*"` 或 `exact_match` 跑通一条离线冒烟用例。
2. 再配置评测模型，跑 `answer_relevancy` / `task_completion`。
3. 如果 Agent 支持工具，再加 `tool_correctness`。
4. 如果 Agent 返回轨迹，再加 `step_efficiency` / `agent_loop_detection`。
5. 如果 Agent 支持会话，再跑 `knowledge_retention` /
   `conversation_completeness`。
6. 最后在历史页建立基线，后续改 Prompt/模型时做运行对比。

## 隔离建议

每个被测 Agent 建议使用独立目录：

```text
my_agent_eval\
├── adapter.py
├── testcases\
└── results\
```

并在 `projects/<name>.yaml` 中配置：

- `agent.extra_paths`：适配器所在目录
- `agent.path`：模块:类名
- `cases_dir`：该 Agent 的用例目录
- `results_dir`：该 Agent 的运行历史目录

不要把不同 Agent 的用例、结果、适配器混在平台根目录里。

## 常见问题

**ModuleNotFoundError**

检查 Profile 里的 `agent.extra_paths` 是否指向适配器所在目录，
`agent.path` 是否是 `模块名:类名`。

**Agent 连接失败**

先用 curl/Postman 确认服务地址和请求体；HTTP Agent 的响应字段路径要和
平台配置一致。

**指标报缺少参数**

例如 `faithfulness` 需要 `retrieval_context`，`tool_correctness` 需要
`tools_called` 和 `expected_tools`，轨迹指标需要 `trajectory/trace`。

**LLM 指标不可用**

到“配置”页确认评测模型 Key 和模型名；离线冒烟不需要评测模型。

**用例和运行模式不匹配**

单轮用例不能使用 `knowledge_retention` 等会话指标；多轮用例也不能直接使用
`answer_relevancy` 等单轮指标。检查用例里的 `conversation` 和指标类型。

**第二轮忘记第一轮**

确认适配器实现了 `run_conversation` 或 `run_turn`；如使用 `run_turn`，检查每轮
上游请求的 thread/session ID 是否完全相同，并确认没有跨用例复用同一个会话。

## 参考实现

AgentQA 的独立接入示例在：

```text
<path-to-AgentQA>/evaluation
```

它不是平台内置代码，而是“外部 Agent 接入平台”的一个完整参考。
