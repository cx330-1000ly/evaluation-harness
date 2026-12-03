# 轻量代码 Agent 评测 Harness

一个面向代码任务的可复现评测框架：用 LangGraph 搭 ReAct 代码 Agent，在隔离子进程中运行生成代码并跑隐藏测试，自动统计通过率、工具调用次数、Token 消耗、耗时与费用，并支持提示词/工具组合的对照实验和 FastAPI 批量提交。

> 目标不是“再写一个 Agent Demo”，而是回答一个工程问题：**换提示词、换工具组合之后，代码 Agent 到底变好了多少？**

## 30 秒跑通

```powershell
python -m pip install -r requirements.txt
python -m agent_eval.cli doctor      # 自检：依赖、数据集、沙箱、评分器
python -m agent_eval.cli demo        # 跑 3 组离线模拟实验并生成对比报告
python -m agent_eval.cli demo --real # 跑 3 组真实 DeepSeek 实验（会产生费用）
```

`demo` 不需要 API Key。它使用确定性的 `MockLLM` 模拟器验证整条评测链路，输出类似：

| 配置 | 任务通过率 | 用例通过率 | 平均工具调用 | Tokens/任务 |
| --- | --- | --- | --- | --- |
| direct_mock | 70.0% (7/10) | 88.2% | 0.0 | 454 |
| react_mock | 90.0% (9/10) | 98.5% | 2.0 | 2469 |
| plan_mock | 100% (10/10) | 100% | 2.0 | 3274 |

> **重要**：MockLLM 的通过率是人为模拟的，只用于演示“链路能跑通、报告能生成”，**不是真实模型能力**。真实实验请配置 DeepSeek Key。

## 当前验证状态（2026-12-02）

- 29 个 pytest 全部通过；
- 离线 demo 三组配置：7/10 → 9/10 → 10/10（模拟数据，仅验证链路与报告）；
- 真实 DeepSeek 路径：`react_deepseek` 在 `two_sum` 上通过，2 步、2874 tokens、约 4.4 秒、估算费用约 ¥0.0078；
- 完整 10 题真实实验未在本次构建中执行，避免未经确认消耗额度；命令见下方。

## 真实 DeepSeek 实验

```powershell
Copy-Item .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-...

python -m agent_eval.cli run -c configs/direct_deepseek.yaml
python -m agent_eval.cli run -c configs/react_deepseek.yaml
python -m agent_eval.cli run -c configs/strict_deepseek.yaml

# 用上一步输出的 run_id 做对比
python -m agent_eval.cli compare <run_id_1> <run_id_2> <run_id_3>
```

每组实验都会生成：

```text
runs/<run_id>/
├── config.json          # 配置快照（复现实验的关键）
├── status.json          # 实时进度
├── results.json         # 完整结构化结果（可二次分析）
├── report.md            # 人类可读报告
└── tasks/<task_id>/
    ├── solution.py      # Agent 最终提交的代码
    ├── transcript.json  # 完整对话与工具调用记录
    └── result.json      # 单题评分明细
```

## 它是怎么工作的

```text
data/tasks/*.yaml  +  configs/*.yaml
          │
          ▼
   EvalRunner（逐题 / 线程池）
          │
          ▼
   CodeAgent（LangGraph）
   START ──► [plan] ──► agent ──► tools ──► agent ──► ... ──► END
                         │          │
                  LLM（DeepSeek / Mock）  ToolRegistry
                                    ├── search_docs   本地手册检索
                                    ├── run_python    隔离子进程执行
                                    └── submit_solution 显式提交并结束
          │
          ▼
   grade_solution（独立子进程 + 隐藏测试）
          │
          ▼
   results.json / report.md / 对照报告
```

### 三个核心对象

| 对象 | 作用 | 位置 |
| --- | --- | --- |
| `Task` | 题目、函数签名、公开示例、隐藏用例 | `agent_eval/models.py`、`data/tasks/*.yaml` |
| `CodeAgent` | 一次 Agent 解题过程（可换策略/工具/提示词） | `agent_eval/agent/graph.py` |
| `RunResult` | 一次完整实验的全部结果与指标 | `agent_eval/models.py` |

### 指标定义

- **任务通过率**：所有隐藏用例都通过才算该题通过（严格，避免“部分正确”掩盖问题）。
- **用例通过率**：所有题目所有用例的通过比例，用于观察“差一点”的题。
- **平均工具调用**：不含 `submit_solution`，因为提交是输出动作，不是探索动作。
- **工具错误率**：工具执行失败（参数错误、工具禁用等）占全部调用的比例。
- **Token / 费用**：来自 API 返回的 usage；费用按配置里的单价估算，仅作参考。
- **分难度通过率**：easy / medium / hard 分组，避免总通过率掩盖难度差异。

## 实验矩阵

| 配置 | 模型 | 策略 | 工具 | 用途 |
| --- | --- | --- | --- | --- |
| `direct_mock` | Mock | direct | 仅提交 | 离线基线 |
| `react_mock` | Mock | react | 检索 + 执行 + 提交 | 离线链路验证 |
| `plan_mock` | Mock | plan | 检索 + 执行 + 提交 | 离线规划验证 |
| `docs_only_mock` | Mock | react | 检索 + 提交 | 工具消融示例 |
| `direct_deepseek` | DeepSeek | direct | 仅提交 | 真实基线 |
| `react_deepseek` | DeepSeek | react | 检索 + 执行 + 提交 | 真实完整方案 |
| `strict_deepseek` | DeepSeek | react | 同 react | 仅换提示词的受控对照 |

**做对照实验的原则**：一次只改一个变量。例如比较 `react_deepseek` 与 `strict_deepseek` 时，模型、温度、工具、数据集都相同，唯一差异是提示词文件。

## 数据集

`data/tasks/` 下有 10 道题（8 道算法 + 2 道开发任务），覆盖 easy / medium / hard：

| 题目 | 难度 | 主要考点 |
| --- | --- | --- |
| `two_sum` | easy | 哈希表 |
| `valid_parentheses` | easy | 栈 |
| `merge_intervals` | medium | 排序 + 区间合并 |
| `top_k_frequent` | medium | 计数 + 排序/堆 |
| `longest_unique_substring` | medium | 滑动窗口 |
| `coin_change` | medium | 动态规划（贪心陷阱） |
| `min_window_substring` | hard | 滑动窗口 + 计数 |
| `trapping_rain_water` | hard | 双指针 / 前后缀最大值 |
| `log_summary` | medium | 日志解析 + 计数 + 字典序并列处理 |
| `dedupe_records` | medium | 数据清洗 + 去重 + 排序 |

每题包含：

- `prompt`：题面（会发给模型）
- `examples`：公开示例（会发给模型）
- `cases`：隐藏测试（**不会**发给模型）
- `reference_solution` / `wrong_solution`：只供 Mock 与自检使用

## FastAPI

```powershell
python -m agent_eval.cli serve --port 8000
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| GET | `/api/tasks` | 列出数据集 |
| GET | `/api/configs` | 列出实验配置 |
| POST | `/api/evaluations` | 提交批量评测（后台执行） |
| GET | `/api/evaluations` | 最近的运行列表 |
| GET | `/api/evaluations/{run_id}` | 状态 + 指标摘要 |
| GET | `/api/evaluations/{run_id}/results` | 完整结构化结果 |
| GET | `/api/evaluations/{run_id}/report` | Markdown 报告 |
| POST | `/api/compare` | 对比多个已完成运行 |

提交示例（PowerShell）：

```powershell
$body = @{ config_name = "react_mock"; limit = 3 } | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/evaluations `
  -ContentType application/json -Body $body
```

也可以直接看自动生成的接口文档：`http://127.0.0.1:8000/docs`。

## 测试

```powershell
python -m pytest -q
```

测试覆盖：沙箱超时/编码/环境变量隔离、10 题参考答案与错误答案、评分器崩溃/超时处理、文档检索、工具权限、三种 Agent 策略、指标计算、配置校验、API 端到端流程。

## 项目结构

```text
agent_eval/
├── agent/graph.py        # LangGraph ReAct / plan 图
├── api/app.py            # FastAPI 接口
├── evaluation/
│   ├── dataset.py        # 数据集加载与校验
│   ├── metrics.py        # 指标聚合
│   ├── report.py         # Markdown 报告 / 对比
│   └── runner.py         # 评测编排 + 产物落盘
├── llm/
│   ├── base.py           # 统一 chat 接口
│   ├── deepseek.py       # DeepSeek（OpenAI 兼容）
│   └── mock.py           # 离线确定性模拟器
├── sandbox/
│   ├── executor.py       # 子进程沙箱
│   └── grader.py         # 隐藏测试评分
├── tools/
│   ├── schemas.py        # Function Calling JSON Schema
│   ├── doc_search.py     # 关键词检索
│   └── registry.py       # 工具注册与执行
├── config.py             # YAML -> Pydantic 配置
├── models.py             # 全部数据模型
├── prompts.py            # 提示词加载与任务渲染
└── cli.py                # 命令行入口
data/
├── tasks/                # 10 道题
├── docs/                 # search_docs 的本地手册
└── prompts/              # 系统提示词
configs/                  # 实验配置
docs/从零实现指南.md       # 逐步实现说明 + 面试讲解
tests/                    # pytest
runs/                     # 实验产物（gitignore）
```

## 设计边界（请务必了解）

1. **MockLLM 不是模型**：它读取参考答案并有意识地按比例失败，仅用于验证链路。不要把它的指标写进简历或实验结论。
2. **沙箱是进程隔离，不是安全边界**：目前实现临时目录、超时、进程树终止、输出截断、环境变量清理。真正评测不可信代码时应换成 Docker / firejail / VM，并加 cgroup、seccomp、网络隔离。
3. **隐藏用例与候选代码在同一临时目录**：对“非恶意”的 Agent 足够，但理论上代码可以读文件。生产方案应把测试进程与候选进程彻底分离，或使用远程执行服务。
4. **10 题样本很小**：1 题差异就是 10 个百分点，结论要结合用例通过率、失败原因和多次运行方差。
5. **DeepSeek 费用估算**：单价写在配置里，按实际账单为准；`deepseek-reasoner` 的工具调用支持情况可能不同，默认使用 `deepseek-chat`。

## 继续阅读

- [从零实现指南](docs/从零实现指南.md)：按 12 个步骤解释每一层“为什么这样设计”，附面试讲解提纲与扩展路线。
- 快速体验：`python -m agent_eval.cli demo`
- 环境自检：`python -m agent_eval.cli doctor`
