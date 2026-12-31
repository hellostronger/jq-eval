# Agent 评测：设计与实现

> 目标：把「Agent 评测」从一句 JD 要求，变成一套能跑、能复现、能归因的工程闭环。
> 覆盖任务级成功率、工具调用正确性、轨迹匹配、步数效率、失败归因与成本效率。

## 1. 为什么补这块

岗位要求里 Agent 评测是高频项。两条典型 JD 原文：

> Anker（AI Agent 开发工程师）：有 Agent 评测、执行轨迹分析或失败归因经验，能够用明确的样本、基线和指标证明改进效果；分析问题来自模型、上下文、工具还是执行系统。

> 上海妙衡：构建 Agent 开发与评测的自动化工具链；定义 Agent 可靠性标准（成功率门槛、人工接管率上限、成本红线）。

原有平台只有「单轮 QA + 检索上下文」评测（指标签名是 `compute(question, answer, contexts, ground_truth)`），
装不下多步执行、工具调用与终态，因此 Agent 评测单独建了一套链路，不去挤 QA 链路的字段。

## 2. 能力矩阵

| 维度 | 实现 | 代码位置 |
|---|---|---|
| 任务级成功率 | 按 `success_check` 判定终态/答复/工具调用 | `services/agent_eval/metrics.py` |
| 工具调用正确性 | 工具选择 P/R/F1 + 关键参数断言命中率 | `metrics.py` |
| 轨迹匹配 | 严格 / 顺序无关 / 前缀三档 | `metrics.py` |
| 步数效率 | 参考步数 ÷ 实际工具调用数 + 冗余步数 | `metrics.py` |
| 失败归因 | 规则五分类 + LLM 裁判覆盖 | `metrics.py` / `engine.py` |
| 稳定性 | pass@k / pass^k（同任务多次采样） | `metrics.py::aggregate` |
| 成本与延迟 | token、步数、端到端耗时、可配单价算成本 | `engine.py` |
| 轨迹采集 | OpenAI / Anthropic 消息、内部 steps、tau-bench actions、BFCL function_calls | `services/agent_eval/trajectory.py` |
| 线上观测 | 代理调用日志还原成轨迹（无监督指标） | `services/agent_eval/proxy_collector.py` |
| 执行器 | ReAct 循环 + 确定性 mock 工具环境 | `runner.py` / `tools.py` |
| 基准集 | 中文 Agent 基准 40 条（5 域） | `suites.py` + `data/agent_benchmarks/` |

## 3. 数据模型（4 张表）

- `agent_tasks`：任务指令、初始状态、可用工具、期望工具/序列/参数、验收规则、参考步数、难度、领域
- `agent_eval_runs`：评测批次（被测模型、配置、状态、进度、汇总）
- `agent_trajectories`：一次执行（终态、步数、token、成本、延迟、成功、失败类别、逐指标得分、判定明细）
- `agent_steps`：逐步记录（思考 / 工具调用 / 工具返回 / 最终答复，含参数、返回、耗时、错误）

## 4. 轨迹规范化

统一收敛成 `Trajectory(steps, final_answer, final_state, usage, status)`：

- **OpenAI 消息**：assistant 的 `tool_calls` → tool_call 步；tool 角色消息 → tool_result 步（按 `tool_call_id` 配对，缺失时按顺序配对）
- **Anthropic 消息**：`tool_use` / `tool_result` content block
- **内部 steps**：落库重放与前端回放
- **外部基准**：tau-bench 的 `actions`、BFCL 的 `function_calls` / `turns`

工具参数既接受 dict 也接受 JSON 字符串（OpenAI 协议就是字符串），非法 JSON 保留原文不丢信息。

## 5. 指标定义

| 指标 | 定义 |
|---|---|
| `task_success` | 验收规则全通过为 1，否则 0 |
| `tool_selection_precision/recall/f1` | 集合语义，重复调用只算一次 |
| `tool_args_match` | 关键参数断言命中率；同一工具只要有一次调用满足全部断言即算命中 |
| `trajectory_match_strict` | 工具序列完全一致 |
| `trajectory_match_unordered` | 多重集合一致（顺序无关） |
| `trajectory_match_prefix` | 前 N 步一致，允许后续追加查询/确认 |
| `step_efficiency` | `min(1, 参考步数 / 实际工具调用数)` |

批次级：`success_rate`、`pass@k`（k 次采样至少一次成功）、`pass^k`（k 次全成功，衡量稳定性）、
`tool_error_rate`、`failure_distribution`、分域与分难度成功率、平均步数/token/成本/延迟。

## 6. 验收规则（success_check）

支持 `all` / `any` 组合，单条规则类型：

- `state_equals` / `state_contains` / `state_exists`：按点路径取环境终态（支持列表下标）
- `answer_contains` / `answer_regex`：看最终答复
- `tool_called` / `no_tool_error`：看工具行为
- `llm_judge`：给 rubric，交给裁判模型判定

数值比较做了宽松处理（`299.0` 与 `299`、`"299"` 与 `299` 视为相等），
避免金额类断言因为序列化类型差异误判失败。未知规则类型只判不通过并写明原因，不让整批评测崩掉。

## 7. 失败归因

五个类别，对应 JD 里「问题来自模型、上下文、工具还是执行系统」：

| 类别 | 含义 |
|---|---|
| `model_reasoning` | 选错工具、漏调、循环、提前放弃、答非所问 |
| `context_missing` | 任务信息不足，模型合理地要求澄清 |
| `tool_error` | 工具报错或参数用错 |
| `execution_env` | 沙箱/系统异常 |
| `timeout` | 超时未完成 |

规则版先行（超时 → 环境异常 → 工具报错 → 重复调用循环 → 漏调 → 参数不符 → 未收敛），
配置 `attribution: true` 时再用裁判模型覆盖规则结论，裁判失败保留规则结果。

## 8. 内置基准 agent_bench_zh_v1

- 40 条任务，5 个域各 8 条：订单退款、客服工单、知识库问答、日程协同、数据查询
- 难度：easy 17 / medium 13 / hard 10
- 15 个确定性 mock 工具（查用户/订单、退款、取消、建工单、改工单、检索知识库、查库存、查/约/取消日程、发通知、计算器等）
- 任务共享 `BASE_STATE`，每条只写 `state_patch` 差异，保证同一任务在不同模型、不同时间跑出的终态可比
- 工具会故意制造失败（已签收订单退款、库存为 0、日程时间冲突、优先级非法），用来检验模型的纠错与澄清能力

## 9. 执行器

`ReActRunner` 复用既有出站客户端（Anthropic / OpenAI 双协议、密钥解密、超时控制同一套），
循环「模型 → 工具调用 → 工具返回」直到给出最终答复或触达步数上限。
工具环境在执行侧同样做授权校验：模型凭空调一个本任务没授权的工具会被拒绝，不会被算成成功。

## 10. 实测结果

见第 14 节实测记录。

## 11. API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/v1/agent-evals/suites` | 内置任务集与工具定义 |
| POST | `/api/v1/agent-evals/suites/{suite}/sync` | 任务集同步入库（幂等） |
| GET / POST | `/api/v1/agent-evals/tasks` | 任务列表 / 手工新增 |
| GET / POST | `/api/v1/agent-evals/runs` | 批次列表 / 创建（可立即派发） |
| GET / DELETE | `/api/v1/agent-evals/runs/{id}` | 批次详情 / 删除 |
| POST | `/api/v1/agent-evals/runs/{id}/start\|cancel` | 启动 / 取消 |
| GET | `/api/v1/agent-evals/runs/{id}/trajectories` | 轨迹列表（可只看失败） |
| GET | `/api/v1/agent-evals/trajectories/{id}` | 轨迹详情（逐步时间线） |
| POST | `/api/v1/agent-evals/runs/{id}/import-trajectories` | 导入外部轨迹直接评测 |
| POST | `/api/v1/agent-evals/collect-from-proxy` | 代理调用日志 → Agent 轨迹（默认 dry_run 只统计） |
| GET | `/api/v1/agent-evals/metrics` | 指标与归因类别说明 |

## 12. 面试怎么讲

30 秒版本：

> 我在评测平台里做了一套 Agent 轨迹级评测：任务集是 40 条带确定性 mock 工具的中文任务，
> 执行器用 ReAct 循环跑模型，产出逐步轨迹；指标覆盖任务成功率、工具选择 F1、参数断言、
> 轨迹匹配（严格/顺序无关/前缀）、步数效率、pass@k 稳定性，失败会归因到模型推理、上下文缺失、
> 工具错误、执行环境、超时五类。外部轨迹（tau-bench / BFCL 格式）可以直接导入评测，不消耗模型额度。

常见追问预案：

- **为什么轨迹匹配要三档？** 真实任务里「先查政策再退款」和「先退款再查政策」结果可能都对，顺序无关档避免过严；前缀档允许模型追加确认步骤。
- **失败归因怎么保证不是拍脑袋？** 规则版有明确优先级（超时 > 环境异常 > 工具报错 > 循环 > 漏调 > 参数），LLM 裁判只在规则结论之外做覆盖，裁判失败不影响主流程。
- **怎么防止模型作弊？** 工具环境是确定性的，写操作直接改状态，验收看终态而不是看模型说了什么。
- **稳定性怎么测？** 同一任务采样 k 次，pass@k 看能力上限，pass^k 看稳定性。

## 13. 已知边界

- 工具环境是 mock，不接真实外部系统；真实系统评测需要另接沙箱
- 基准是自建的，不是 tau-bench / BFCL 官方集；外部格式可导入，但没做官方集的一键适配
- 只评单 Agent，多 Agent 协同与人工接管率尚未覆盖
- 成本按配置单价估算，没有接上游真实计费
- 代理日志还原的观测轨迹没有任务定义，只算无监督指标；会话切分受客户端上下文压缩影响，可能把一段对话切成多条

## 14. 实测记录

批次：全量-M4-40任务-含轨迹序列（被测对象 minimax-m4，max_steps=10，temperature=0，每任务采样 1 次）

| 指标 | 数值 |
|---|---|
| 任务成功率 | 95.0%（40 条轨迹） |
| pass@1 / pass^1 | 95.0% / 95.0% |
| 工具选择 F1 | 0.925（精确率 0.894 / 召回率 0.992） |
| 关键参数断言命中率 | 0.900（10 条任务有断言） |
| 轨迹严格匹配 | 0.600（10 条任务有期望序列） |
| 轨迹前缀匹配 | 0.600 |
| 步数效率 | 0.834 |
| 平均工具调用 | 2.83 次 |
| 平均 tokens | 959.9 |
| 平均端到端延迟 | 5.45s |
| 工具报错率 | 0.0% |

分域成功率：

- customer_service：8 条，成功率 100.0%
- data：8 条，成功率 100.0%
- kb：8 条，成功率 100.0%
- order：8 条，成功率 75.0%
- schedule：8 条，成功率 100.0%

分难度成功率：

- easy：17 条，成功率 100.0%
- hard：10 条，成功率 100.0%
- medium：13 条，成功率 84.6%

失败归因分布：

- model_reasoning：2 条

### 两次全量运行的差异

同一模型、同一任务集、temperature=0，连续两次全量运行的成功率是 97.5% 与 95.0%，
失败用例也不完全相同（第二次多了 order_refund_denied）。
这说明上游模型在多步执行上仍有非确定性，单次采样不足以给 Agent 下结论——
这也是批次指标同时给 pass@k 与 pass^k 的原因：前者看能力上限，后者看稳定性。

轨迹匹配的三档差异同样有信息量：cs_full_flow 期望 [get_order, create_ticket, send_notification]，
模型实际多查了一次 get_user；sch_reschedule 期望先取消再创建，模型先建后取消。
任务都完成了（终态达标），但严格匹配为 0——这类「多余但无害」的调用正是步数效率要衡量的东西。

## 15. 代理日志 → 观测轨迹（无监督）

线上真实流量没有任务定义，但它是唯一能反映「真实 Agent 怎么跑」的数据。
`proxy_collector.py` 只读 `model_request_logs`，**零改动代理转发链路**：

- 为什么只读 `params.raw_request`：`messages` 列只存 role+content，`tool_calls` 与 `tool_call_id` 被丢弃；
  `raw_request` 存了完整原始请求体（assistant.tool_calls、role=tool 消息、tools 定义）
- **会话推断**：代理从不填 `session_id`（实测 446 条全为 null），客户端每轮带全量历史，
  所以用「跳过 system 的消息指纹前缀 + 6 小时时间窗 + 同一映射」把多轮请求聚成一条会话
- **幂等**：任务名 `proxy-{首条日志 id}`，重复采集不翻倍；全部已采过时不建空批次
- **无监督**：`expected_tools=None` 表示「期望未知」，工具选择指标返回 None 不参与汇总；
  轨迹不判定成功（`success` 落库为 NULL），汇总里 `success_rate` / `pass@k` 为 null，
  只给工具报错率、步数、token、延迟与状态分布
- **不假装完成**：最后一轮 `finish_reason=tool_calls` 说明工具结果还没回来，轨迹标 `incomplete`
- 任务指令会剥掉客户端注入的 `<system-reminder>` 块，否则读不出用户真实意图

实测（2026-12-31，390 条成功的代理 chat 日志）：

| 项 | 数值 |
|---|---|
| 扫描日志 / 还原会话 | 390 条 / 10 条 |
| 跳过（首轮还没出现工具调用） | 63 条 |
| 轨迹状态 | completed 4 / incomplete 6 |
| 平均步数 / 工具调用 | 212.5 / 99.7 |
| 平均 tokens（各轮累加） | 17,240 |
| 工具报错率 | 0.0% |

边界：

- 10 条会话里有 3 条的指令是 `[earlier conversation truncated for compaction retry]`——客户端做了上下文压缩，
  早期历史已被客户端丢弃，同一段真实对话可能被切成多条「会话」
- `raw_request` 的字符串叶子被截断到 16000 字符，长会话早期内容可能不全
- 工具返回多为字符串，只有 `{"error": ...}` / `{"ok": false}` 这类结构才算报错，工具报错率会偏低
- tokens 是各轮累加（每轮都重发历史），不等于一次任务的净消耗
