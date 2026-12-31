# JQ-Eval · RAG / LLM 系统智能评估平台

> 面向「大模型应用 / AI Agent / AI Infra」岗位的工程化评估平台。
> **调用与评估分离**、**指标插件化**、**OpenAI/Anthropic 双协议代理**、**密钥环轮换**、**Agent 轨迹级评测**，
> 并附带一次真实入侵事件的完整处置记录。

## 30 秒自述（面试开场用）

> 我做了一个 RAG/LLM 系统的智能评估平台：把「调模型」和「评模型」拆成两段——
> 调用结果落库后，换指标可以重评，不必重复烧 Token。平台自带 262 个 API 端点、
> 56 张业务表、可插拔指标市场，内置 66 题综合基准与 52 题 × 8 类探针的鲁棒性基准。
> 它同时是一个双协议网关：对外暴露 OpenAI 和 Anthropic 两套协议，内部统一转成内部表示再出站，
> SSE 流式透传、密钥静态加密、可无感轮换。
> 平台还带一套 Agent 轨迹级评测：40 条中文任务 + 确定性 mock 工具，逐步记录工具调用，
> 指标覆盖任务成功率、工具选择 F1、参数断言、轨迹匹配与失败归因，外部轨迹可直接导入。
> 上线后遇到过一次真实的 Celery broker 注入攻击，我做了完整复盘并把防线写成了 CI 门禁。

## 核心数字（均为本仓库实测）

| 维度 | 数字 |
|---|---|
| 后端 Python | **49,626 行** / 215 个模块 |
| API | **26 个路由模块 / 262 个端点** |
| 数据表 | **56 张**业务表 |
| 前端 | **23 个页面**（React 18 + Vite + TypeScript） |
| 测试 | **66 个测试文件 / 556 个用例**，SQLite 内存库，CI 全绿 |
| 内置基准 | 综合问答基准 **66 题**（easy/medium/hard × simple/complex/multi_hop）+ 鲁棒性基准 **52 题 × 8 类探针**（sha256 冻结） |
| 压测（35 次真实调用） | 并发 20 时 **QPS 5.44 / 成功率 100% / P99 3.54s**，详见 [性能压测报告](docs/性能压测报告.md) |
| Agent 评测 | 内置中文 Agent 基准 **40 条**（5 域 × 8）+ 15 个确定性 mock 工具；实测成功率 **95.0%**、工具选择 F1 **0.92**、步数效率 **0.83**，详见 [Agent 评测设计与实现](docs/Agent评测设计与实现.md) |
| 依赖 | FastAPI 0.119 · SQLAlchemy 2.0 · Celery 5.6 · Redis 7.4 · Milvus 2.6 · MinIO 7.2 · LangChain 0.2 · LangGraph |

## 一、它解决什么问题

RAG/LLM 系统的效果评估有三个现实痛点：

1. **调一次模型很贵**——换个指标重跑一遍全量数据，Token 成本直接翻倍。
2. **指标散落各系统**——检索要看 hit@k / MRR / nDCG，生成要看忠实度 / 答案相关性，
   RAGAS、EvalScope、自研脚本各写一套口径，结果没法横向比。
3. **线上问题难归因**——答案不好，到底是召回没命中、通道排序错了，还是模型没答对？

JQ-Eval 的答案是**两段式**：

```
调用阶段（invocation）           评估阶段（evaluation）
─────────────────────         ─────────────────────────
批量调用 RAG/模型     ──►  落库 invocation_results
产出 answer/contexts/trace        │
                                   ├─► 换指标重评（不重复调模型）
                                   └─► 分阶段归因（漏召 / 通道级 hit@k 断点）
```

## 二、架构

```mermaid
flowchart TB
    subgraph CLI["接入层"]
        A1["AI 编程工具 / SDK<br/>Claude Code · Qoder · OpenAI SDK"]
    end
    subgraph EDGE["网关层"]
        N["Nginx :80<br/>/mm → 前端网关"]
    end
    subgraph APP["应用层"]
        F["前端网关<br/>React + Vite · Nginx"]
        B["FastAPI 后端<br/>26 模块 / 262 端点"]
        W["Celery Worker<br/>评估 · 解析 · 压测 · 爬取"]
        P["模型映射代理<br/>OpenAI ⇄ Anthropic"]
    end
    subgraph MW["数据层"]
        PG[("PostgreSQL<br/>56 张业务表")]
        RD[("Redis<br/>broker · cache")]
        MV[("Milvus<br/>向量索引")]
        MN[("MinIO<br/>对象存储")]
    end
    subgraph UP["上游模型"]
        LLM["OpenAI 兼容 / Anthropic<br/>vLLM 私有化 · 公有云 API"]
    end
    A1 --> N --> F --> B
    B --> P --> LLM
    B --> W
    B --> PG
    B --> RD
    B --> MV
    B --> MN
```

## 三、七个设计亮点（每个都带取舍）

### 1. 调用与评估分离
调用结果落库后，评估任务可复用历史调用结果换指标重评，**避免重复调用大模型浪费 Token**。
代价是结果表会变大，需要按 dataset 做归档。

### 2. 指标插件化
所有指标实现 `BaseMetric` 并注册 `REGISTRY`，前端「指标市场」动态勾选组合，
检索指标与生成指标按评估阶段分组。新增一个指标 = 写一个类 + 注册，不改主流程。

### 3. 双协议代理（OpenAI ⇄ Anthropic）
入站请求统一转成内部表示，出站按目标模型协议再转一次：

```
客户端(OpenAI 或 Anthropic) → 内部表示 → 上游模型(OpenAI 或 Anthropic)
```

- SSE 流式透传，事件序列保持上游语义
- 映射密钥 HMAC 比对鉴权
- 上游密钥 Fernet 静态加密落库
- 调用日志记录请求/响应/时延/用量

**协议一致性是我踩过的坑**：出站代理支持 Anthropic，直连适配器却只会拼 OpenAI 的
`/chat/completions`，于是同一个模型「代理能调、压测调不通」。
修复方式不是补一个 if，而是把协议差异收敛到 `app/services/llm/endpoints.py`——
**一份协议实现，两个调用方共用**，并用测试锁死（`tests/test_direct_llm_adapter_protocols.py`）。

### 4. 密钥环（Keyring）：主密钥轮换不用重录数据
`FIELD_ENCRYPTION_KEY`（当前主密钥）+ `FIELD_ENCRYPTION_KEYS`（历史主密钥列表）。
解密逐把尝试，加密永远用当前主密钥。轮换流程变成三步：

```bash
① 旧密钥追加进 FIELD_ENCRYPTION_KEYS
② 换上新的 FIELD_ENCRYPTION_KEY
③ python -m scripts.migrate_plaintext_keys --mode rotate   # 重写为新密文
```

上线前线上用的是「源码里公开的占位 `SECRET_KEY` 派生的加密密钥」——
**任何拿到源码的人都能解库里所有上游 API Key**。现已改为独立随机主密钥，
并把历史明文密钥全部迁成密文（15/15 模型 + 12/12 映射）。

### 5. 内置基准 + 鲁棒性探针
两套原创中文基准随启动幂等入库：
- **综合问答基准 66 题**：easy/medium/hard × simple/complex/multi_hop 全组合，考「会不会」
- **鲁棒性诊断基准 52 题 × 8 类探针**：错误前提 / 应拒答 / 近义干扰 / 单位陷阱 /
  否定反转 / 多条件完整 / 上下文冲突 / 歧义识别，考「坏情况下会不会出洋相」

文件 sha256 冻结版本，内容变更必须升版重建（被引用则跳过，保护历史结果）；
加载时 fail-fast 校验分层覆盖与集内去重。

### 6. VibeAgent：自然语言生成 RAG 工作流
LangGraph + 沙箱执行，槽位化对话状态 + Prompt 优化 → 用自然语言描述出可执行的 RAG 链路。

### 7. Agent 轨迹级评测
原平台只能评「单轮问答」，装不下多步执行。Agent 评测单独建了一套链路：

- **确定性 mock 工具环境**：15 个工具基于初始状态实现，写操作直接改状态，验收看终态而不是看模型说了什么
- **轨迹采集**：OpenAI / Anthropic 消息、内部 steps、tau-bench actions、BFCL function_calls 统一收敛成步骤序列
- **指标**：任务成功率、工具选择 P/R/F1、关键参数断言、轨迹匹配（严格/顺序无关/前缀）、步数效率、pass@k 稳定性
- **失败归因**：模型推理 / 上下文缺失 / 工具错误 / 执行环境 / 超时五类，规则版先行，LLM 裁判可覆盖
- **离线评测**：外部轨迹直接导入算指标，不消耗模型额度
- **线上观测**：代理调用日志可还原成 Agent 轨迹（只读 `raw_request`，会话靠消息前缀指纹推断）；
  没有任务定义时只算无监督指标，不假装给成功率，最后一轮停在工具调用就标 `incomplete`

代价是基准为自建（40 条），不是 tau-bench / BFCL 官方集；工具环境是 mock，真实系统要另接沙箱。

## 四、双协议代理怎么用

对外暴露两套协议，Base URL 里带映射 id：

```bash
BASE="http://<host>/mm"
KEY="sk-mx-<映射密钥>"

# Anthropic 协议
curl -sS -X POST "${BASE}/v1/messages" \
  -H "x-api-key: ${KEY}" -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model":"claude-sonnet-4-5","max_tokens":1024,
       "messages":[{"role":"user","content":"你好"}]}'

# OpenAI 协议
curl -sS -X POST "${BASE}/v1/chat/completions" \
  -H "Authorization: Bearer ${KEY}" -H "content-type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"你好"}]}'
```

入站的 `model` 名字会被忽略，出站一律使用目标模型配置里的 `model_name`——
所以客户端沿用自己习惯的模型名即可。

## 五、安全：一次真实入侵的复盘

**事件**：线上 worker 日志出现 `kombu.exceptions.ContentDisallowed: Refusing to deserialize
untrusted content of type pickle`，消息体是一段 base64 编码的 RCE 载荷（扫内网 → 下二进制 → 执行）。

**攻击链**：中间件 Redis 以宿主全网卡地址暴露公网、口令是仓库里的默认弱口令 → 攻击者直接往 Celery broker
队列写入原生消息 → 声明为 pickle content_type → 期望 worker 反序列化时执行。

**为什么没得手**：Celery 的 `accept_content=["json"]` + Kombu 的非可信内容防护，
载荷在反序列化闸口被拒。

**但真正的短板不是 pickle，是暴露面**：攻击者不需要漏洞，只需要一个弱口令。
其余中间件同样全网卡发布且沿用仓库默认口令；平台管理接口零鉴权。

**整改**（详见 [安全事件复盘](docs/安全事件复盘.md)）：
1. 管理口收回内网，对外只保留带密钥的推理端点
2. 主密钥独立随机生成 + 密钥环 + 明文密钥迁移
3. `tests/test_celery_security.py` 把序列化白名单钉成 CI 门禁
4. `scripts/check_no_plaintext_secrets.py` 扫描仓库里的明文密钥，CI 不过即失败
5. Celery URL 曾写成 `@property` 导致 `.env` 里的配置**静默不生效**——改为显式字段 + 回归测试

## 六、工程化

| 能力 | 实现 |
|---|---|
| 测试 | **66 个测试文件 / 556 个用例**，SQLite 内存库，CI 全绿 |
| CI | 后端 pytest + 覆盖率 + 密钥扫描闸门、前端 tsc + build、镜像构建验证 |
| 部署 | Docker Compose（单机）/ Kubernetes（`deploy/k8s/`：探针分离、最小权限、HPA、Ingress 只放行数据面） |
| 可观测 | 就绪探针 `/api/v1/ready` 分项返回依赖健康；存活探针 `/api/v1/health` 只探进程 |

**探针为什么要分开**：依赖抖动时 Pod 不该重启（重启治不了依赖问题），
但必须被摘出负载均衡。两个探针各司其职，测试里也钉死了「降级必须 503、响应体结构一致」。

## 七、快速开始

### Windows 一键启动（本地开发）

```bat
start.bat
```

双击或命令行运行即可：自动拉起后端 API(8000)、Celery worker、前端(3000) 三个独立窗口
（各自日志可见，关窗即停该服务），就绪后自动打开浏览器；已运行的组件按端口判断自动跳过，
停止全部服务运行 `stop.bat`。

> 前置条件：`backend/.venv` 与 `frontend/node_modules` 已就绪，缺失时脚本会提示或自动 `npm install`。
> 本地 dev 与部署容器共用一台 Redis 时，队列库号经 `.env` 的 `CELERY_BROKER_DB` / `CELERY_RESULT_DB` 隔离（默认 1/2）。

```bash
# 1. 中间件（Postgres / Redis / MinIO / Milvus）
docker compose -f docker-compose.yml up -d

# 2. 应用层（backend + worker + 前端网关）
docker compose -f deploy/docker-compose.app.yml up -d --build

# 3. 冒烟
GW="${FRONTEND_BIND:-127.0.0.1}:${FRONTEND_PORT:-8380}"
curl "http://${GW}/api/v1/health"
curl "http://${GW}/api/v1/ready"
```

| 服务 | 绑定 / 端口（配置项） | 说明 |
|---|---|---|
| 前端网关 | `FRONTEND_BIND:FRONTEND_PORT`（默认 `127.0.0.1:8380`） | SPA 静态托管 + `/api` 反代后端（默认只绑回环） |
| backend | 仅容器网络 | FastAPI |
| PostgreSQL | `POSTGRES_BIND:POSTGRES_HOST_PORT` | 业务数据 |
| Redis | `REDIS_BIND:REDIS_HOST_PORT` | broker(1) / result(2) 分库 |
| MinIO | `MINIO_BIND:MINIO_HOST_PORT` / `MINIO_CONSOLE_*` | 对象存储 |
| Milvus | `MILVUS_BIND:MILVUS_HOST_PORT` | 向量索引 |

端口与绑定地址的变量定义、默认值与收敛方式见 `.env.example`（中间件）与 `deploy/.env.example`（应用层）。

## 八、目录结构

```
jq-eval/
├── backend/
│   ├── app/
│   │   ├── api/v1/        # 26 个路由模块（proxy / evaluations / metrics / model_mappings ...）
│   │   ├── core/          # 配置 / 数据库 / Celery / 加密
│   │   ├── models/        # 56 张表的 SQLAlchemy 模型
│   │   ├── services/      # 19 个业务服务（llm / metrics / agent_eval / adapters / milvus / graph ...）
│   │   └── tasks/         # Celery 任务（评估 / 解析 / 压测 / 爬取）
│   ├── scripts/           # 运维脚本（密钥迁移 / 密钥扫描）
│   └── tests/             # 65 个测试文件
├── frontend/src/pages/     # 23 个页面
├── deploy/
│   ├── docker-compose.app.yml
│   └── k8s/               # Kubernetes 编排
└── docs/                  # API 文档 / 压测报告 / 安全复盘
```

## 九、面试问答准备

**Q：为什么要把调用和评估拆开？**
A：模型调用是成本大头。拆开后，换指标重评只跑评估阶段，Token 成本从「N 次调用」降到「1 次调用 + N 次本地计算」。

**Q：为什么自己写指标而不用 RAGAS / EvalScope？**
A：不是不用——我把它们作为外部指标接进来，同时保留自研指标。原因是外部指标的默认口径未必匹配业务，
而指标市场要允许用户按场景自由组合；同时自研指标能接内部知识（比如"我们的正确率定义"）。

**Q：双协议代理的价值是什么？**
A：把模型接入方和上游供应商解耦。客户端只会说 OpenAI 或 Anthropic 协议，上游可能任意一种，
中间做表示层转换 + SSE 透传；换供应商时客户端零改动。

**Q：Agent 场景下 tool calling 怎么处理？**
A：内部表示里保留 `tool_calls`，出站按目标协议还原成 `tool_use` / `tool_calls`，
入站再解析回统一结构。流式时 `input_json_delta` 会聚合成完整参数。

**Q：线上出过什么问题？**
A：讲安全事件复盘那一条——重点不是"我们被攻击了"，而是"我们发现真正的短板是暴露面，
于是把管理面和数据面分离、把弱口令换成独立强密钥、把防御写成了 CI 门禁"。


**Q：Agent 评测和 RAG 评测有什么本质区别？**
A：RAG 评的是「一次问答的质量」，Agent 评的是「一段执行的过程与结果」。所以指标从答案质量扩到轨迹：任务是否完成、工具选得对不对、参数对不对、步数是否冗余、失败出在哪一环。数据模型也不同——要存步骤、工具调用与终态，这也是我没有把它塞进原有 QA 表的原因。

**Q：怎么防止模型「嘴上说完成了」？**
A：验收规则看的是环境终态（订单状态、工单字段、日程列表），不是看模型回复。工具环境是确定性的，写操作直接改状态，模型不调用工具就改不了状态，任务自然判失败。

**Q：失败归因怎么保证不是拍脑袋？**
A：规则版有明确优先级（超时 > 执行环境 > 工具报错 > 循环调用 > 漏调工具 > 参数不符），LLM 裁判只在规则结论之外做覆盖，裁判调用失败不影响主流程，结论来源会记录在 details 里。
**Q：这套东西怎么保证不是纸上谈兵？**
A：数字都在本文顶部，全部来自仓库实测：543 个用例、35 次真实压测调用、一次真实入侵处置。

**Q：如果让你再做一遍，哪里会改？**
A：1）指标层补 GPU 显存/首 token 成本维度；2）评估结果做趋势回归（同一 dataset 跨版本对比）；
3）压测补故障注入（上游超时/限流）下的退避与熔断验证。

## 十、已知边界

- 压测样本量为 35 次（冒烟级基线），严肃容量规划需要每档 ≥ 200 次。
- 上游为公有云模型，延迟受其排队与思考深度影响，不代表私有化部署表现。
- Milvus 集合管理尚有手工操作，未完全平台化。
- Agent 基准是自建的 40 条中文任务，不是 tau-bench / BFCL 官方集；外部格式可导入，但未做官方集一键适配。
- Agent 工具环境为确定性 mock，不接真实外部系统；只覆盖单 Agent，多 Agent 协同与人工接管率尚未评测。
- 代理日志还原的观测轨迹没有任务定义，只算无监督指标；会话切分受客户端上下文压缩影响，可能把一段对话切成多条。
- 部分历史模型密钥因旧密钥丢失已不可恢复，相关模型与映射已停用。

## License

MIT
