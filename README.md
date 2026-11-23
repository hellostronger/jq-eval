# 智能评估系统 (JQ-Eval)

RAG/LLM系统智能评估平台，支持多系统适配、指标市场、数据同步、根因分析。

## 快速开始

### 0. 一键启动（Windows，推荐）

```bat
start.bat
```

双击或命令行运行即可：自动拉起后端 API(8000)、Celery worker、前端(3000)
三个独立窗口（各自日志可见，关窗即停该服务），就绪后自动打开浏览器。
已运行的组件自动跳过（按端口判断），停止全部服务运行 `stop.bat`。

> 前置条件：`backend/.venv` 虚拟环境与 `frontend/node_modules` 已就绪，
> 缺失时脚本会给出提示或自动执行 `npm install`。
> 注意：本地 dev 与部署容器共用一台 Redis，队列库号经 `.env` 的
> `CELERY_BROKER_DB`/`CELERY_RESULT_DB` 隔离（默认 1/2），避免多环境互相抢占任务。

### 1. 启动中间件

```bash
# 启动所有中间件
docker-compose up -d

# 查看状态
docker-compose ps

# 查看日志
docker-compose logs -f milvus

# 停止
docker-compose down
```

### 2. 验证服务

```bash
# 验证 PostgreSQL
docker exec -it jqeval-postgres psql -U jqeval -d jqeval -c "SELECT 1"

# 验证 Redis
docker exec -it jqeval-redis redis-cli -a jqeval123 ping

# 验证 Milvus (等待启动完成，约30秒)
curl http://localhost:9091/healthz
```

### 3. 配置环境变量

```bash
# 复制环境变量模板
cp .env.example .env

# 根据需要修改配置
```

## 中间件连接信息

| 服务 | 地址 | 用户名 | 密码 |
|-----|------|--------|------|
| PostgreSQL | localhost:5432 | jqeval | jqeval123 |
| Redis | localhost:6379 | - | jqeval123 |
| MinIO API | localhost:9000 | minioadmin | minioadmin123 |
| MinIO Console | http://localhost:9001 | minioadmin | minioadmin123 |
| Milvus | localhost:19530 | - | - |

## 服务端口说明

| 服务 | 端口 | 说明 |
|-----|------|------|
| PostgreSQL | 5432 | 数据库 |
| Redis | 6379 | 缓存/队列 |
| MinIO API | 9000 | 对象存储API |
| MinIO Console | 9001 | MinIO管理界面 |
| Milvus gRPC | 19530 | 向量数据库gRPC |
| Milvus Health | 9091 | 健康检查 |
| Milvus MinIO API | 9002 | Milvus内部MinIO |
| Milvus MinIO Console | 9003 | Milvus内部MinIO管理 |

## 项目结构

```
jq-eval/
├── backend/                 # 后端代码
│   ├── app/
│   │   ├── api/v1/         # API路由（24个路由模块，219个端点）
│   │   ├── core/           # 配置/数据库/Celery
│   │   ├── models/         # SQLAlchemy 模型（46张业务表，跨方言类型层）
│   │   ├── tasks/          # Celery 异步任务（评估/生成/解析/压测/爬虫）
│   │   └── services/       # 业务服务（adapters/metrics/llm/graph/training_data/vibe_agent...）
│   └── requirements.txt
├── frontend/                # React 18 + Vite 前端
│   └── src/
│       ├── pages/          # 22个页面（懒加载路由）
│       ├── api/            # 接口封装（axios 拦截器统一错误处理）
│       ├── components/     # 通用组件
│       ├── hooks/          # 轮询/WebSocket 复用钩子
│       └── types/          # TS 类型定义
├── docs/API.md             # API 文档
├── docker-compose.yml      # 中间件编排
├── .env.example            # 环境变量模板
└── 需求说明.md              # 设计文档
```

## 架构亮点（面试重点）

- **调用与评估分离的两段式设计**：先批量调用RAG/模型产出结果（invocation_results），评估任务可复用历史调用结果换指标重评，避免重复调用大模型浪费Token
- **OpenAI/Anthropic 双协议代理**：入站请求统一转内部表示（protocol_converter），出站按目标模型协议转换，SSE流式透传，映射密钥鉴权（hmac比对），调用日志记录请求/响应/时延
- **密钥静态加密**：上游 API 密钥与对外映射密钥 Fernet 加密落库，EncryptedText TypeDecorator 读写透明、历史明文渐进迁移，密钥轮换失败不留错误凭据
- **指标插件化**：所有指标实现 BaseMetric 接口并注册 REGISTRY，前端"指标市场"动态勾选组合，检索指标与生成指标按评估阶段分组
- **内置基准评测集**：两套原创中文基准随启动幂等入库——①综合问答基准（66 题，easy/medium/hard × simple/complex/multi_hop 全组合，考「会不会」）；②鲁棒性诊断基准（52 题 × 8 类探针：错误前提/应拒答/近义干扰/单位陷阱/否定反转/多条件完整/上下文冲突/歧义识别，考「坏情况下会不会出洋相」，逐探针拆解成绩直接定位失效模式）。文件 sha256 冻结版本，内容变更升版重建（被引用则跳过保护历史结果）；加载时 fail-fast 校验分层覆盖与集内去重，质量报告随数据集可查，新环境开箱即可跑「调用 → 评估 → 归因」
- **多源数据同步**：Dify/FastGPT/n8n/自定义库 四种同步适配器，字段映射可配置，同步前先探测连接/预览Schema，快照机制保证历史可追溯
- **Celery 工程化**：NullPool 规避 asyncpg 跨 event loop 连接崩溃；任务失败统一 rollback+重取+标记 FAILED；PROGRESS 状态实时上报；任务超时与 acks_late 配置
- **前端工程化**：路由级代码分割 + vendor按依赖分包（echarts/antd/mermaid独立chunk）；轮询串行化防请求堆积；WebSocket 卸载防泄漏；统一错误拦截器

## 功能特性

- **RAG系统适配**: 支持Dify、Coze、FastGPT、n8n、自定义系统
- **数据同步**: 从主流RAG系统数据库同步分片、QA数据
- **指标市场**: 用户可勾选组合评估指标
- **评估引擎**: Ragas + EvalScope + 自研指标
- **根因分析**: 评估结果分析与调参建议
- **badcase 分步归因**: 低分样本按链路环节分桶（调用失败 / gold 漏召 / 召回了没答好 / 链路正常 / 无检索轨迹 / 缺 gold 分片），`GET /evaluations/{id}/analysis` 直接给出各环节占比与瓶颈环，`GET /evaluations/{id}/results?attribution=retrieval_miss` 按环筛样本；跨系统对比（`POST /evaluations/compare`）逐题给出各系统归因，能看出同一道题在 A 系统漏召、在 B 系统答不好
- **长任务落库韧性**: 远端 PG/Redis 抖动是常态（一次 RAG 调用或一批 ragas 要几分钟）。评估结果逐批落库、写失败换新 session 重试、终态按结果表重算（全部样本都有结果就 completed），调用批次同口径；取消标志读取失败只记日志、不推翻已算出的分数。`POST /evaluations/{id}/cancel?force=true` 给 worker 未领取的孤儿 running 任务一个库侧出口
- **派发前置校验**: 所选指标含生成类（`requires_llm`）时，创建/运行/重试三处统一校验 LLM 模型是否配了 API Key 与 endpoint，缺凭据直接 400 并点名模型与被挡的指标，不再让任务进 worker 跑几分钟后回一段 langchain 内部报错
- **空闲事务治理**: 进入长时间打分前先 `commit` 结束准备阶段的事务，两个数据库引擎统一带 `idle_in_transaction_session_timeout`（15min）。此前 worker 被强杀/断网会在远端 PG 留下"本地 socket 已消失、服务端仍挂着 idle in transaction"的幽灵连接，带着表锁常驻并把 `ALTER TABLE` 挡成 `LockNotAvailableError`
- **调用批次取样范围**: 建批次可带 `qa_limit`/`qa_offset`（按题目创建顺序取样），几千题的大语料先跑 40 题试点，不必再复制一个重复数据集；创建、执行、重试补齐、终态反推四处共用同一份范围口径（`services/dataset/qa_scope.py`），`total_count` 与进度分母都按范围内条数算。两列可空，老批次行为不变（迁移 `005_add_batch_qa_scope.sql`）。复用该批次发起评估时评估也套同一份范围：实测 2556 题数据集挂 50 题批次，评估按整数据集取 QA，范围外题目没有调用结果、只能拿空上下文参与打分，`hit@k`/`recall` 被稀释成"像大面积漏召"的假数字，进度还因分母是 2556 一直停在 0%
- **检索 gold 回填**: `POST /datasets/{id}/qa-records/backfill-targets` 按题目匹配只写 `target_chunk_ids`，不新增记录、不动答案与上下文——基准导入后 gold 为空（字段没认出、或只有页码没跟被测系统返回的 chunk id 对齐）时，原先只能重建数据集，而历史调用批次与评估都挂在旧 `dataset_id` 上，等于全部作废。默认只补空（`overwrite=true` 才覆盖），支持 `dry_run` 预演、题目空格/大小写归一化匹配、同题多份 gold 判为歧义并跳过；数据集页「导入数据」有「只补齐检索 gold」开关
- **调用结果去重与排队态**: worker 被强杀后 Celery 会重投调用任务，旧实现每跑一条就追加一行，实测 5 题批次长出 6 行、`completed_count=6/total=5`——进度超 100%，下游评估还把同一题双计。现在写结果同事务删掉同题旧行（`_write(dedupe_qa_record_id=...)`），终态计数按「每条 QA 的最后一行」统计，历史重复行也不会顶穿 `total_count`。界面另按 `status=running && started_at is null` 显示「排队中」：派发时就置 running，而 worker 单并发（`--pool=solo`）时后面的批次要等几十分钟才真正领取，此前只能看着 0 进度的 running 猜是排队还是卡死
- **重投幂等**: broker 断线重连后 kombu 会把"已投递未 ack"的消息再投一次，实测一个已取消的评估因此复活、重打 5 分钟 ragas 并撞上当天模型配额。调用任务与评估任务现在都拒绝终态重投（`completed`/`cancelled` 直接返回 `already_*`，不重新调用模型、不写新行），用户主动重跑仍走 `POST /run`、`/retry`（派发前先把状态置回 running）
- **快照机制**: 历史数据冻结，保证可追溯
- **检索轨迹与通道级归因**: 调用结果新增 `trace`（`InvocationResult.trace`，迁移 `006_add_invocation_trace.sql`），由接入层透传被测系统回传的检索轨迹（通用 HTTP 连接器按 `ask.trace_path` 取，默认响应里的 `trace`），落库前经 `compact_trace` 收拢（通道排序留 40 项、定位轮次留 8 轮、单条 48KB 封顶，并保留 `*_total` 以免把截断读成"没有"）。评估侧因此能在「漏召」之下再判一层：`/evaluations/{id}/analysis` 的 `retrieval_trace_analysis` 给出每路自己的 `hit@k`/`recall`/gold 最好名次，以及断点分布——`lost_in_fusion`（某一路已捞到且名次落在最终窗口内、却被融合排序挤出，该调配比或加 reranker）、`lost_in_truncation`（gold 在通道里的名次已经超出最终列表长度，是被 top-k 截断，只有调大 top-k 有用）、`channel_all_miss`（各通道都没有，该动分片和索引）是三种完全不同的修法；实测踩过：单通道 vector 路的 badcase 原本全被判成 `lost_in_fusion`，其实是通道回 40 条、最终留 20 条，gold 排第 29，按融合层去调权重不会有任何收益。`root_cause.sub_stage` 直接指出这一层（`top_k` / `fusion` / `index`），`/results?step=` 可按断点筛 badcase，`/results/{id}/trace` 取单条完整轨迹。没有轨迹的老系统一律记 `no_trace`，不会被误算成漏召
- **单题调试与 profile 参数透传**: `POST /rag-systems/{id}/query` 也返回 `retrieval_ids` 与收纳后的 `trace`，跑整批之前就能同时确认「能不能连通」和「召回对不对」；连接配置里的 dict 值（如 RRF 权重 `{"vector": 3}`）能被 `{{weights}}` 原类型展开——此前只铺开标量，占位符会原样发出去，被对端按 dict 校验打回 422
- **向量检索**: Milvus高性能向量检索
- **调用与评估解耦**: 调用批次(Invocation)与评估(Evaluation)分离，支持复用调用结果重评（reuse_invocation），同一批对话可换指标/换模型反复评估
- **模型调用映射代理**: 对外暴露 OpenAI/Anthropic 协议端点（/v1/chat/completions、/v1/messages），按映射转发到目标模型，协议自动互转，调用日志全量落库，支持流式
- **大模型压测**: QPS上限探测与响应时间分布两种模式，直连模型或RAG系统，输出P50/P90/P99延迟、错误分类汇总与失败样本
- **文档解析**: 集成 minerU 官方API批量解析 PDF/图片/Office 文档，解析产物入库支持二次评估
- **训练数据质量评估**: 面向 LLM/Embedding/Reranker/DPO/奖励模型 等训练数据的专项指标引擎，输出质量标签与改进建议
- **多模态嵌入评测**: 独立页面（`/mm-embeddings`）评测图文嵌入模型的检索排序能力。支持 MMEB 官方 jsonl 与通用 jsonl/zip 导入（图片自动入 MinIO、按内容哈希去重），OpenAI 兼容 content_array/messages 与 Gemini `batchEmbedContents` 两种协议，图片可选 base64 内联或预签名 URL；按查询统计 Recall@1/5/10、MRR@10、nDCG@10，支持 T→T / T→I / I→T / I→I 等模态分组宏平均，并提供「只看漏召」的逐条 badcase 与 Top-K 候选明细。全程不调用 LLM 打分，接口见 `docs/API.md` 第 10 节
- **Prompt管理**: 提示词版本管理、A/B 对比与自动优化
- **标注纠错闭环**: 评估结果可转标注任务，LLM辅助生成纠错建议
- **VibeAgent**: 对话式生成 RAG 工作流（自然语言→Mermaid 流程图→可运行代码）
- **知识图谱构建**: LightRAG 实体/关系抽取，构建知识图谱

## 技术栈

| 层 | 技术 |
|----|------|
| 前端 | React 18 + TypeScript + Ant Design 5 + ECharts + Vite |
| 后端 | Python 3.10+ / FastAPI (async) / SQLAlchemy 2 (asyncpg) |
| 异步任务 | Celery + Redis（Beat 定时调度，任务进度实时上报） |
| 存储 | PostgreSQL (JSONB) / Milvus (向量) / MinIO (对象) / Redis |
| 评估 | Ragas / EvalScope / 自研指标引擎（检索与生成阶段解耦） |
| LLM接入 | LangChain（统一超时/重试），多模型映射代理 |

## 常用命令

```bash
# 启动服务
docker-compose up -d

# 停止服务
docker-compose down

# 停止并删除数据卷
docker-compose down -v

# 查看服务日志
docker-compose logs -f [service_name]

# 重启单个服务
docker-compose restart milvus
```

## 本地启动指南（开发环境）

> 以下命令在 Windows（PowerShell）下验证过，Linux/Mac 差异之处已标注。

### 0. 前置要求

- Python 3.10+（开发与测试验证环境为 3.10，3.11/3.12 兼容）
- Node.js 18+、pnpm（`npm i -g pnpm`）
- Docker（用于中间件）

### 1. 配置环境变量

```bash
# 在项目根目录执行（首次）
cp .env.example .env
```

`.env` 已默认指向 localhost 的中间件，如需修改连接信息直接编辑该文件。

### 2. 启动中间件

```bash
docker-compose up -d
# 验证
curl http://localhost:9091/healthz   # Milvus
```

### 3. 启动后端（端口 8000）

```powershell
cd backend

# 首次：创建虚拟环境并安装依赖
python -m venv venv
venv\Scripts\pip install -r requirements.txt

# 后续启动（dev.py = uvicorn --reload，但修掉了 Windows 上的重载卡死）
venv\Scripts\Activate.ps1
python dev.py
```

Linux/Mac：

```bash
cd backend
python3 -m venv venv
venv/bin/pip install -r requirements.txt
source venv/bin/activate
python dev.py
```

验证：

- 健康检查：http://localhost:8000/health → `{"status":"healthy",...}`
- API 文档：http://localhost:8000/docs

### 4. 启动前端（端口 3000，新开终端）

```powershell
cd frontend

# 首次：安装依赖
pnpm install

# 后续启动
pnpm dev
```

访问 http://localhost:3000，Vite 已将 `/api` 代理到后端 8000 端口，无需额外配置跨域。

### 5. 启动 Celery Worker（异步任务必需，新开终端）

评估任务、测试集生成、数据同步、爬虫等长耗时操作都走 Celery，不启动则页面任务会一直停留在等待状态。

```powershell
cd backend
.venv\Scripts\Activate.ps1
# Windows 必须加 --pool=solo
celery -A app.core.celery_app worker --pool=solo --loglevel=info
```

Linux/Mac：

```bash
cd backend
source .venv/bin/activate
celery -A app.core.celery_app worker --loglevel=info
```

### 6. 启动 Celery Beat（可选，定时任务调度）

只有定时抓取 RSS 新闻源等周期任务需要，按需启动：

```powershell
cd backend
.venv\Scripts\Activate.ps1
celery -A app.core.celery_app beat --loglevel=info
```

### 启动检查清单

| 检查项 | 命令/地址 | 预期 |
|-------|----------|------|
| Milvus | `curl http://localhost:9091/healthz` | OK |
| 后端 | http://localhost:8000/health | `{"status":"healthy"}` |
| 前端 | http://localhost:3000 | 页面正常渲染 |
| 前端代理 | http://localhost:3000/api/v1/health | 返回后端健康 JSON |
| 就绪检查 | http://localhost:8000/api/v1/ready | 全依赖正常 200 ready；任一中间件失联 503 degraded（分项在 body） |

### 常见问题

- **后端启动报 `SyntaxError` / 接口 500**：确认在项目根目录创建了 `.env`，且中间件容器已启动。
- **前端依赖安装后 vite 启动报 esbuild 错误**：pnpm 可能拦截了构建脚本，执行 `pnpm approve-builds` 勾选 esbuild 后重装。
- **评估任务一直 pending**：Celery Worker 未启动，见第 5 步。
- **端口占用**：后端默认 8000、前端默认 3000，可在启动命令或 `frontend/vite.config.ts` 中调整。

## 测试

```bash
cd backend
source venv/bin/activate   # Windows: .env\Scripts\Activate.ps1
pytest                     # 94 个用例，SQLite 内存库，无需任何中间件，秒级完成
```

测试体系说明：模型层通过 `app/core/db_types.py` 的跨方言类型（UUIDType/JSONType/ArrayType）
在 PostgreSQL（生产）与 SQLite（测试）间共享同一套定义；回归测试覆盖路由注册顺序
（静态路由防 `/{uuid}` 遮蔽）、任务派发状态机（running/回滚）、协作式取消、分页稳定性、
数据导入健壮性、子资源归属校验、双协议代理端到端链路、自研指标数学正确性，
以及 Celery 配置自省（非法键/Beat 任务名/URL 漂移）与 /ready 就绪探针降级语义。

CI：GitHub Actions（backend pytest + frontend tsc/build），push/PR 自动触发。

## 开发

- 设计文档：[需求说明.md](./需求说明.md)
- API 接口文档：[docs/API.md](./docs/API.md)（核心接口；全部 219 个端点可启动后端后访问 http://localhost:8000/docs 查看交互式文档）
- 检索与分析思路：[检索分析.md](./检索分析.md)
