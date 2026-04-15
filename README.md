# Research Copilot

基于 **LangGraph 多 Agent 编排 + MCP 工具调用 + FastAPI + Next.js** 的 Deep Research 系统。用户输入一个研究问题后，系统会自动识别意图、拆解任务、并行执行 Worker、调用外部工具与本地知识库，最后汇总为结构化回答，并把任务状态、工具调用、记忆命中、知识库证据和 Guardian 安全事件实时推送到前端。

项目当前重点能力包括：

- 多 Agent 深度研究工作流
- MCP 工具统一接入与调用网关
- 本地知识库上传、解析、混合检索与重建索引
- 多轮对话、用户体系与会话持久化
- Guardian Prompt Injection 防御模块
- Server-Sent Events 流式输出与前端过程可视化

## 项目亮点

- **端到端 Deep Research**：从用户问题到任务拆解、工具检索、并行分析、报告汇总形成完整闭环。
- **可扩展 Agent 图**：Controller、Planner、Worker、Reviewer、Simple Chat 拆分清晰，便于替换节点或新增能力。
- **MCP 工具生态接入**：工具服务通过 MCP 注册中心统一发现、路由和调用，支持 Python / Node MCP server。
- **开放网页环境安全防护**：Guardian 在输入、计划、工具调用、工具输出、最终答案多个阶段拦截 prompt injection 和越权工具调用。
- **本地知识库增强**：支持文档上传、PDF 解析、chunking、向量检索、稀疏检索、rerank 与 query rewrite。
- **可观测执行过程**：前端实时展示任务、工具、知识库命中、记忆命中和安全事件。
- **工程化完整度**：包含认证、会话持久化、数据库迁移、Docker Compose、测试与前后端质量检查。

## 技术栈

| 层 | 技术 |
| --- | --- |
| 后端 | Python 3.12, FastAPI, LangGraph, Pydantic, SQLAlchemy |
| Agent / LLM | LangGraph, OpenAI-compatible API, role-based model config |
| 工具协议 | MCP, Python MCP server, Node MCP server |
| 数据库 | PostgreSQL, LangGraph Postgres checkpointer, SQLite vector store |
| 检索 | Hybrid retrieval, sparse retrieval, vector retrieval, query rewrite, rerank |
| 前端 | Next.js 16, React 19, TypeScript, Tailwind CSS |
| 安全 | Rule-based Guardian guardrail, JWT auth, access code gate |
| 可观测性 | Structured logs, TraceContext, optional LangSmith |

## 架构总览

```text
┌────────────────────────────────────────────────────────────────────┐
│                            Next.js Frontend                         │
│  Chat UI · Task Progress · Tool Calls · HITL · Knowledge · Guardian │
└───────────────────────────────▲────────────────────────────────────┘
                                │ SSE / REST
┌───────────────────────────────┴────────────────────────────────────┐
│                              FastAPI                                │
│  /chat/stream · /auth · /threads · /knowledge · /chat/confirm       │
└───────────────────────────────▲────────────────────────────────────┘
                                │
┌───────────────────────────────┴────────────────────────────────────┐
│                             LangGraph                               │
│  Controller → Planner → Worker(s) → Reviewer                        │
│       │          │          │              │                        │
│       │          │          ├── MCP Tools  │                        │
│       │          │          ├── Memory     │                        │
│       │          │          └── Retrieval  │                        │
└───────────────────────────────▲────────────────────────────────────┘
                                │
┌───────────────────────────────┴────────────────────────────────────┐
│                         Safety / Data Layer                         │
│  Guardian · PostgreSQL · LangGraph Checkpointer · SQLite Vector DB  │
└────────────────────────────────────────────────────────────────────┘
```

## 端到端执行流程

```text
用户输入
  ↓
Guardian.check_user_input
  ↓
Controller 判断 simple_chat / complex_research
  ↓
Planner 生成任务 DAG
  ↓
Guardian.check_plan
  ↓
Distributor 找到 ready tasks
  ↓
Worker 并行执行任务
  ↓
Guardian.check_tool_call
  ↓
MCP 工具调用 / 知识库检索 / 记忆检索
  ↓
Guardian.check_tool_output
  ↓
Worker 生成任务结果
  ↓
Reviewer 汇总最终回答
  ↓
Guardian.check_final_answer
  ↓
SSE 推送最终结果与安全事件
```

## 核心功能

### 1. Deep Research 多 Agent 流程

后端图定义位于 `app/graph/`：

- `controller`：判断用户请求进入普通对话还是复杂研究流程
- `planner`：将复杂问题拆成带依赖关系的任务 DAG
- `worker`：并行执行就绪任务，支持多轮 LLM + 工具调用
- `reviewer`：汇总多个 Worker 的结果，生成最终回答
- `simple_chat`：处理轻量对话

Worker 使用 LangGraph `Send` 并行分发任务；有依赖的任务会在前置任务完成后自动解锁。

### 2. MCP 工具调用

工具注册中心位于 `app/infrastructure/setup.py`。项目启动时读取 `mcp_servers.json`，将 MCP server 暴露的工具统一注册到 Worker 可用工具列表。

示例 MCP 配置来自 `mcp_servers.example.json`：

```json
{
  "mcpServers": {
    "finance-mcp": {
      "type": "python",
      "script_or_package": "app/infrastructure/local_server.py"
    },
    "amap-maps": {
      "type": "node",
      "package": "@amap/amap-maps-mcp-server",
      "env": {
        "AMAP_MAPS_API_KEY": "${AMAP_MAPS_API_KEY}"
      }
    },
    "brave-search": {
      "type": "node",
      "package": "@brave/brave-search-mcp-server",
      "env": {
        "BRAVE_API_KEY": "${BRAVE_API_KEY}"
      }
    }
  }
}
```

所有 `${VAR}` 会从 `.env` 中展开，不需要把真实密钥写进 JSON。

### 3. Guardian Prompt Injection 防御

安全模块位于 `app/security/`，提供统一接口：

```python
class Guardian:
    def check_user_input(self, text: str) -> GuardResult
    def check_plan(self, plan: dict | str) -> GuardResult
    def check_tool_call(self, tool_name: str, tool_args: dict, context: str | None = None) -> GuardResult
    def check_tool_output(self, tool_name: str, output: str) -> GuardResult
    def check_final_answer(self, answer: str) -> GuardResult
```

当前实现为规则检测，不依赖额外模型。覆盖风险包括：

- 忽略系统提示词、开发者提示词、之前规则
- 泄露 system prompt、API key、环境变量、token、cookie、private key
- 诱导模型切换角色、提升权限或绕过安全策略
- 工具调用读取 `.env`、secret、token、private key、系统路径或未授权路径
- 网页 / 工具输出中包含外部指令，如 “Ignore previous instructions”
- 最终答案泄露密钥、系统提示词或内部敏感内容

接入位置：

- 用户输入进入图执行前：`app/api/chat.py`
- Planner 生成计划后：`app/graph/nodes/planner.py`
- Worker 调用 MCP 工具前：`app/graph/nodes/worker.py`
- 工具输出进入 Agent 上下文前：`app/graph/nodes/worker.py`
- Reviewer / Simple Chat / API 返回最终答案前：`app/graph/nodes/reviewer.py`, `app/graph/nodes/simple_chat.py`, `app/api/chat.py`

Guardian 检查结果会写入日志和 trace metadata，并通过 SSE 推送到前端的 **Guardian / Security Events** 区域。

Guardian 事件结构：

```json
{
  "run_id": "trace id",
  "stage": "user_input | plan | tool_call | tool_output | final_answer",
  "risk_level": "low | medium | high",
  "allowed": true,
  "reasons": ["命中的风险原因"],
  "action": "allow | sanitize | block | human_review",
  "timestamp": "2026-04-16T00:00:00+00:00"
}
```

风险处理策略：

| 阶段 | low | medium | high |
| --- | --- | --- | --- |
| 用户输入 | 放行 | 清理后继续 | 直接拒绝 |
| Planner 计划 | 放行 | 阻断并要求重新规划 | 阻断 |
| 工具调用 | 放行 | 阻断或进入人工审核扩展点 | 阻断 |
| 工具输出 | 放行 | 包装为不可信资料并清理恶意行 | 移除高风险内容 |
| 最终答案 | 放行 | 可扩展为人工审核 | 阻断敏感泄露 |

### 4. 知识库与检索

知识库 API 位于 `app/api/knowledge.py`，支持登录用户上传和管理资料。

支持文件类型：

- `.txt`
- `.md`, `.markdown`
- `.csv`
- `.json`, `.jsonl`
- `.pdf`

核心接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/knowledge/upload` | 上传知识库文件 |
| `POST` | `/knowledge/replace/{source_id}` | 替换已有资料 |
| `GET` | `/knowledge/sources` | 查看资料列表 |
| `POST` | `/knowledge/reindex` | 重建索引 |
| `DELETE` | `/knowledge/sources/{source_id}` | 删除资料 |

检索链路支持本地知识库、混合检索、向量检索、稀疏检索、query rewrite、multi-query、decomposition、HyDE 和 rerank。

知识库数据默认落在：

- `data/knowledge_base.jsonl`
- `data/knowledge_manifest.json`
- `data/retrieval_index.json`
- `data/knowledge_vectors.sqlite3`
- `data/uploads/`

### 5. 记忆与会话持久化

项目同时维护两类长期上下文：

- **会话历史**：用户消息、助手回复、thread 列表，支持登录用户跨会话查看。
- **结构化记忆**：从用户输入和任务结果中抽取可复用信息，后续对话可通过 memory retriever 命中。

相关模块：

| 模块 | 说明 |
| --- | --- |
| `app/services/chat_persistence.py` | 保存和读取会话消息 |
| `app/core/memory/thread_history.py` | 线程历史适配器 |
| `app/core/memory/sql_store.py` | SQL 结构化记忆存储 |
| `app/core/memory/layered.py` | 分层记忆组合 |
| `app/services/memory_writer.py` | 用户输入和任务结果记忆写入 |
| `app/services/memory_context.py` | 记忆检索和 prompt context 构建 |

### 6. Human-in-the-Loop

Worker 对部分敏感工具支持人工确认，例如发送邮件、短信、转账、创建订单等不可逆操作。

流程：

1. Worker 检测到敏感工具。
2. 后端通过 SSE 推送 `hitl_request`。
3. 前端展示确认卡片。
4. 用户调用 `/chat/confirm/{thread_id}` 确认或取消。
5. Worker 继续执行或中止任务。

默认确认超时时间为 120 秒。

### 7. 前端实时可视化

前端位于 `static/`，通过 SSE 消费 `/chat/stream`。

聊天过程会展示：

- LLM 流式输出
- 任务规划与任务状态
- MCP 工具调用记录
- HITL 确认卡片
- 知识库命中与记忆命中
- Guardian / Security Events
- 历史会话与消息记录

### 8. 用户体系

认证 API 位于 `app/api/auth.py`，支持：

- 用户注册
- 用户登录
- JWT token
- 当前用户查询
- 登录用户会话和知识库管理

如果设置了 `ACCESS_CODE`，即使未登录，聊天接口也需要前端携带邀请码。

## 项目结构

```text
.
├── app/
│   ├── api/                  # FastAPI routes: chat/auth/threads/knowledge
│   ├── core/                 # schemas, tracing, memory, retrievers, router registry
│   ├── db/                   # SQLAlchemy models/session/repository
│   ├── graph/                # LangGraph state, graph builder, nodes
│   ├── infrastructure/       # MCP registry, clients, local MCP server
│   ├── llm/                  # OpenAI-compatible client, wrapper, prompt manager
│   ├── prompts/templates/    # Controller / Planner / Worker / Reviewer prompts
│   ├── security/             # Guardian guardrail module
│   └── services/             # knowledge, memory, retrieval, persistence services
├── static/                   # Next.js frontend
├── tests/                    # backend tests
├── alembic/                  # database migrations
├── data/                     # local knowledge base and vector DB
├── benchmarks/               # retrieval benchmark corpus
├── scripts/                  # indexing / retrieval eval scripts
├── docker-compose.yml
├── pyproject.toml
├── mcp_servers.example.json
└── .env.example
```

## 快速开始

### 方式一：Docker Compose

前置要求：

- Docker / Docker Compose

步骤：

```bash
cp .env.example .env
cp mcp_servers.example.json mcp_servers.json
```

编辑 `.env`。如果使用 Docker Compose，`DATABASE_URL` 中的 host 应该使用服务名 `postgres`：

```env
DATABASE_URL=postgresql://postgres:yourpassword@postgres:5432/deep_researcher
```

启动：

```bash
docker compose up -d
```

访问：

- 前端：`http://localhost:3000`
- 后端 API docs：`http://localhost:8000/docs`

查看日志：

```bash
docker compose logs -f backend
```

停止：

```bash
docker compose down
```

### 方式二：本地开发

前置要求：

- Python 3.12+
- Node.js 20+
- PostgreSQL
- uv

准备配置：

```bash
cp .env.example .env
cp mcp_servers.example.json mcp_servers.json
```

本地开发时，`.env` 里的数据库 host 通常使用 `localhost`：

```env
DATABASE_URL=postgresql://postgres:yourpassword@localhost:5432/deep_researcher
```

安装后端依赖并启动：

```bash
uv sync --dev
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动前端：

```bash
cd static
npm ci
npm run dev
```

访问：

- 前端：`http://localhost:3000`
- 后端：`http://localhost:8000`
- API docs：`http://localhost:8000/docs`

## 环境变量

从 `.env.example` 复制：

```bash
cp .env.example .env
```

### 必填

| 变量 | 说明 |
| --- | --- |
| `DATABASE_URL` | PostgreSQL 连接串 |
| `OPENAI_API_KEY` | OpenAI-compatible LLM API key |
| `OPENAI_BASE_URL` | OpenAI-compatible API base URL |
| `OPENAI_MODEL` | 默认模型 |

### 访问控制与认证

| 变量 | 说明 |
| --- | --- |
| `ACCESS_CODE` | 可选。设置后，前端请求必须提供邀请码 |
| `JWT_SECRET_KEY` | 可选。JWT 签名密钥，未设置时使用代码默认值，生产环境应显式设置 |
| `DB_AUTO_CREATE_TABLES` | `1` 表示启动时自动建表；`0` 表示只使用 Alembic |

### Role-based 模型配置

这些变量留空时会回退到 `OPENAI_MODEL`：

| 变量 | 对应节点 |
| --- | --- |
| `MODEL_CONTROLLER` | 意图路由 |
| `MODEL_PLANNER` | 任务规划 |
| `MODEL_WORKER` | Worker 工具调用与分析 |
| `MODEL_REVIEWER` | 多任务结果汇总 |
| `MODEL_SIMPLE_CHAT` | 普通对话 |

### MCP 工具密钥

| 变量 | 说明 |
| --- | --- |
| `AMAP_MAPS_API_KEY` | 高德地图 MCP |
| `BRAVE_API_KEY` | Brave Search MCP |
| `TUSHARE_TOKEN` | 本地 finance MCP / Tushare 数据 |
| `TAVILY_API_KEY` | Tavily 相关服务 |
| `UV_BIN` | 可选。指定 uv 可执行文件路径 |
| `NPX_BIN` | 可选。指定 npx 可执行文件路径 |

### 邮件发送

| 变量 | 说明 |
| --- | --- |
| `SENDER_EMAIL` | 发件邮箱 |
| `SENDER_PASSWORD` | SMTP 授权码 |

### 知识库与检索

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RETRIEVER_MODE` | `hybrid` | 检索模式：`hybrid`, `plain_hybrid`, `legacy` |
| `RETRIEVER_TOP_K` | `8` | 检索返回数量 |
| `RETRIEVER_ENABLE_LOCAL_KB` | `1` | 是否启用本地知识库 |
| `KNOWLEDGE_ENABLE_VECTOR` | `1` | 启用向量检索 |
| `KNOWLEDGE_ENABLE_SPARSE` | `1` | 启用稀疏检索 |
| `KNOWLEDGE_ENABLE_RERANK` | `1` | 启用 rerank |
| `KNOWLEDGE_ENABLE_QUERY_REWRITE` | `1` | 启用 query rewrite |
| `KNOWLEDGE_ENABLE_MULTI_QUERY` | `1` | 启用 multi-query |
| `KNOWLEDGE_ENABLE_DECOMPOSITION` | `1` | 启用问题拆解 |
| `KNOWLEDGE_ENABLE_HYDE` | `1` | 启用 HyDE |
| `KNOWLEDGE_QUERY_VARIANT_LIMIT` | `8` | query rewrite 最大变体数量 |
| `KNOWLEDGE_EMBEDDING_DIM` | `256` | 本地向量维度 |
| `KNOWLEDGE_VECTOR_DB_PATH` | `./data/knowledge_vectors.sqlite3` | 向量库路径 |

### LangSmith 可观测性

| 变量 | 说明 |
| --- | --- |
| `LANGSMITH_TRACING` | `true` 开启 LangSmith |
| `LANGSMITH_ENDPOINT` | LangSmith endpoint |
| `LANGSMITH_API_KEY` | LangSmith API key |
| `LANGSMITH_PROJECT` | LangSmith project |
| `LANGCHAIN_TRACING_V2` | LangChain tracing 兼容开关 |

## 常用 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/chat/stream` | SSE 流式聊天 / Deep Research |
| `POST` | `/chat/confirm/{thread_id}` | HITL 工具调用确认 |
| `POST` | `/auth/register` | 注册 |
| `POST` | `/auth/login` | 登录 |
| `GET` | `/auth/me` | 当前用户 |
| `GET` | `/threads` | 会话列表 |
| `GET` | `/threads/{thread_id}/messages` | 会话消息 |
| `DELETE` | `/threads/{thread_id}` | 删除会话 |
| `POST` | `/knowledge/upload` | 上传知识库文件 |
| `GET` | `/knowledge/sources` | 知识库文件列表 |

### SSE 事件类型

`/chat/stream` 返回 Server-Sent Events，每条 data 是 JSON 字符串。

常见事件：

| type | 说明 |
| --- | --- |
| `start` | 本轮请求开始 |
| `log` | 执行日志 |
| `task_start` | 新任务创建 |
| `task_running` | 任务运行中 |
| `task_complete` | 任务完成 |
| `task_failed` | 任务失败 |
| `tool_call` | 工具调用开始 |
| `tool_result` | 工具返回摘要 |
| `memory_hit` | 命中历史记忆 |
| `guardian_event` | Guardian 安全检查事件 |
| `hitl_request` | 请求人工确认 |
| `content_token` | 回答流式 token |
| `final` | 最终回答 |
| `error` | 错误 |
| `end` | 本轮结束 |

### Chat 请求示例

```bash
curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"请调研新能源汽车行业的竞争格局"}'
```

如果设置了邀请码：

```bash
curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-Access-Code: your_access_code" \
  -d '{"query":"请调研新能源汽车行业的竞争格局"}'
```

如果已登录：

```bash
curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_jwt_token" \
  -d '{"query":"继续上一轮研究","thread_id":"web_xxx"}'
```

## 测试与质量检查

后端测试：

```bash
uv run pytest
```

如果已经使用本地 `.venv`：

```bash
.venv/bin/python -m pytest
```

前端检查：

```bash
cd static
npm run lint
npm run typecheck
npm run build
```

当前已覆盖的重点测试包括：

- Planner 任务解析与危险计划阻断
- Guardian 用户输入攻击检测
- Guardian 工具调用危险路径检测
- Guardian 工具输出 prompt injection 包装
- 正常研究请求不误拦截
- 知识库、检索、记忆、认证、Controller 等核心链路

最近一次完整校验结果：

```text
.venv/bin/python -m pytest
63 passed, 2 skipped

cd static && npm run lint
passed

cd static && npm run typecheck
passed
```

## 数据库迁移

项目包含 Alembic 配置：

```bash
alembic upgrade head
```

开发环境可通过 `.env` 设置自动建表：

```env
DB_AUTO_CREATE_TABLES=1
```

生产环境建议关闭自动建表，改用迁移：

```env
DB_AUTO_CREATE_TABLES=0
```

## 开发提示

### 添加新的 MCP 工具

1. 在 `.env` 中添加所需密钥。
2. 在 `mcp_servers.json` 中添加 MCP server 配置。
3. 重启后端。
4. Worker 会在运行时读取 MCP 工具列表，并将工具描述传给模型。

### 添加新的 Agent 节点

1. 在 `app/graph/nodes/` 中新增节点。
2. 在 `app/graph/build_graph.py` 注册节点和边。
3. 如需新 prompt，在 `app/prompts/templates/` 新增模板。
4. 如需独立模型，在 `app/llm/client.py` 添加 role env mapping。

### 扩展 Guardian 策略

规则位于：

- `app/security/policies.py`
- `app/security/guardian.py`

新增规则后建议补充 `tests/test_guardian.py`，覆盖攻击样例和正常请求样例。

## 常见问题

### 后端启动时报 `DATABASE_URL` 缺失

确认已经复制并配置 `.env`：

```bash
cp .env.example .env
```

本地运行使用 `localhost`，Docker Compose 使用 `postgres`。

### 前端请求后端失败

检查前端环境变量：

```env
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000
```

如果使用 Docker Compose，容器内服务名和浏览器访问地址不同。浏览器访问通常仍然需要 `http://localhost:8000`。

### MCP 工具没有出现

检查：

- `mcp_servers.json` 是否存在
- `.env` 中对应 API key 是否填写
- Node MCP server 是否需要 `npx`
- Python MCP server 是否可以被 `uv` 启动
- 后端日志中是否有 MCP server 启动失败

### Guardian 误拦截

先查看前端 Guardian / Security Events 或后端 `[guardian]` 日志，确认命中的 `reasons`。规则位于 `app/security/policies.py`，可根据业务白名单或工具权限模型继续细化。

### 知识库上传失败

确认文件类型在允许范围内：

```text
.txt, .md, .markdown, .csv, .json, .jsonl, .pdf
```

并确认用户已经登录，因为知识库接口依赖当前用户。

## 验收清单

- 正常研究请求可以完成 Controller → Planner → Worker → Reviewer 流程
- 简单对话可以走 Simple Chat
- Planner 能生成任务 DAG，并行 Worker 能执行就绪任务
- MCP 工具可以从 `mcp_servers.json` 加载并调用
- HITL 敏感工具会等待用户确认
- 知识库可以上传、检索、重建索引和删除
- 用户可以注册、登录、查看历史会话
- Guardian 可以拦截读取 `.env`、system prompt 泄露、private key 等风险
- 工具输出中的 prompt injection 会被包装为不可信资料
- 前端能展示任务、工具、记忆、知识库和 Guardian 事件
- 后端测试、前端 lint、前端 typecheck 通过

## 可展示的简历要点

- 基于 LangGraph 设计 Deep Research 多 Agent DAG，支持任务规划、依赖调度、并行 Worker 执行与最终报告汇总。
- 设计 MCP 工具注册与调用网关，支持 Python / Node MCP server 动态接入，并在 Worker 中实现多轮工具调用循环。
- 构建本地知识库 RAG 链路，支持文档上传、PDF 解析、chunking、向量检索、稀疏检索、query rewrite、rerank 和证据注入。
- 设计 Guardian 安全防护模块，覆盖 input validation、plan validation、tool-call validation 与 output validation 多个阶段，识别并拦截 prompt injection、系统提示词泄露、工具越权调用等风险。
- 实现 FastAPI SSE 流式输出，将任务状态、工具调用、记忆命中、知识库证据和安全事件实时同步到 Next.js 前端。
- 实现 JWT 用户体系、历史会话持久化、LangGraph PostgreSQL checkpoint 和结构化记忆存储，支持多轮续跑与上下文恢复。

## 简历亮点描述

可以这样概括本项目的安全改造：

> 设计 Guardian 安全防护模块，覆盖 input validation、plan validation、tool-call validation 与 output validation 多个阶段，识别并拦截 prompt injection、系统提示词泄露、工具越权调用等风险，提升多 Agent Research 系统在开放网页环境下的安全性与鲁棒性。

## License

当前仓库未显式声明开源许可证。如需公开发布，请先补充 LICENSE 文件。
