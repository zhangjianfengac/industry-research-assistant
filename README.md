# 行业调研 AI 助手

基于 LangChain 1.x create_agent + FastAPI + Milvus 的行业调研问答系统：上传行业资料后，通过 BM25 + 向量混合检索 + RRF 融合检索本地知识库，资料不足时自动联网补充，并给出带引用来源的流式回答。

## 功能特性

- **知识库构建**：支持上传 txt、md、docx、pdf（仅解析 PDF 文字层，不做 OCR），经 LangChain Loader 解析后递归切片、向量化写入 Milvus，并使用 MD5 去重。
- **混合检索**：BM25 关键词检索 + Milvus 向量语义检索，两路各召回 Top20，RRF 融合后取 Top7。
- **资料不足兜底**：Top1 余弦相似度低于阈值（默认 0.62）时，判定本地资料不足，由 Agent 自动调用联网检索工具补充。
- **联网检索**：使用 ddgs 调用 DuckDuckGo → 抓取网页正文 → MD5 去重入库 → 返回可引用资料，形成知识库自增长。
- **短期记忆**：thread_id + InMemorySaver，并接入 langchain.agents.middleware.SummarizationMiddleware：消息超过 16 条自动摘要压缩，保留最近 6 条原文。
- **长期记忆**：用户偏好以 user_id 为标量字段存入 Milvus 的 user_memories 集合，每次提问先按 user_id 过滤再做向量检索，将相关偏好动态注入 system prompt。
- **会话管理**：会话历史按 user_id + thread_id 存入 Milvus 的 conversation_messages 集合，支持历史会话列表、加载、追问、删除及跨用户隔离。
- **规范化接口**：使用 Pydantic 做参数校验，统一 JSON 响应信封 {code, message, data}，包含业务错误码、异常分层与 X-Request-ID 日志追踪。

## 技术栈

| 模块 | 技术 |
|---|---|
| 后端框架 | FastAPI + Uvicorn（装饰器路由） |
| Agent | LangChain create_agent + Middleware（dynamic_prompt、SummarizationMiddleware） |
| 大模型 | langchain_ollama.ChatOllama（默认 qwen2.5:7b） |
| Embedding | sentence-transformers 加载 BAAI/bge-small-zh-v1.5（query 加指令前缀，文档不加） |
| 向量库 | Milvus（HNSW：M=16，efConstruction=200，搜索 ef=64，COSINE） |
| 稀疏检索 | rank-bm25（BM25Okapi），中文按字符 bigram 分词 |
| 文档解析 | LangChain Community Loaders（TextLoader、Docx2txtLoader、PyPDFLoader）+ RecursiveCharacterTextSplitter |
| 联网检索 | ddgs |
| 前端 | 原生 HTML / CSS / JavaScript |

## 系统架构

```text
浏览器（原生 HTML/CSS/JS）
        |  HTTP + SSE
        v
FastAPI 路由层  app/routes.py
        |
        v
Agent 层  app/agent.py
  |- create_agent + InMemorySaver(thread_id)
  |- dynamic_prompt：注入按 user_id 检索的长期偏好
  `- SummarizationMiddleware：短期记忆摘要压缩
        |  工具调用
        |-- local_search  --> retrieval.hybrid_search（BM25 + 向量 + RRF）
        |-- web_search    --> ddgs 搜索 -> 抓正文 -> MD5 去重入库
        `-- memory        --> Milvus user_memories 读写
```

**一次问答流程**：

1. 校验 thread_id 是否属于当前 user_id（跨用户请求直接拒绝）。
2. 若无内存状态，从 Milvus 会话历史恢复上下文。
3. Agent 判断意图：普通行业问题先调用 local_search。
4. local_search 返回 SUCCESS 时直接基于本地资料回答；返回 INSUFFICIENT 时调用 web_search 联网补充后再回答。
5. 回答流式推送，并附引用来源编号与 sources 列表；结束后写入 Milvus 会话历史。

## 目录结构

```text
行业调研助手/
├── main.py                  # 应用入口：FastAPI、lifespan、中间件、异常处理
├── requirements.txt
├── app/
│   ├── config.py            # 全局配置与日志
│   ├── embedder.py          # bge-small-zh-v1.5 向量化、BM25 分词
│   ├── documents.py         # 文档解析与入库（Loader → 切片 → 向量化 → Milvus）
│   ├── vector_store.py      # Milvus 三集合访问层（知识库 / 长期记忆 / 会话历史）
│   ├── retrieval.py         # BM25 内存索引 + 向量检索 + RRF 融合
│   ├── web_search.py        # ddgs 联网检索、正文抽取、网页增量入库
│   ├── tools.py             # Agent 三大工具：local_search / web_search / memory
│   ├── memory.py            # 长期偏好读写
│   ├── conversations.py     # 会话历史读写
│   ├── agent.py             # Agent 构建、动态提示词、流式对话
│   ├── schemas.py           # Pydantic 请求模型与统一响应
│   └── routes.py            # HTTP / SSE 接口
└── web/
    ├── index.html
    ├── style.css
    └── app.js
```

## 快速开始

### 1. 环境要求

- Python 3.11+
- Docker（运行 Milvus）
- 本地 Ollama，并拉取模型：ollama pull qwen2.5:7b
- 首次运行会从 Hugging Face 加载 BAAI/bge-small-zh-v1.5（可设置 EMBED_LOCAL_ONLY=1 使用本地缓存）

### 2. 启动 Milvus

```bash
docker start milvus-etcd milvus-minio milvus-standalone
```

### 3. 安装依赖并启动

```bash
pip install -r requirements.txt
python main.py
```

启动后访问：http://127.0.0.1:8000

### 4. 常用环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| HOST / PORT | 127.0.0.1 / 8000 | 服务监听地址 |
| OLLAMA_BASE_URL | http://127.0.0.1:11434 | 本机 Ollama 地址 |
| OLLAMA_MODEL | qwen2.5:7b | 对话模型 |
| MILVUS_URI | http://127.0.0.1:19530 | Milvus 地址 |
| EMBED_MODEL | BAAI/bge-small-zh-v1.5 | Embedding 模型 |
| EMBED_LOCAL_ONLY | 1 | 仅从本地缓存加载 embedding |
| TOP1_THRESHOLD | 0.62 | 本地资料充足判定阈值 |

## 接口说明

| 接口 | 方法 | 说明 |
|---|---|---|
| /api/health | GET | Milvus / Ollama / 分块数量健康检查 |
| /api/documents/upload | POST | 上传并解析文档（multipart，最多 10MB） |
| /api/documents | GET | 知识库文档列表 |
| /api/documents/delete | POST | 按 MD5 删除文档及其分块 |
| /api/ask | POST | 流式问答（SSE） |
| /api/conversations | GET | 历史会话列表 |
| /api/conversations/{thread_id} | GET | 会话详情与消息 |
| /api/conversations/delete | POST | 删除会话 |
| /api/memories | GET | 用户长期偏好列表 |
| /api/memories/delete | POST | 删除长期偏好 |

普通接口统一返回：

```json
{"code": 0, "message": "ok", "data": {}}
```

/api/ask 通过 SSE 返回事件流：

- tool_start / tool_end：工具调用开始 / 结束
- token：回答增量文本
- sources：引用来源列表
- done：回答完成
- error：错误信息（业务码 + 提示）

## 设计亮点

- **检索兜底闭环**：local_search 只用 Top1 相似度判断资料是否充足，不足时把决策权交给 Agent 调用 web_search；联网抓取的正文切片入库后，下次同样问题可直接命中本地知识库。
- **长期记忆复用检索链路**：偏好存入 Milvus 时带 user_id 标量字段，读取时先按 user_id 过滤再做向量检索，无需额外存储组件；同一套 embedding 服务同时服务知识库与记忆。
- **工具结果与传输层解耦**：工具通过 ToolRuntime.context 收集引用来源，由 Agent 流式层统一推送 sources 事件，工具本身不直接写 SSE。
- **过滤模型过程复述**：流式输出前通过句首判定过滤“我们将调用……”等工具调用计划文本，正文逐字透传，兼顾输出质量与流式体验。
- **三层断流防护**：request.is_disconnected() 主动退出 → 捕获 asyncio.CancelledError → 在 finally 中调用 stream.aclose() 释放资源。
- **本地模型代理隔离**：ChatOllama 与健康检查的 httpx 客户端均设置 trust_env=False，避免代理残留导致本机 Ollama 连接失败。

## 支持格式与限制

- 支持 .txt、.md、.docx、.pdf；PDF 仅解析文字层，扫描件不支持；老版 .doc 需先另存为 .docx。
- 文本编码自动兼容 UTF-8 / UTF-16 / GBK。
- 模型默认使用本地 qwen2.5:7b，回答质量受本地模型能力限制。
- 联网检索依赖第三方搜索后端，网络异常时会返回资料不足提示。
