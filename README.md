# RAG 知识库问答系统

基于 RAG（Retrieval-Augmented Generation）架构的智能文档问答系统。支持多种文档格式上传、混合检索策略、多轮对话，并提供 REST API 和 Web 界面。

## 功能特性

- **多格式文档支持** — PDF、TXT、Markdown、DOCX 自动解析
- **混合检索** — 向量语义检索 + BM25 关键词检索，通过 RRF 算法融合
- **多轮对话** — 基于 LRU 的会话管理，支持问题改写解决指代消歧
- **双入口** — Streamlit Web 界面 + FastAPI REST API
- **检索评估** — 内置评估模块，量化检索准确性和回答质量
- **容器化部署** — 提供 Dockerfile 和 docker-compose 配置

## 技术架构

```
┌─────────────────────────────────────────────────────┐
│                     用户交互层                        │
│   Streamlit (Web UI)    │    FastAPI (REST API)      │
└────────────┬────────────┴────────────┬───────────────┘
             │                         │
             ▼                         ▼
┌─────────────────────────────────────────────────────┐
│                     业务逻辑层                        │
│                                                       │
│  ┌──────────────┐  ┌─────────────┐  ┌──────────────┐ │
│  │  QA Chain     │  │ Conversation│  │  Evaluator   │ │
│  │  问答链       │  │ 对话管理     │  │  评估模块    │ │
│  └──────┬───────┘  └─────────────┘  └──────────────┘ │
│         │                                             │
│         ▼                                             │
│  ┌──────────────────────────────────────┐            │
│  │        Hybrid Retriever              │            │
│  │   ┌──────────┐  ┌─────────────┐     │            │
│  │   │  Vector   │  │    BM25     │     │            │
│  │   │  Search   │  │   Search    │     │            │
│  │   └────┬─────┘  └──────┬──────┘     │            │
│  │        │    RRF 融合     │           │            │
│  │        └───────┬────────┘           │            │
│  └────────────────┼────────────────────┘            │
│                   ▼                                   │
│  ┌──────────────────────────────────────┐            │
│  │           数据存储层                   │            │
│  │  ChromaDB (向量) │ BM25Index (内存)   │            │
│  └──────────────────────────────────────┘            │
└───────────────────────────────────────────────────────┘
```

**数据处理流程（Ingestion）：**
```
文档 → DocumentLoader → TextSplitter → EmbeddingGenerator → ChromaDB + BM25Index
```

**问答流程（Query）：**
```
用户提问 → [问题改写] → HybridRetriever(向量+BM25) → RRF融合 → 组装Prompt → LLM → 回答
```

## 项目结构

```
rag-knowledge-qa/
├── app.py                      # Streamlit 前端入口
├── server.py                   # FastAPI 后端入口
├── config/
│   └── settings.py             # 配置管理
├── src/
│   ├── document_loader.py      # 文档加载器（PDF/TXT/MD/DOCX）
│   ├── text_splitter.py        # 文本分割器（递归分割+重叠）
│   ├── embeddings.py           # Embedding 生成（OpenAI API）
│   ├── vector_store.py         # 向量数据库（ChromaDB）
│   ├── bm25_retriever.py       # BM25 关键词检索（手写实现）
│   ├── hybrid_retriever.py     # 混合检索器（RRF 融合）
│   ├── conversation.py         # 多轮对话管理（LRU 策略）
│   ├── qa_chain.py             # QA 问答链
│   ├── models.py               # Pydantic 数据模型
│   └── logger.py               # 日志模块
├── api/
│   ├── dependencies.py         # FastAPI 依赖注入
│   └── routes/
│       ├── health.py           # 健康检查
│       ├── documents.py        # 文档 CRUD API
│       └── chat.py             # 问答 API（含流式）
├── evaluation/
│   └── evaluator.py            # 检索质量评估
├── tests/
│   └── test_basic.py           # 测试套件（18 个测试）
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .gitignore
```

## 快速开始

### 1. 克隆并安装

```bash
git clone https://github.com/your-username/rag-knowledge-qa.git
cd rag-knowledge-qa
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY
```

### 3. 启动 Web 界面

```bash
streamlit run app.py
```

### 4. 启动 API 服务

```bash
uvicorn server:app --reload --port 8000
# API 文档: http://localhost:8000/docs
```

### 5. Docker 部署

```bash
docker-compose up -d
# 前端: http://localhost:8501
# API:  http://localhost:8000/docs
```

### 6. 运行测试

```bash
python -m tests.test_basic
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/api/v1/documents/upload` | 上传文档 |
| GET | `/api/v1/documents/list` | 列出已导入文档 |
| DELETE | `/api/v1/documents/clear` | 清空知识库 |
| POST | `/api/v1/chat/ask` | 知识库问答 |
| POST | `/api/v1/chat/ask/stream` | 流式问答（SSE） |

**问答请求示例：**

```bash
curl -X POST http://localhost:8000/api/v1/chat/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "这份文档的主要内容是什么？",
    "strategy": "hybrid",
    "top_k": 5,
    "conversation_id": "session_1"
  }'
```

## 核心模块详解

### 混合检索（Hybrid Retrieval）

单独使用向量检索或 BM25 各有局限：

| 检索方式 | 优势 | 劣势 |
|----------|------|------|
| 向量检索 | 语义理解强（"汽车"匹配"车辆"） | 精确关键词匹配弱 |
| BM25 | 精确关键词匹配强 | 无法理解同义词/语义 |
| **混合检索** | **两者互补** | 需要融合算法 |

本项目使用 **Reciprocal Rank Fusion (RRF)** 算法融合两种检索结果，解决了不同检索策略分数量纲不一致的问题。

### BM25 实现

手写实现 BM25 算法（非调用第三方库），包含完整的数学公式注释：
- TF 饱和处理
- IDF 逆文档频率
- 文档长度归一化

### 多轮对话

通过 **问题改写** 解决多轮对话中的指代消歧问题：

```
用户: "Python 是什么？"
助手: "Python 是一种编程语言..."
用户: "它的创建者是谁？"     ← "它"指代不明
      ↓ 改写
      "Python 的创建者是谁？" ← 改写后可独立检索
```

### 检索评估

内置评估模块，支持以下指标：
- **Source Hit Rate** — 检索是否命中正确文档
- **Keyword Hit Rate** — 回答是否包含关键信息
- **Average Retrieval Score** — 检索相关性得分

## 可调参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 500 | 文本块最大字符数 |
| `CHUNK_OVERLAP` | 50 | 相邻块重叠字符数 |
| `TOP_K` | 5 | 检索返回数量 |
| `VECTOR_WEIGHT` | 0.7 | 混合检索中向量权重 |
| `MAX_HISTORY_TURNS` | 10 | 对话保留最大轮数 |
| `EMBEDDING_MODEL` | text-embedding-3-small | Embedding 模型 |
| `CHAT_MODEL` | gpt-3.5-turbo | LLM 模型 |

## 技术栈

- **Python 3.10+**
- **OpenAI API** — Embedding + LLM
- **ChromaDB** — 向量数据库
- **FastAPI** — REST API 框架
- **Streamlit** — Web 界面
- **Pydantic** — 数据校验
- **Docker** — 容器化部署

## License

MIT
