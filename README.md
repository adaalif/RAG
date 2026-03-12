# 📓 RAG Notebook

A **NotebookLM-style** Retrieval-Augmented Generation app that lets you upload documents and chat with them using AI. Built with hybrid retrieval (BM25 + vector search), reranking, and streaming responses.

![Python](https://img.shields.io/badge/Python-3.12+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Orchestration-1C3C3C?logo=langchain&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

## Key Features

- **Notebook Management** — Create, switch, and delete notebooks to organize documents by topic
- **Document Upload** — Ingest PDF, TXT, and Markdown files with automatic chunking
- **Hybrid Retrieval** — BM25 keyword search + ChromaDB vector search, fused with Reciprocal Rank Fusion (RRF)
- **Reranking** — FlashRank cross-encoder reranker for higher-precision results
- **Streaming Responses** — Token-by-token SSE streaming from Groq's LLM
- **Source Citations** — Every answer includes expandable source snippets
- **LangSmith Tracing** — Full observability of the retrieval → rerank → generate pipeline
- **Token-Efficient Design** — Small chunks (512 chars), deduplication, concise prompts, capped output

## Technology Stack

| Layer | Technology |
|---|---|
| **LLM** | [Groq](https://groq.com) (Llama 3.3 70B) |
| **Orchestration** | [LangChain](https://langchain.com) |
| **Embeddings** | all-MiniLM-L6-v2 (local, via HuggingFace) |
| **Vector Store** | [ChromaDB](https://www.trychroma.com) (persistent, per-notebook) |
| **Keyword Search** | BM25 via `rank-bm25` |
| **Reranker** | [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) (ms-marco-MiniLM-L-12-v2) |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com) + Uvicorn |
| **Frontend** | [Streamlit](https://streamlit.io) |
| **Tracing** | [LangSmith](https://smith.langchain.com) |
| **Package Manager** | [UV](https://docs.astral.sh/uv/) |
| **Containerization** | Docker + Docker Compose |

## Architecture

```
┌─────────────────┐        ┌──────────────────────────────────────────┐
│   Streamlit UI  │──SSE──▶│           FastAPI Backend                │
│   (port 8501)   │◀──────▶│           (port 8000)                    │
└─────────────────┘        │                                          │
                           │  ┌─────────────┐   ┌──────────────────┐ │
                           │  │  ChromaDB    │   │  BM25 Index      │ │
                           │  │  (vectors)   │   │  (keywords)      │ │
                           │  └──────┬───────┘   └────────┬─────────┘ │
                           │         └──────┬─────────────┘           │
                           │                ▼                         │
                           │     Reciprocal Rank Fusion               │
                           │                ▼                         │
                           │        FlashRank Reranker                │
                           │                ▼                         │
                           │     Groq LLM (streaming)                 │
                           └──────────────────────────────────────────┘
```

## Getting Started

### Prerequisites

- **Python 3.12+**
- **[UV](https://docs.astral.sh/uv/getting-started/installation/)** package manager
- **Groq API key** — [Get one free](https://console.groq.com)
- *(Optional)* **LangSmith API key** — [Sign up](https://smith.langchain.com)

### Installation

```bash
# Clone the repo
git clone https://github.com/adaalif/RAG.git
cd RAG

# Install dependencies with UV
uv sync

# Copy and fill in your API keys
cp .env.example .env
# Edit .env with your GROQ_API_KEY (and optionally LANGSMITH_API_KEY)
```

### Running Locally

Open two terminals:

```bash
# Terminal 1: Start the backend (wait for "All models ready" before using)
uv run uvicorn backend.main:app --reload --port 8000

# Terminal 2: Start the frontend
uv run streamlit run frontend/app.py --server.port 8501
```

Then open **http://localhost:8501** in your browser.

### Running with Docker

```bash
# Copy and configure .env first
cp .env.example .env

# Build and run
docker compose up --build
```

- Backend: `http://localhost:8000`
- Frontend: `http://localhost:8501`

## Project Structure

```
RAG/
├── backend/
│   ├── main.py            # FastAPI app, endpoints, startup model loading
│   ├── rag_chain.py       # Ingestion, RAG prompt, streaming + non-streaming query
│   ├── retriever.py       # Hybrid retrieval (BM25 + vector), RRF fusion, FlashRank reranking
│   ├── models.py          # Pydantic request/response schemas
│   └── notebook_store.py  # JSON-file notebook metadata store
├── frontend/
│   └── app.py             # Streamlit chat UI with SSE streaming
├── tests/
│   ├── test_api.py        # FastAPI endpoint tests (httpx + ASGI)
│   ├── test_notebook_store.py  # Notebook CRUD tests
│   └── test_retriever.py  # RRF fusion logic tests
├── pyproject.toml         # UV project config & dependencies
├── Dockerfile             # Production container
├── docker-compose.yml     # Multi-service orchestration
├── .env.example           # Environment variable template
└── .gitignore
```

## Testing

```bash
# Install test dependencies
uv sync --all-extras

# Run tests
uv run pytest
```

Tests cover:
- **Notebook store** — CRUD operations with isolated temp storage
- **Retriever** — RRF fusion logic, deduplication, edge cases
- **API endpoints** — Async endpoint tests via httpx ASGI transport

## Development Workflow

1. Create a feature branch
2. Make changes — backend auto-reloads with `--reload`
3. Run `uv run pytest` to verify
4. Push and open a PR

## Configuration

All configuration is via environment variables (`.env` file):

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | Groq API key for LLM inference |
| `LANGSMITH_API_KEY` | ❌ | LangSmith key for tracing |
| `LANGSMITH_PROJECT` | ❌ | LangSmith project name (default: `rag-notebook`) |
| `LANGSMITH_TRACING` | ❌ | Set to `true` to enable tracing |

## License

MIT
