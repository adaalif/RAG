import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.models import NotebookCreate, QueryRequest, QueryResponse, NotebookInfo
from backend import notebook_store
from backend.rag_chain import ingest_file, query_stream
from backend.retriever import get_embeddings, get_ranker

load_dotenv()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Eagerly load models at startup so they're cached for all requests."""
    logger.info("Loading embedding model")
    get_embeddings()
    logger.info("Embedding model loaded.")

    logger.info("Loading reranker model")
    get_ranker()
    logger.info("Reranker model loaded.")

    logger.info("All models ready — server is accepting requests.")
    yield


app = FastAPI(title="RAG Notebook API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health Check ───────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": True}


# ── Notebook CRUD ──────────────────────────────────────────────────

@app.post("/notebooks", response_model=NotebookInfo)
def create_notebook(req: NotebookCreate):
    nb = notebook_store.create_notebook(req.name)
    return nb


@app.get("/notebooks", response_model=list[NotebookInfo])
def list_notebooks():
    return notebook_store.list_notebooks()


@app.delete("/notebooks/{notebook_id}")
def delete_notebook(notebook_id: str):
    if not notebook_store.delete_notebook(notebook_id):
        raise HTTPException(status_code=404, detail="Notebook not found")
    return {"status": "deleted"}


# ── Document Upload & Ingestion ────────────────────────────────────

@app.post("/notebooks/{notebook_id}/upload")
async def upload_document(notebook_id: str, file: UploadFile = File(...)):
    nb = notebook_store.get_notebook(notebook_id)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found")

    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ("pdf", "txt", "md"):
        raise HTTPException(status_code=400, detail="Only PDF, TXT, and MD files are supported")

    # Save to temp file and ingest
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        chunk_count = ingest_file(notebook_id, tmp_path, file.filename)
        notebook_store.add_source(notebook_id, file.filename)
    finally:
        os.unlink(tmp_path)

    return {"filename": file.filename, "chunks": chunk_count}


# ── Query (Streaming SSE) ─────────────────────────────────────────

@app.post("/notebooks/{notebook_id}/query")
def query_notebook(notebook_id: str, req: QueryRequest):
    nb = notebook_store.get_notebook(notebook_id)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found")

    return StreamingResponse(
        query_stream(notebook_id, req.question),
        media_type="text/event-stream",
    )


# ── Sources ────────────────────────────────────────────────────────

@app.get("/notebooks/{notebook_id}/sources")
def get_sources(notebook_id: str):
    nb = notebook_store.get_notebook(notebook_id)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return {"sources": nb.get("sources", [])}

