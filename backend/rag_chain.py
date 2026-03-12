import json as _json
from typing import Generator
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.retriever import get_vectorstore, build_bm25_index, hybrid_retrieve

from dotenv import load_dotenv

load_dotenv()

# ── Text Splitter (token-efficient: small chunks) ─────────────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],
)

# ── LLM ───────────────────────────────────────────────────────────
def get_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        max_tokens=1024,  # Token-efficient: cap response length
    )


# ── RAG Prompt (concise — token-efficient) ─────────────────────────
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the provided context. "
     "Cite the source filename in [brackets] when used. "
     "If the context doesn't contain the answer, say so."),
    ("human",
     "Context:\n{context}\n\n"
     "Question: {question}"),
])


# ── Document Ingestion ────────────────────────────────────────────
def ingest_file(notebook_id: str, file_path: str, filename: str) -> int:
    """Read a file, chunk it, store in both vector store and BM25 index. Returns chunk count."""
    # Extract text
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    if not text.strip():
        return 0

    # Chunk
    chunks = splitter.split_text(text)
    documents = [
        Document(page_content=chunk, metadata={"source": filename})
        for chunk in chunks
    ]

    # Store in ChromaDB
    vs = get_vectorstore(notebook_id)
    vs.add_documents(documents)

    # Store in BM25 index
    build_bm25_index(notebook_id, documents)

    return len(documents)


# ── Deduplicate overlapping chunks (token-efficient) ──────────────
def _deduplicate(docs: list[Document], threshold: float = 0.85) -> list[Document]:
    """Remove near-duplicate chunks based on simple token overlap ratio."""
    if not docs:
        return docs

    unique: list[Document] = [docs[0]]
    for doc in docs[1:]:
        tokens = set(doc.page_content.lower().split())
        is_dup = False
        for u in unique:
            u_tokens = set(u.page_content.lower().split())
            if not tokens or not u_tokens:
                continue
            overlap = len(tokens & u_tokens) / min(len(tokens), len(u_tokens))
            if overlap >= threshold:
                is_dup = True
                break
        if not is_dup:
            unique.append(doc)
    return unique


# ── Retrieve + build context (shared by stream and non-stream) ────
def _retrieve_context(notebook_id: str, question: str) -> tuple[str, list[dict]] | None:
    """Retrieve, rerank, deduplicate, and build context string. Returns (context, sources) or None."""
    docs = hybrid_retrieve(notebook_id, question, top_n=5)
    docs = _deduplicate(docs)

    if not docs:
        return None

    context_parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        context_parts.append(f"[{source}]: {doc.page_content.strip()}")
    context = "\n\n".join(context_parts)

    sources = [
        {"source": doc.metadata.get("source", "unknown"), "snippet": doc.page_content[:150]}
        for doc in docs
    ]
    return context, sources


# ── Streaming query (SSE format) ──────────────────────────────────
def query_stream(notebook_id: str, question: str) -> Generator[str, None, None]:
    """Stream RAG response as SSE events: 'data: <token>' lines, then 'event: sources'."""
    result = _retrieve_context(notebook_id, question)

    if result is None:
        yield "data: I couldn't find any relevant information in the uploaded documents.\n\n"
        yield "event: sources\ndata: []\n\n"
        return

    context, sources = result

    llm = get_llm()
    chain = RAG_PROMPT | llm | StrOutputParser()

    for chunk in chain.stream({"context": context, "question": question}):
        yield f"data: {chunk}\n\n"

    # Send sources as final SSE event
    yield f"event: sources\ndata: {_json.dumps(sources)}\n\n"


# ── Non-streaming query (for tests / fallback) ────────────────────
def query(notebook_id: str, question: str) -> dict:
    """Run the full RAG pipeline without streaming."""
    result = _retrieve_context(notebook_id, question)

    if result is None:
        return {
            "answer": "I couldn't find any relevant information in the uploaded documents.",
            "sources": [],
        }

    context, sources = result

    llm = get_llm()
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {"answer": answer, "sources": sources}

