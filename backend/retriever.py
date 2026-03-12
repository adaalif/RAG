import json
import os
import pickle
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# ── Singleton embedding model ──────────────────────────────────────
_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
    return _embeddings


# ── Singleton reranker ─────────────────────────────────────────────
_ranker = None


def get_ranker() -> Ranker:
    global _ranker
    if _ranker is None:
        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=os.path.join(DATA_DIR, "flashrank_cache"))
    return _ranker


# ── Vector Store (ChromaDB) ───────────────────────────────────────
def get_vectorstore(notebook_id: str) -> Chroma:
    persist_dir = os.path.join(DATA_DIR, "chroma", notebook_id)
    os.makedirs(persist_dir, exist_ok=True)
    return Chroma(
        collection_name=notebook_id,
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def vector_search(notebook_id: str, query: str, k: int = 20) -> list[Document]:
    vs = get_vectorstore(notebook_id)
    if vs._collection.count() == 0:
        return []
    return vs.similarity_search(query, k=k)


# ── BM25 Index ────────────────────────────────────────────────────
def _bm25_path(notebook_id: str) -> str:
    d = os.path.join(DATA_DIR, "bm25", notebook_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "index.pkl")


def _docs_path(notebook_id: str) -> str:
    d = os.path.join(DATA_DIR, "bm25", notebook_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "docs.pkl")


def build_bm25_index(notebook_id: str, documents: list[Document]):
    """Append documents to the BM25 index for a notebook."""
    path = _bm25_path(notebook_id)
    dpath = _docs_path(notebook_id)

    # Load existing docs if present
    existing_docs: list[Document] = []
    if os.path.exists(dpath):
        with open(dpath, "rb") as f:
            existing_docs = pickle.load(f)

    all_docs = existing_docs + documents
    tokenized = [doc.page_content.lower().split() for doc in all_docs]
    bm25 = BM25Okapi(tokenized)

    with open(path, "wb") as f:
        pickle.dump(bm25, f)
    with open(dpath, "wb") as f:
        pickle.dump(all_docs, f)


def bm25_search(notebook_id: str, query: str, k: int = 20) -> list[Document]:
    path = _bm25_path(notebook_id)
    dpath = _docs_path(notebook_id)
    if not os.path.exists(path) or not os.path.exists(dpath):
        return []

    with open(path, "rb") as f:
        bm25: BM25Okapi = pickle.load(f)
    with open(dpath, "rb") as f:
        docs: list[Document] = pickle.load(f)

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [docs[i] for i in top_indices if scores[i] > 0]


# ── Reciprocal Rank Fusion ────────────────────────────────────────
def reciprocal_rank_fusion(
    result_lists: list[list[Document]], k: int = 60
) -> list[Document]:
    """Fuse multiple ranked lists using RRF. Returns deduplicated docs sorted by fused score."""
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list):
            key = doc.page_content[:200]  # Dedup key
            if key not in doc_map:
                doc_map[key] = doc
                scores[key] = 0.0
            scores[key] += 1.0 / (k + rank + 1)

    sorted_keys = sorted(scores, key=scores.get, reverse=True)
    return [doc_map[k] for k in sorted_keys]


# ── Hybrid Retrieve + Rerank ──────────────────────────────────────
def hybrid_retrieve(notebook_id: str, query: str, top_n: int = 5) -> list[Document]:
    """
    1. Vector search (top-20) + BM25 search (top-20)
    2. Fuse via RRF
    3. Rerank with flashrank → return top_n
    """
    vec_results = vector_search(notebook_id, query, k=20)
    bm25_results = bm25_search(notebook_id, query, k=20)

    fused = reciprocal_rank_fusion([vec_results, bm25_results])

    if not fused:
        return []

    # Rerank with flashrank
    ranker = get_ranker()
    passages = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(fused[:30])  # Cap at 30 candidates for reranking
    ]
    rerank_request = RerankRequest(query=query, passages=passages)
    reranked = ranker.rerank(rerank_request)

    # Map back to Documents
    results = []
    for item in reranked[:top_n]:
        idx = item["id"]
        results.append(fused[idx])

    return results
