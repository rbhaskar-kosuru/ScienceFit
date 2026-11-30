"""FastAPI app: /ask and /health. Models load on the first /ask, not at import, so the API starts fast and
/health never loads the embedder or reranker. Local Qdrant allows one process: stop the API before ingesting."""
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from . import config
from .rag import RAG
from .store import StoreError, VectorStore

app = FastAPI(title="ScienceFit")


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    return VectorStore()


@lru_cache(maxsize=1)
def get_rag() -> RAG:
    """Built on the first /ask, then reused. Tests swap it with app.dependency_overrides."""
    return RAG(store=get_store())


class Query(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(config.TOP_K, ge=1, le=10)


@app.get("/health")
def health(store: VectorStore = Depends(get_store)) -> dict:
    try:
        chunks, error = store.count(), None
    except StoreError as e:  # already redacted: names the service and what failed
        chunks, error = 0, str(e)
    body = {
        "status": "ok" if chunks else "degraded",
        "store": "qdrant (server)" if config.QDRANT_URL else "qdrant (local)",
        "collection": store.name,
        "chunks": chunks,
        "embedder": config.EMBED_MODEL,
        "reranker": config.RERANK_MODEL,
        "llm": config.LLM_MODEL,
    }
    return {**body, "error": error} if error else body


@app.post("/ask")
def ask(q: Query, rag: RAG = Depends(get_rag)) -> dict:
    return rag.ask(q.question, top_k=q.top_k)
