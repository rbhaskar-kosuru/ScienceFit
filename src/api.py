"""FastAPI app: /ask and /health. Models load on the first /ask, not at import, so the API starts fast and
/health never loads the reranker (torch)."""
from functools import lru_cache

import ollama
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from . import config
from .ingest import VectorStore
from .rag import RAG

app = FastAPI(title="ScienceFit")


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    return VectorStore()


@lru_cache(maxsize=1)
def get_rag() -> RAG:
    """Built on the first /ask (loads the reranker), then reused. Tests swap it with app.dependency_overrides."""
    return RAG(store=get_store())


class Query(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(config.TOP_K, ge=1, le=10)


@app.get("/health")
def health(store: VectorStore = Depends(get_store)) -> dict:
    try:
        ollama.list()
        ollama_up = True
    except Exception:  # connection errors vary by ollama client version
        ollama_up = False
    chunks = store.count()
    return {
        "status": "ok" if ollama_up and chunks else "degraded",
        "ollama": ollama_up,
        "chunks": chunks,
        "llm": config.LLM_MODEL,
        "reranker": config.RERANK_MODEL,
    }


@app.post("/ask")
def ask(q: Query, rag: RAG = Depends(get_rag)) -> dict:
    return rag.ask(q.question, top_k=q.top_k)
