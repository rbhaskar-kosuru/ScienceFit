"""FastAPI app: /ask and /health. Models load on the first /ask, not at import, so the API starts fast and
/health never loads the embedder or reranker. Local Qdrant allows one process: stop the API before ingesting."""
import hmac
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config
from .rag import RAG
from .store import StoreError, VectorStore

SECRET_HEADER = "X-API-Secret"


def build_app(cors_origins: list[str] | None = None) -> FastAPI:
    """No origins → no CORS middleware, so browsers on other sites can't call the API."""
    app = FastAPI(title="ScienceFit")
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=[SECRET_HEADER, "Content-Type"], allow_credentials=False)
    return app


app = build_app(config.CORS_ORIGINS)


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    return VectorStore()


@lru_cache(maxsize=1)
def get_rag() -> RAG:
    """Built on the first /ask, then reused. Tests swap it with app.dependency_overrides."""
    return RAG(store=get_store())


def require_secret(x_api_secret: str | None = Header(None)) -> None:
    """Read at request time, so a blank API_SHARED_SECRET leaves /ask open. One reply for missing and wrong."""
    expected = config.API_SHARED_SECRET
    if not expected:
        return
    given = x_api_secret or ""
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="unauthorized")


class Query(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(config.TOP_K, ge=1, le=10)


@app.get("/health")
def health(store: VectorStore = Depends(get_store)) -> JSONResponse:
    """200 only when the index can answer; 503 on an empty or unreachable store, so host checks see it."""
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
        "prompt_version": config.LLM_PROMPT_VERSION,
    }
    if error:
        body["error"] = error
    return JSONResponse(body, status_code=200 if chunks else 503)


@app.post("/ask", dependencies=[Depends(require_secret)])
def ask(q: Query, rag: RAG = Depends(get_rag)) -> dict:
    return rag.ask(q.question, top_k=q.top_k)
