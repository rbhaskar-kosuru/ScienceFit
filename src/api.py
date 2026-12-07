"""FastAPI app: /ask and /health. Importing it loads no model. At startup (the lifespan) a background thread builds
the RAG and loads the embedder and reranker, so the first /ask doesn't pay for them; until they are ready /health
returns 503 "loading". A failed load logs one redacted ERROR line and exits the process non-zero, so the host's
restart policy fires (Railway: on failure). An empty index is not a failure: /health stays 503 "degraded".
Local Qdrant allows one process: stop the API before ingesting."""
import hmac
import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import config
from .budget import DAILY_LIMIT_TEXT, DailyLimitReached, make_generate
from .llm import LLMQuotaError
from .rag import RAG
from .redact import redact
from .store import StoreError, VectorStore

SECRET_HEADER = "X-API-Secret"
WARM_UP_TEXT = "warm up"
log = logging.getLogger("uvicorn.error")  # uvicorn prints this logger


@dataclass
class Models:
    """Startup model loading: "loading" → "ready" (rag set) or "failed" (error set, then `exit(1)`). `done` is set
    either way. `exit` is os._exit: it ends the whole process from the loader thread; tests pass a fake."""
    status: str = "loading"
    error: str | None = None
    rag: RAG | None = None
    done: threading.Event = field(default_factory=threading.Event)
    exit: Callable[[int], None] = os._exit

    def load(self, build: Callable[[], RAG]) -> None:
        try:
            rag = build()
            warm_up(rag)
            self.rag, self.status = rag, "ready"
            log.info("models loaded: %s, %s", config.EMBED_MODEL, config.RERANK_MODEL)
        except Exception as e:  # a process that can never answer: exit so the host restarts it
            self.error, self.status = safe_error(e), "failed"
            log.error("model loading failed, exiting: %s", self.error)
            self.done.set()
            self.exit(1)
        finally:
            self.done.set()


def safe_error(e: Exception) -> str:
    """Exception type + redacted message, short: never a key; StoreError messages are already redacted."""
    return f"{type(e).__name__}: {redact(e)}"[:300]


def warm_up(rag: RAG) -> None:
    """One tiny call per model: loads the ONNX sessions now, not on the first /ask."""
    rag.store.embedder.embed_query(WARM_UP_TEXT)
    if config.SEARCH_MODE != "dense":
        rag.store.sparse.embed_query(WARM_UP_TEXT)
    rag.reranker.score(WARM_UP_TEXT, [WARM_UP_TEXT])


models = Models()


def build_rag() -> RAG:
    return rag_for(get_store())


def rag_for(store: VectorStore) -> RAG:
    """The LLM call goes through the daily token budget (off when LLM_DAILY_TOKEN_BUDGET is blank)."""
    return RAG(store=store, generate=make_generate(store.client))


def start_loading(state: Models) -> threading.Thread:
    """Loads in a thread so uvicorn serves /health ("loading") meanwhile. build_rag is looked up at call time, so
    tests can swap it for a fake."""
    thread = threading.Thread(target=state.load, args=(build_rag,), name="load-models", daemon=True)
    thread.start()
    return thread


@asynccontextmanager
async def lifespan(app: FastAPI):
    start_loading(models)
    yield


def build_app(cors_origins: list[str] | None = None) -> FastAPI:
    """No origins → no CORS middleware, so browsers on other sites can't call the API."""
    app = FastAPI(title="ScienceFit", lifespan=lifespan)
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=[SECRET_HEADER, "Content-Type"], allow_credentials=False)
    return app


app = build_app(config.CORS_ORIGINS)

_store_lock = threading.Lock()  # the loader thread and /health may both ask first; local Qdrant allows one client


@lru_cache(maxsize=1)
def _store() -> VectorStore:
    return VectorStore()


def get_store() -> VectorStore:
    with _store_lock:
        return _store()


def get_models() -> Models:
    """Tests swap it with app.dependency_overrides."""
    return models


def get_rag(state: Models = Depends(get_models)) -> RAG:
    """The RAG the startup thread built. An /ask during loading waits up to MODEL_READY_WAIT seconds (a woken
    container answers its first request), then 503."""
    state.done.wait(config.MODEL_READY_WAIT)
    if state.rag is None:
        raise HTTPException(status_code=503, detail="models not ready")
    return state.rag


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


def store_health(store: VectorStore) -> dict:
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
    return body


def apply_models(body: dict, state: Models) -> None:
    """Models not ready → "loading"; failed → "degraded" with the load error (after any store error)."""
    if state.status == "loading":
        body["status"] = "loading"
    elif state.status == "failed":
        body["status"] = "degraded"
        body["error"] = "; ".join(e for e in (body.get("error"), f"model loading failed: {state.error}") if e)


@app.get("/health")
def health(store: VectorStore = Depends(get_store), state: Models = Depends(get_models)) -> JSONResponse:
    """200 only when the models are loaded and the index can answer; 503 while loading, after a failed load, or on
    an empty or unreachable store, so host checks see it."""
    body = store_health(store)
    apply_models(body, state)
    return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)


def daily_limit() -> JSONResponse:
    """The reply when the day's token budget or the provider's daily quota is spent (docs/api.md)."""
    return JSONResponse({"detail": DAILY_LIMIT_TEXT, "code": "daily_limit"}, status_code=429)


@app.post("/ask", dependencies=[Depends(require_secret)], response_model=None)
def ask(q: Query, rag: RAG = Depends(get_rag)) -> dict | JSONResponse:
    try:
        return rag.ask(q.question, top_k=q.top_k)
    except (DailyLimitReached, LLMQuotaError) as e:
        log.warning("daily limit: %s", type(e).__name__)
        return daily_limit()
