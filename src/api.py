"""FastAPI app: /ask and /health. Importing it loads no model. At startup (the lifespan) a background thread builds
the RAG and loads the embedder and reranker, so the first /ask doesn't pay for them; until they are ready /health
returns 503 "loading". A failed load logs one redacted ERROR line and exits the process non-zero, so the host's
restart policy fires (Railway: on failure). An empty index is not a failure: /health stays 503 "degraded".
Local Qdrant allows one process: stop the API before ingesting.

Logging (src/logs.py): one-line records on stdout, never an IP, a header or a key. Every /ask, whatever its outcome,
writes one `ask_trace {json}` line and returns its ID in X-Request-ID; model loading writes one `startup_trace` line
(src/trace.py)."""
import hmac
import re
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Iterator
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import config, logs
from . import trace as tr
from .budget import DAILY_LIMIT_TEXT, BudgetedGenerate, DailyLimitReached, make_budget
from .llm import LLMError, LLMQuotaError
from .rag import RAG
from .ratelimit import RateLimited, RateLimiter, client_ip, valid_ip
from .redact import redact
from .small_talk import Sorter, clamp_turns
from .small_talk import make_client as sort_client
from .store import StoreError, VectorStore

SECRET_HEADER = "X-API-Secret"
CLIENT_IP_HEADER = "X-ScienceFit-Client-IP"  # the visitor's IP, set by the web page's server route
BUSY_TEXT = "ScienceFit is busy, try again in a moment."
WARM_UP_TEXT = "warm up"
URL = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.I)  # logs name the service, never the request URL
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
REQUEST_ID_HEADER = "X-Request-ID"
REFUSAL_REASON = {"no_relevant": "no_evidence", "off_topic": "off_topic"}  # rag's refusal stage → trace outcome
STATUS_OUTCOME = {401: "unauthorized", 422: "invalid_request", 503: "not_ready"}  # replies no handler named
log = logs.get("api")
logs.setup()


class NoClientAddress(logging.Filter):
    """Uvicorn's access line starts with the client's address ("1.2.3.4:5678 - POST /ask 200"); replace it, so no
    IP reaches the logs. The method, path and status stay (they show when the service was last called)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and record.args:
            record.args = ("-",) + record.args[1:]
        return True


logging.getLogger("uvicorn.access").addFilter(NoClientAddress())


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
            t0 = time.perf_counter()
            rag = build()
            warm_up(rag)
            self.rag, self.status = rag, "ready"
            log.info("models loaded: %s, %s", config.EMBED_MODEL, config.RERANK_MODEL)
            tr.emit(tr.startup_line(time.perf_counter() - t0, chunk_count(rag)))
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


def chunk_count(rag: RAG) -> int | None:
    """For the startup line; an unreadable store is /health's job, not a load failure."""
    try:
        return rag.store.count()
    except Exception:
        return None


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
    """The answer and the message sorter share one daily token budget (off when LLM_DAILY_TOKEN_BUDGET is blank):
    each call reserves before and corrects after."""
    budget = make_budget(store.client)
    sorter = Sorter(BudgetedGenerate(budget, sort_client, output_reserve=config.SMALL_TALK_MAX_TOKENS))
    return RAG(store=store, generate=BudgetedGenerate(budget), sorter=sorter)


def start_loading(state: Models) -> threading.Thread:
    """Loads in a thread so uvicorn serves /health ("loading") meanwhile. build_rag is looked up at call time, so
    tests can swap it for a fake."""
    thread = threading.Thread(target=state.load, args=(build_rag,), name="load-models", daemon=True)
    thread.start()
    return thread


def is_local(base_url: str) -> bool:
    return (urlparse(base_url).hostname or "") in LOCAL_HOSTS


def warn_prompt_version() -> bool:
    """One WARNING when a hosted LLM runs on the code default prompt (v1, tuned for llama3.2:3b) because
    LLM_PROMPT_VERSION is unset. Names the setting only, never the URL or a key. True if it warned."""
    if os.getenv("LLM_PROMPT_VERSION") or is_local(config.LLM_BASE_URL):
        return False
    log.warning("LLM_PROMPT_VERSION is not set for a hosted LLM (%s): using the code default %s; "
                "set it explicitly (v9 for gpt-oss-120b)", config.LLM_MODEL, config.LLM_PROMPT_VERSION)
    return True


def missing_on_railway() -> list[str]:
    """Names of config.REQUIRED_ON_RAILWAY that are blank or missing, read from the environment (config fills in
    defaults, e.g. LLM_PROMPT_VERSION=v1). Off Railway → always empty."""
    if not config.on_railway():
        return []
    return [name for name in config.REQUIRED_ON_RAILWAY if not (os.getenv(name) or "").strip()]


def refuse_unsafe_start(exit: Callable[[int], None] = os._exit) -> bool:
    """On Railway, one ERROR naming the missing settings (never a value) and exit 1: without them /ask would be
    open, unbudgeted or on the wrong prompt. Railway restarts a few times, then stops. True if it refused."""
    missing = missing_on_railway()
    if not missing:
        return False
    log.error("refusing to start on Railway: required setting(s) blank or missing: %s", ", ".join(missing))
    exit(1)
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    refuse_unsafe_start()
    warn_prompt_version()
    start_loading(models)
    yield


def build_app(cors_origins: list[str] | None = None, docs: bool = False) -> FastAPI:
    """No origins → no CORS middleware, so browsers on other sites can't call the API. docs=False (production)
    serves no /docs, /redoc or /openapi.json: they would list every endpoint and field to anyone."""
    urls = {} if docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="ScienceFit", lifespan=lifespan, **urls)
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=[SECRET_HEADER, "Content-Type"], allow_credentials=False)
    return app


app = build_app(config.CORS_ORIGINS, docs=config.API_DOCS)


def trace_of(request: Request) -> tr.AskTrace:
    """The /ask trace the middleware started; a fresh, unwritten one if there is none."""
    trace = getattr(request.state, "ask_trace", None)
    if trace is None:
        trace = request.state.ask_trace = tr.AskTrace()
    return trace


def finish_trace(trace: tr.AskTrace, status: int) -> None:
    """Outcome for replies no handler named (401, FastAPI's 422, models not ready), then the one line."""
    trace.status = status
    if trace.outcome is None:
        trace.outcome = STATUS_OUTCOME.get(status, f"http_{status}")
    try:
        tr.emit(tr.ask_line(trace))
    except Exception as e:  # the reply must not fail because its trace did
        log.error("ask_trace not written: %s", type(e).__name__)


@app.middleware("http")
async def trace_ask(request: Request, call_next):
    """One ask_trace line per POST /ask, whatever happens; X-Request-ID on the reply matches the trace."""
    if request.url.path != "/ask" or request.method != "POST":
        return await call_next(request)
    trace = trace_of(request)
    try:
        response = await call_next(request)
    except Exception:
        trace.fail("internal_error", "unhandled")
        finish_trace(trace, 500)
        raise
    finish_trace(trace, response.status_code)
    response.headers[REQUEST_ID_HEADER] = trace.request_id
    return response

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


def has_valid_secret(given: str | None) -> bool:
    """True only when API_SHARED_SECRET is set and `given` matches it (constant-time). Blank secret → never."""
    expected = config.API_SHARED_SECRET
    return bool(expected) and hmac.compare_digest((given or "").encode(), expected.encode())


def require_secret(x_api_secret: str | None = Header(None)) -> None:
    """Read at request time, so a blank API_SHARED_SECRET leaves /ask open. One reply for missing and wrong."""
    if config.API_SHARED_SECRET and not has_valid_secret(x_api_secret):
        raise HTTPException(status_code=401, detail="unauthorized")


class Chunk(BaseModel):
    index: int
    section: str
    secondhand: bool


class Source(BaseModel):
    """Fields left out of the payload stay out of the reply (exclude_unset), as before the model existed."""
    paper_id: str
    title: str | None = None
    first_author: str | None = None
    year: int | None = None
    journal: str | None = None
    doi: str | None = None
    design: str | None = None
    curated: bool | None = None
    text_source: str | None = None
    cited: bool
    relevance: float
    chunks: list[Chunk]
    evidence: str
    secondhand_passage: bool


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[Source]
    unverified_citations: list[str]
    no_citations: bool
    reply_type: str = "answer"  # answer, small_talk, no_evidence, off_topic or unsafe (docs/api.md)


class Query(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(config.TOP_K, ge=1, le=10)
    # Small-talk replies in a row before this message, counted by the page (no conversation text is sent).
    small_talk_turns: int = 0

    @field_validator("small_talk_turns", mode="before")
    @classmethod
    def clamped(cls, value) -> int:
        return clamp_turns(value)


TOO_LONG = f"Questions are limited to {config.MAX_QUESTION_CHARS:,} characters."


class QuestionTooLong(Exception):
    pass


def checked_query(request: Request, q: Query) -> Query:
    """Declared before get_rag in ask(), so an over-long question gets its 422 before the wait for the models, any
    search or any LLM call. The trace keeps the question, cut to the cap."""
    trace = trace_of(request)
    trace.question, trace.top_k = q.question[:config.MAX_QUESTION_CHARS], q.top_k
    if len(q.question) > config.MAX_QUESTION_CHARS:
        raise QuestionTooLong()
    return q


class Busy(Exception):
    pass


class AnswerSlots:
    """At most `size` answers at once; take() never waits. size 0 or None = no cap. A semaphore, not a lock: FastAPI
    may release from another thread."""

    def __init__(self, size: int | None):
        self.size = size or 0
        self._free = threading.BoundedSemaphore(self.size) if self.size else None

    def take(self) -> bool:
        return self._free is None or self._free.acquire(blocking=False)

    def give_back(self) -> None:
        if self._free is not None:
            self._free.release()


slots = AnswerSlots(config.MAX_CONCURRENT_ANSWERS)


def held_slot(q: Query = Depends(checked_query)) -> Iterator[Query]:
    """One of MAX_CONCURRENT_ANSWERS slots for the whole answer, or 503 busy at once: after the secret and length
    check, before the rate limit (a busy reply isn't counted), the model wait, search or the LLM."""
    if not slots.take():
        raise Busy()
    try:
        yield q
    finally:
        slots.give_back()


limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE, config.RATE_LIMIT_PER_DAY)


def rate_limit_key(request: Request) -> str:
    """The web page's X-ScienceFit-Client-IP when the request carries a valid shared secret (only the page's server
    route has it); otherwise X-Forwarded-For if trusted, else the socket peer (src/ratelimit.py)."""
    if has_valid_secret(request.headers.get(SECRET_HEADER)):
        sent = valid_ip(request.headers.get(CLIENT_IP_HEADER) or "")
        if sent:
            return sent
    peer = request.client.host if request.client else None
    return client_ip(request.headers.get("x-forwarded-for"), peer, config.TRUST_FORWARDED_FOR)


def limited_query(request: Request, q: Query = Depends(held_slot)) -> Query:
    """Per-client rate limit, after the secret, the length check and the slot, before the model wait, search or the
    LLM. The IP is used for the count only: never logged, never stored on disk (src/ratelimit.py)."""
    limiter.check(rate_limit_key(request))
    return q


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
def health(store: VectorStore = Depends(get_store), state: Models = Depends(get_models),
           x_api_secret: str | None = Header(None)) -> JSONResponse:
    """200 only when the models are loaded and the index can answer; 503 while loading, after a failed load, or on
    an empty or unreachable store, so host checks see it. Public body: {"status"} only; the details (collection,
    models, prompt version, errors) need a valid X-API-Secret."""
    body = store_health(store)
    apply_models(body, state)
    public = body if has_valid_secret(x_api_secret) else {"status": body["status"]}
    return JSONResponse(public, status_code=200 if body["status"] == "ok" else 503)


def error_reply(status: int, detail: str, code: str) -> JSONResponse:
    return JSONResponse({"detail": detail, "code": code}, status_code=status)


def daily_limit() -> JSONResponse:
    """The reply when the day's token budget or the provider's daily quota is spent (docs/api.md)."""
    return error_reply(429, DAILY_LIMIT_TEXT, "daily_limit")


# Safe replies for /ask failures: fixed text only, never the exception's message (provider text, URLs).
LLM_FAILED = (502, "The language model is unavailable. Try again shortly.", "llm_error")
STORE_FAILED = (503, "The paper index is unavailable. Try again shortly.", "store_error")
INTERNAL = (500, "Something went wrong.", "internal_error")


def failure(e: Exception, trace: tr.AskTrace) -> JSONResponse:
    """LLMError → 502, StoreError → 503, anything else → 500; logged here with the message redacted. The trace gets
    the code and the exception type, never its message."""
    if isinstance(e, LLMError):
        status, detail, code = LLM_FAILED
    elif isinstance(e, StoreError):
        status, detail, code = STORE_FAILED
    else:
        status, detail, code = INTERNAL
    log.error("/ask failed (%s): %s", status, URL.sub("<url>", safe_error(e)))
    trace.fail(code, type(e).__name__)
    return error_reply(status, detail, code)


@app.exception_handler(QuestionTooLong)
def question_too_long(request: Request, exc: QuestionTooLong) -> JSONResponse:
    trace_of(request).fail("question_too_long")
    return error_reply(422, TOO_LONG, "question_too_long")


@app.exception_handler(Busy)
def busy(request: Request, exc: Busy) -> JSONResponse:
    trace_of(request).fail("busy")
    log.warning("busy: %s answers already running", slots.size)
    return error_reply(503, BUSY_TEXT, "busy")


@app.exception_handler(RateLimited)
def rate_limited(request: Request, exc: RateLimited) -> JSONResponse:
    """Logs which limit was hit, never the client."""
    trace_of(request).fail("rate_limited", exc.limit)
    log.warning("rate limited: per %s", exc.limit)
    body = {"detail": exc.text, "code": "rate_limited", "limit": exc.limit}
    return JSONResponse(body, status_code=429, headers={"Retry-After": str(exc.retry_after)})


def describe(trace: tr.AskTrace, rag: RAG) -> None:
    """Collection and prompt hash for the trace; tolerant of a RAG stand-in without a store or prompt."""
    prompt = getattr(rag, "prompt", None)
    trace.collection = getattr(getattr(rag, "store", None), "name", None)
    trace.prompt_hash = tr.sha(prompt.system) if prompt is not None else None


@app.post("/ask", dependencies=[Depends(require_secret)], response_model=AskResponse,
          response_model_exclude_unset=True)
def ask(request: Request, q: Query = Depends(limited_query), rag: RAG = Depends(get_rag)) -> dict | JSONResponse:
    trace = trace_of(request)
    describe(trace, rag)
    try:
        res = rag.ask(q.question, top_k=q.top_k, record=trace.record, small_talk_turns=q.small_talk_turns)
    except (DailyLimitReached, LLMQuotaError) as e:
        log.warning("daily limit: %s", type(e).__name__)
        trace.fail("daily_limit", type(e).__name__)
        return daily_limit()
    except Exception as e:  # every failure gets a safe body; see failure()
        return failure(e, trace)
    trace.outcome = outcome_of(res, trace.record.refused)
    trace.answer = res["answer"]
    return res


def outcome_of(res: dict, stage: str | None) -> str:
    """answered, small_talk or refused:<reason> (no_evidence, off_topic, unsafe, claims_unsupported)."""
    if res["refused"]:
        return f"refused:{REFUSAL_REASON.get(stage, stage)}"
    return "small_talk" if res.get("reply_type") == "small_talk" else "answered"
