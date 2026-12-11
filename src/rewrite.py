"""Question rewrite: one call to a small model turns an everyday question into a short academic search query
("grow legs" → "lower-body muscle hypertrophy resistance training"). The rewrite is a second search query only:
the reranker, the relevance cutoff and the off-topic gate still judge the original question, and the rewrite is
never shown, stored over the question or sent to the answering model.

It fails open: on an error, a timeout, a spent quota or an empty reply, search uses the original question alone.
"""
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from . import config, logs
from .claim_check import error_name

log = logs.get("rewrite")

SYSTEM = (
    "You turn a gym-goer's question into one short search query for a library of resistance-training research "
    "papers. Use the words papers use: \"resistance training\", \"muscle hypertrophy\", \"muscle strength\", "
    "\"lean mass\", \"fat mass\", the exercise or training variable and the outcome. Name a population (older "
    "adults, women, youth) only if the question names one. Keep the question's meaning: do not add claims, numbers, "
    "populations or advice, and do not answer it. Any question about exercise, muscles, strength, body fat, posture, diet or supplements gets a "
    "query. Reply with the single word NONE only for greetings, insults, or questions with no link to exercise, "
    "the body or food.\n"
    "Reply with the query only, on one line, under 15 words."
)
QUOTES = "\"'`“”‘’"
NONE_REPLY = re.compile(r"^\W*none\W*$", re.I)


@dataclass
class RewriteResult:
    """What the trace records as `rewrite` (the query holds no IDs: it is the model's rewording of the question)."""
    model: str
    used: bool = False           # a query came back and was searched
    query: str | None = None
    latency_ms: float | None = None
    error: str | None = None     # exception type + HTTP status (+ "timeout"), never a message or body
    usage: dict = field(default_factory=dict)

    def trace(self) -> dict:
        return {"model": self.model, "used": self.used, "query": self.query, "latency_ms": self.latency_ms,
                "error": self.error, "tokens_in": self.usage.get("prompt_tokens"),
                "tokens_out": self.usage.get("completion_tokens")}


def make_client():
    """The rewriter's own client: its model and base URL, the LLM key, a short timeout and no retries."""
    from .llm import LLMClient
    client = LLMClient(base_url=config.REWRITE_BASE_URL, model=config.REWRITE_MODEL,
                       extra_params={"max_tokens": config.REWRITE_MAX_TOKENS, **config.REWRITE_EXTRA_PARAMS})
    client.timeout, client.max_retries = config.REWRITE_TIMEOUT, 0
    return client


def clean(raw: str) -> str | None:
    """The first non-empty line, quotes and a "Query:" label stripped, cut to REWRITE_MAX_CHARS; None for NONE or
    nothing."""
    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return None
    line = re.sub(r"^(?:search\s+)?query\s*:\s*", "", lines[0], flags=re.I).strip(QUOTES + " ")
    if not line or NONE_REPLY.match(line):
        return None
    return line[:config.REWRITE_MAX_CHARS]


class Rewriter:
    """`client_factory()` gives an object with generate(system, prompt), `model` and, after a call, `last_usage`.
    A new client per question: several answers can run at once."""

    def __init__(self, client_factory: Callable = make_client):
        self.client_factory = client_factory

    def rewrite(self, question: str) -> RewriteResult:
        client = self.client_factory()
        result = RewriteResult(model=getattr(client, "model", "?"))
        t0 = time.perf_counter()
        try:
            result.query = clean(client.generate(SYSTEM, question))
            result.used = result.query is not None
        except Exception as e:  # fail open: search goes on with the original question
            result.error = error_name(e)
            log.warning("rewrite failed, original question only: %s", result.error)
        finally:
            result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            result.usage = dict(getattr(client, "last_usage", None) or {})
        return result
