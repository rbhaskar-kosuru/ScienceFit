"""Daily LLM token budget (config.LLM_DAILY_TOKEN_BUDGET), counted per UTC day in the Qdrant collection
config.USAGE_COLLECTION (one point per day, created on first use; no vectors). It is not an index: ingest, alias
switches and migrate never touch it.

Exact within one process: before each LLM call the API reserves an upper bound (a prompt-size estimate plus the
output cap) and refuses if it doesn't fit; after the call it corrects the count to the provider's reported usage, which
releases the unused part (all of it when the call failed). Reserve and correct each hold a lock from read to write, so
concurrent requests can't all pass before any is counted.

Fail closed: if the counter can't be read or written when reserving, the question is refused (StoreError → 503
store_error), never answered unmetered. A failed correction after an answer only logs: the reservation, an upper
bound, stays counted.
"""
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from . import config, logs
from .llm import LLMClient
from .store import StoreError

DAILY_LIMIT_TEXT = "Daily limit reached. Try again tomorrow."
CHARS_PER_TOKEN = 3  # conservative: English runs ~4 characters per token, so the estimate is high, not low
DEFAULT_OUTPUT_RESERVE = 4096  # reserved for the answer when LLM_MAX_TOKENS is blank (no output cap sent)
log = logs.get("budget")


class DailyLimitReached(Exception):
    """The day's token budget can't cover this call: no LLM call was made."""


@dataclass(frozen=True)
class Reservation:
    """Tokens held for one call, on the UTC day they were reserved (a call across midnight corrects that day)."""
    day: str
    tokens: int


def utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def day_id(day: str) -> int:
    """Point ID for a day: 2026-12-06 → 20261206 (Qdrant IDs are integers or UUIDs)."""
    return int(day.replace("-", ""))


def usage_tokens(usage: dict) -> int:
    """Tokens a call used: total_tokens, else prompt + completion; 0 if the provider reported none."""
    total = usage.get("total_tokens")
    if isinstance(total, int):
        return total
    parts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
    return sum(p for p in parts if isinstance(p, int))


def estimate_tokens(system: str, prompt: str, output: int | None = None) -> int:
    """Upper bound for one call: the prompt at CHARS_PER_TOKEN plus the output cap (`output`, else the answer's)."""
    output = output or config.LLM_MAX_TOKENS or DEFAULT_OUTPUT_RESERVE
    return math.ceil((len(system) + len(prompt)) / CHARS_PER_TOKEN) + output


def _safe_detail(e: Exception) -> str:
    """Exception type + HTTP status (or "timeout") only: a Qdrant reply's body or the request URL never."""
    status = getattr(e, "status_code", None)
    if status is not None:
        return f"{type(e).__name__}: HTTP {status}"
    return f"{type(e).__name__}: timeout" if "timeout" in type(e).__name__.lower() else type(e).__name__


class DailyBudget:
    """Tokens used per UTC day, kept in Qdrant. `lock` covers read → update → write within this process."""

    def __init__(self, client, limit: int, collection: str = config.USAGE_COLLECTION,
                 today: Callable[[], str] = utc_today):
        self.client, self.limit, self.collection, self.today = client, limit, collection, today
        self.lock = threading.Lock()

    def _ensure(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config={})

    def _read(self, day: str) -> int:
        points = self.client.retrieve(self.collection, [day_id(day)], with_payload=True)
        return int(points[0].payload.get("tokens", 0)) if points else 0

    def _write(self, day: str, total: int) -> None:
        from qdrant_client import models
        self.client.upsert(self.collection, wait=True, points=[
            models.PointStruct(id=day_id(day), vector={}, payload={"day": day, "tokens": total})])

    def used(self) -> int:
        """Tokens counted today (0 for a new day), reservations included."""
        with self.lock:
            self._ensure()
            return self._read(self.today())

    def reserve(self, tokens: int) -> Reservation:
        """Counts `tokens` now. DailyLimitReached if they don't fit in what is left today; StoreError (fail closed) if
        the counter can't be read or written."""
        try:
            with self.lock:
                self._ensure()
                day = self.today()
                used = self._read(day)
                if used + tokens > self.limit:
                    raise DailyLimitReached()
                self._write(day, used + tokens)
        except DailyLimitReached:
            raise
        except Exception as e:
            log.error("usage counter: reserving failed (%s); refusing", _safe_detail(e))
            raise StoreError("usage counter: reserving failed") from None
        return Reservation(day, tokens)

    def correct(self, reservation: Reservation, actual: int) -> None:
        """Replaces the reservation with the real usage (0 releases it all). A write error is logged, never raised:
        the reservation, an upper bound, stays counted."""
        if actual == reservation.tokens:
            return
        try:
            with self.lock:
                total = self._read(reservation.day) - reservation.tokens + actual
                self._write(reservation.day, max(0, total))
        except Exception as e:
            log.error("usage counter: correcting failed (%s); the reservation stays counted", _safe_detail(e))


class BudgetedGenerate:
    """The RAG's generate(system, prompt): reserves, calls the LLM, corrects to the reported usage (on success or
    failure). With no budget it just calls the LLM. `usage` is the provider's token report for this thread's last
    call ({} if none): up to MAX_CONCURRENT_ANSWERS calls share one instance, each in its own request thread."""

    def __init__(self, budget: DailyBudget | None, client_factory: Callable[[], LLMClient] = LLMClient,
                 output_reserve: int | None = None):
        """`output_reserve`: the output cap this client sends (the sorter's), else the answer's."""
        self.budget, self.client_factory, self.output_reserve = budget, client_factory, output_reserve
        self._local = threading.local()

    @property
    def usage(self) -> dict:
        return getattr(self._local, "usage", {})

    def __call__(self, system: str, prompt: str) -> str:
        self._local.usage = {}
        client = self.client_factory()
        reservation = self.budget.reserve(estimate_tokens(system, prompt, self.output_reserve)) if self.budget else None
        try:
            return client.generate(system, prompt)
        finally:
            self._local.usage = client.last_usage
            if reservation is not None:
                self.budget.correct(reservation, usage_tokens(client.last_usage))


def make_budget(client) -> DailyBudget | None:
    """`client` is the store's Qdrant client. LLM_DAILY_TOKEN_BUDGET blank → no budget. One per process: the answer
    and the message sorter share it (and its lock)."""
    limit = config.LLM_DAILY_TOKEN_BUDGET
    return DailyBudget(client, limit) if limit else None


def make_generate(client) -> BudgetedGenerate:
    return BudgetedGenerate(make_budget(client))
