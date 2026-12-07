"""Daily LLM token budget (config.LLM_DAILY_TOKEN_BUDGET): the API checks it before each LLM call and adds the
provider's reported usage (input + output tokens) after. One point per UTC day in the Qdrant collection
config.USAGE_COLLECTION (created on first use; no vectors). It is not an index: ingest, alias switches and migrate
never touch it.

Fail open: if the counter can't be read or written, the error is logged (no URL or key) and the question is
answered; the provider's own daily limit (LLMQuotaError) still stops spending.
"""
import logging
import threading
from datetime import datetime, timezone
from typing import Callable

from . import config
from .llm import LLMClient
from .redact import redact
from .store import URL

DAILY_LIMIT_TEXT = "Daily limit reached. Try again tomorrow."
log = logging.getLogger("uvicorn.error")


class DailyLimitReached(Exception):
    """The day's token budget is spent: no LLM call was made."""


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


def _log_failure(what: str, e: Exception) -> None:
    """Exception type and redacted message only: Qdrant client errors can hold the request URL."""
    detail = URL.sub("<url>", redact(e, config.QDRANT_API_KEY))[:200]
    log.error("usage counter: %s failed (%s: %s); answering anyway", what, type(e).__name__, detail)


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

    def used(self) -> int:
        """Tokens used today (0 for a new day)."""
        with self.lock:
            self._ensure()
            return self._read(self.today())

    def allows(self) -> bool:
        """True while today's usage is under the limit, or when the counter can't be read (fail open)."""
        try:
            return self.used() < self.limit
        except Exception as e:
            _log_failure("reading", e)
            return True

    def add(self, tokens: int) -> None:
        """Add a call's tokens to today's total. A write error is logged, never raised."""
        if tokens <= 0:
            return
        from qdrant_client import models
        try:
            with self.lock:
                self._ensure()
                day = self.today()
                total = self._read(day) + tokens
                self.client.upsert(self.collection, wait=True, points=[
                    models.PointStruct(id=day_id(day), vector={}, payload={"day": day, "tokens": total})])
        except Exception as e:
            _log_failure("writing", e)


class BudgetedGenerate:
    """The RAG's generate(system, prompt): checks the budget, calls the LLM, adds the reported usage. With no budget
    it just calls the LLM."""

    def __init__(self, budget: DailyBudget | None, client_factory: Callable[[], LLMClient] = LLMClient):
        self.budget, self.client_factory = budget, client_factory

    def __call__(self, system: str, prompt: str) -> str:
        if self.budget is not None and not self.budget.allows():
            raise DailyLimitReached()
        client = self.client_factory()
        try:
            return client.generate(system, prompt)
        finally:
            if self.budget is not None:
                self.budget.add(usage_tokens(client.last_usage))


def make_generate(client) -> BudgetedGenerate:
    """`client` is the store's Qdrant client. LLM_DAILY_TOKEN_BUDGET blank → no budget."""
    limit = config.LLM_DAILY_TOKEN_BUDGET
    return BudgetedGenerate(DailyBudget(client, limit) if limit else None)
