"""LLM scope check: the configured LLM (gpt-oss-120b, via .env) labels a curate candidate in/out against
config.CURATE_SCOPE. The prompt and parser are the ones evals/gate_label.py validated (that script imports them
from here).

One fresh-context call per paper. Labels are cached by OpenAlex ID in config.LLM_CHECK_CACHE (gitignored), saved
after every call, so a rerun never pays twice and a stop on the daily limit loses nothing. Tokens are counted per
day; checking stops at DAILY_BUDGET or on the provider's daily limit, and resumes on the next run.
"""
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

from . import config
from .llm import LLMClient, LLMError, LLMQuotaError
from .redact import redact

DAILY_BUDGET = 190_000  # Groq free tier is 200K/day; leaves room for the day's other calls
SCOPE_VERSION = 2
MAX_CHARS = 1000  # abstract cut: keeps the budget; design and population are stated early
POPULATIONS = {"youth", "adult", "older", "mixed", "clinical"}
EXTRA = {"reasoning_effort": "low", "max_completion_tokens": 700}

SYSTEM = (
    "Screen a paper for a resistance-training library. SCOPE: " + config.CURATE_SCOPE + "\n"
    "Reviews/meta-analyses of in-scope studies are in. 'Clinical trial' or 'clinical relevance' alone is not a "
    "clinical population; healthy people with obesity, sarcopenia or frailty are not patients. No abstract: use "
    "the title. Bodyweight, band, kettlebell and suspension training count as resistance training. Nutrition or "
    "supplement studies in healthy people are in if they measure muscle mass, lean mass, strength or muscle protein "
    "synthesis, even without training; diet trials measuring only fat or body weight are out. "
    'JSON only: {"label":"in|out","population":"youth|adult|older|mixed|clinical","reason":"<=15 words"}'
)


def parse(answer: str) -> dict:
    m = re.search(r"\{.*\}", answer, re.S)
    data = json.loads(m.group(0)) if m else {}
    label, population = str(data.get("label", "")).lower(), str(data.get("population", "")).lower()
    if label not in {"in", "out"} or population not in POPULATIONS:
        raise ValueError("unparseable label")
    return {"label": label, "population": population, "reason": str(data.get("reason", ""))[:200]}


def ask(client: LLMClient, row: dict, labels: dict) -> dict | None:
    """`row`: {"title", "text"}, where text is the lowercased title + abstract (as Paper.text and the gate audit)."""
    abstract = row["text"][len(row["title"]):].strip()[:MAX_CHARS] or "(no abstract)"
    prompt = f"TITLE: {row['title']}\nABSTRACT: {abstract}"
    for _ in range(2):  # one retry for an unparseable reply
        try:
            return parse(client.generate(SYSTEM, prompt))
        except ValueError:
            continue
        finally:
            spent = int(client.last_usage.get("total_tokens") or 0)
            labels["tokens_used"] = labels.get("tokens_used", 0) + spent
            day = labels.setdefault("tokens_by_day", {})
            day[str(date.today())] = day.get(str(date.today()), 0) + spent
    return None


def ask_patiently(client: LLMClient, row: dict, labels: dict, waits: int = 10, sleep=time.sleep) -> dict | None:
    """A per-minute 429 can ask for a longer wait than LLMClient retries; wait it out. The daily limit: give up."""
    for attempt in range(waits + 1):
        try:
            return ask(client, row, labels)
        except LLMError as e:
            if e.status != 429 or isinstance(e, LLMQuotaError) or attempt == waits:
                raise
            sleep(30)


def over_budget(labels: dict, budget: int = DAILY_BUDGET) -> bool:
    if labels.get("tokens_by_day", {}).get(str(date.today()), 0) >= budget:
        print(f"Today's budget of {budget} tokens reached; run again tomorrow to resume.")
        return True
    return False


class ScopeChecker:
    """check(paper) → "in", "out", "unparseable", or None when not labelled (cache-only, or the day's budget or the
    provider's daily limit was reached). Sets paper.llm_label / llm_population / llm_reason when labelled.
    `live=False` reads the cache only: no LLM calls (dry runs)."""

    def __init__(self, client: LLMClient | None = None, cache_path: Path = config.LLM_CHECK_CACHE, live: bool = True,
                 budget: int = DAILY_BUDGET, sleep=time.sleep):
        self.cache_path, self.live, self.budget, self.sleep = cache_path, live, budget, sleep
        self._client = client
        self.cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
        self.cache.setdefault("items", {})
        self.cache.setdefault("tokens_used", 0)
        self.cache.setdefault("tokens_by_day", {})
        self.stopped: str | None = None  # why labelling stopped this run
        self.stats = {"cache_hits": 0, "labelled": 0, "unparseable": 0, "tokens": 0, "not_labelled": 0}

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = LLMClient(extra_params=EXTRA)
        return self._client

    def __call__(self, p) -> str | None:
        if hit := self.cache["items"].get(p.openalex_id):
            self.stats["cache_hits"] += 1
            self._apply(p, hit)
            return hit["label"]
        if not self.live or self.stopped:
            self.stats["not_labelled"] += 1
            return None
        if over_budget(self.cache, self.budget):
            self.stopped = f"daily budget of {self.budget} tokens reached"
            self.stats["not_labelled"] += 1
            return None
        before = self.cache["tokens_used"]
        try:
            result = ask_patiently(self.client, {"title": p.title, "text": p.text}, self.cache, sleep=self.sleep)
        except LLMError as e:
            if "HTTP 429" not in str(e):
                raise
            self.stopped = "the provider's rate limit (HTTP 429)"
            print(f"LLM check paused: {redact(e)[:200]}. Run curate again to resume.", file=sys.stderr)
            self.stats["not_labelled"] += 1
            return None
        finally:
            self.stats["tokens"] += self.cache["tokens_used"] - before
            self._save()
        if result is None:
            self.stats["unparseable"] += 1  # not cached: a rerun asks again
            return "unparseable"
        self.cache["items"][p.openalex_id] = {**result, "title": p.title, "model": self.client.model,
                                              "scope_version": SCOPE_VERSION, "date": str(date.today())}
        self.stats["labelled"] += 1
        self._save()
        self._apply(p, result)
        return result["label"]

    @staticmethod
    def _apply(p, item: dict) -> None:
        p.llm_label, p.llm_population, p.llm_reason = item["label"], item["population"], item["reason"]

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False))
        tmp.replace(self.cache_path)

    def tokens_today(self) -> int:
        return self.cache["tokens_by_day"].get(str(date.today()), 0)
