"""LLM tiebreaker for study design, only for papers the design audit flags (sources disagree). Off by default
(config.DESIGN_LLM_TIEBREAK).

One call per flagged paper: title + abstract + a short methods excerpt to the configured LLM, which answers JSON
{design, reason} with one of design.ALLOWED. Answers are cached in config.DESIGN_LLM_CACHE (data/, gitignored) by
paper id + prompt hash, invalid ones too, so a rerun never pays twice. An invalid answer (not JSON, unknown label)
keeps the rule's label. On the provider's daily limit, the tiebreaker stops for the run and the rule labels stand.
"""
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import config
from .design import ALLOWED
from .llm import LLMClient, LLMError
from .redact import redact

PROMPT_VERSION = 2
MAX_ABSTRACT = 1500
MAX_METHODS = 1200
EXTRA = {"reasoning_effort": "low", "max_completion_tokens": 600}
SYSTEM = (
    "Classify the study design of one sports-science paper from its title, abstract and a methods excerpt. "
    "Labels: meta_analysis (statistically pools effect sizes across studies), systematic_review (systematic search, "
    "no pooled meta-analysis; includes umbrella reviews), scoping_review (maps a field's evidence, no appraisal or "
    "pooling), rct (randomized trial, also within-subject), "
    "position_stand (position stand, consensus statement or guideline), narrative_review (review without a "
    "systematic search), cohort, observational, other. Judge what THIS paper did, not the studies it cites. "
    'JSON only: {"design":"<label>","reason":"<=20 words"}'
)


@dataclass
class Query:
    paper_id: str
    title: str
    abstract: str
    methods: str

    def prompt(self) -> str:
        return (f"TITLE: {self.title}\nABSTRACT: {self.abstract[:MAX_ABSTRACT] or '(none)'}\n"
                f"METHODS EXCERPT: {self.methods[:MAX_METHODS] or '(none)'}")

    def key(self) -> str:
        digest = hashlib.sha256(f"{PROMPT_VERSION}\n{SYSTEM}\n{self.prompt()}".encode()).hexdigest()[:16]
        return f"{self.paper_id}#{digest}"


def parse(answer: str) -> dict | None:
    """{"design", "reason"}, or None when the answer is not JSON or names a label outside design.ALLOWED."""
    m = re.search(r"\{.*\}", answer or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except ValueError:
        return None
    design = str(data.get("design", "")).strip().lower() if isinstance(data, dict) else ""
    if design not in ALLOWED:
        return None
    return {"design": design, "reason": str(data.get("reason", ""))[:200]}


class Tiebreaker:
    """tb(query) → {"design", "reason"} or None (invalid answer, cache-only miss, or stopped). Counts in `stats`."""

    def __init__(self, client: LLMClient | None = None, cache_path: Path = config.DESIGN_LLM_CACHE,
                 live: bool = True, max_calls: int | None = None):
        self.cache_path, self.live, self.max_calls = cache_path, live, max_calls
        self._client = client
        self.cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
        self.cache.setdefault("items", {})
        self.stopped: str | None = None
        self.stats = {"calls": 0, "cache_hits": 0, "invalid": 0, "tokens": 0, "skipped": 0}

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = LLMClient(extra_params=EXTRA)
        return self._client

    def __call__(self, query: Query) -> dict | None:
        key = query.key()
        if key in self.cache["items"]:
            self.stats["cache_hits"] += 1
            return self.cache["items"][key]["result"]
        if not self._may_call():
            self.stats["skipped"] += 1
            return None
        answer = self._ask(query)
        if answer is None:
            return None
        result = parse(answer)
        self.stats["invalid"] += result is None
        self.cache["items"][key] = {"paper_id": query.paper_id, "result": result, "model": self.client.model,
                                    "prompt_version": PROMPT_VERSION, "date": str(date.today()),
                                    "tokens": int(self.client.last_usage.get("total_tokens") or 0)}
        self._save()
        return result

    def _may_call(self) -> bool:
        if not self.live or self.stopped:
            return False
        if self.max_calls is not None and self.stats["calls"] >= self.max_calls:
            self.stopped = f"call cap of {self.max_calls} reached"
            return False
        return True

    def _ask(self, query: Query) -> str | None:
        self.stats["calls"] += 1
        try:
            answer = self.client.generate(SYSTEM, query.prompt())
        except LLMError as e:
            if "HTTP 429" not in str(e):
                raise
            self.stopped = "the provider's rate limit (HTTP 429)"
            print(f"Design tiebreaker stopped: {redact(e)[:200]}. Rule labels kept.", file=sys.stderr)
            return None
        self.stats["tokens"] += int(self.client.last_usage.get("total_tokens") or 0)
        return answer

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False))
        tmp.replace(self.cache_path)
