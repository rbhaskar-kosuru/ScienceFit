"""One trace per question: what was asked, which settings answered it, every chunk's scores, the answer, the
validator result, tokens and stage latencies. Two writers share the chunk schema (v2):

- the answer eval (src/eval_answers.py): `Trace`, written to evals/runs/ (gitignored);
- the API: `AskTrace`, one `ask_trace {json}` line on stdout per /ask, whatever the outcome (src/api.py), and one
  `startup_trace {json}` line after the models load. Railway keeps stdout 7 days; never copy a line into the repo.

Never stored: an IP, a request header (X-ScienceFit-Client-IP, user agent, cookies), the rate-limit key, the shared
secret, an API key, the LLM base URL or any host. The API trace holds the question and chunk texts: a line over
config.TRACE_MAX_CHARS has its chunk texts cut first (scores and IDs kept) and "truncated": true.
"""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from . import config

SCHEMA_VERSION = 2  # v2: chunk `collection`; the API's AskTrace
ASK_PREFIX = "ask_trace "
STARTUP_PREFIX = "startup_trace "
SHRINK_STEPS = (2000, 500, 100, 20, 0)  # chunk text lengths tried, in order, for an over-long line
KNOB_NAMES = ("MIN_RERANK_SCORE", "MAX_CHUNKS_PER_PAPER", "MIN_SEARCH_SCORE", "MIN_FALLBACK_RERANK", "SEARCH_MODE",
              "TOP_K", "REWRITE_ENABLED")
SCORE_FIELD = {"dense": "dense", "bm25": "bm25", "hybrid": "fused"}  # which score search_score is, per mode


@dataclass
class ChunkTrace:
    paper_id: str
    chunk_index: int
    section: str
    content_hash: str
    dense: float | None = None
    bm25: float | None = None
    fused: float | None = None
    rerank: float | None = None        # 0-1 relevance (sigmoid of the cross-encoder logit), the threshold's scale
    rerank_logit: float | None = None
    sent_to_llm: bool = False
    cited: bool = False                # the validator is paper-level: a sent chunk whose paper the answer cites
    text: str | None = None
    collection: str | None = None


@dataclass
class EvalFields:
    """Eval-only: the API log leaves these out."""
    bucket: str | None = None
    gold_ids: list[str] = field(default_factory=list)
    human_label: str | None = None
    labeled_by: str | None = None
    labeled_at: str | None = None


@dataclass
class Trace:
    question_id: str | None
    question: str
    collection: str | None
    model: str
    prompt_version: str
    prompt_hash: str
    chunks: list[ChunkTrace] = field(default_factory=list)
    refused: bool = False
    refusal_stage: str | None = None   # "off_topic", "no_relevant" or None
    answer: str | None = None
    validator: dict | None = None      # {"cited": [...], "unverified": [...], "no_citations": bool}
    tokens_in: int | None = None
    tokens_out: int | None = None
    cached: bool | None = None         # True: the answer came from the eval cache (no tokens spent this run)
    latency_ms: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    timestamp: str = field(default_factory=lambda: now())
    commit: str | None = field(default_factory=lambda: commit_sha())
    knobs: dict = field(default_factory=lambda: knob_snapshot())
    eval: EvalFields | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def commit_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def knob_snapshot() -> dict:
    return {name: getattr(config, name) for name in KNOB_NAMES}


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def chunk_trace(hit: dict, sent: bool, cited: set[str], keep_text: bool, collection: str | None = None) -> ChunkTrace:
    """One reranked candidate. `cited` holds lowercase paper ids, as the validator returns them. search_score goes
    to the field for the current SEARCH_MODE; the others stay null."""
    chunk = ChunkTrace(paper_id=hit["paper"], chunk_index=hit["chunk_index"], section=hit.get("section", "unknown"),
                       content_hash=sha(hit.get("text", "")), rerank=hit.get("relevance"),
                       rerank_logit=hit.get("logit"), sent_to_llm=sent, cited=sent and hit["paper"].lower() in cited,
                       text=hit.get("text") if keep_text else None, collection=collection)
    setattr(chunk, SCORE_FIELD[config.SEARCH_MODE], hit.get("search_score"))
    return chunk


def chunk_traces(reranked: list[dict], hits: list[dict], cited: set[str], keep_text: bool = False,
                 collection: str | None = None) -> list[ChunkTrace]:
    """Every reranker candidate, in rank order, flagged if it went to the LLM and if its paper was cited."""
    sent = {(h["paper"], h["chunk_index"]) for h in hits}
    return [chunk_trace(h, (h["paper"], h["chunk_index"]) in sent, cited, keep_text, collection) for h in reranked]


def to_dict(trace: Trace) -> dict:
    out = asdict(trace)
    if trace.eval is None:
        out.pop("eval")
    return out


def write_traces(path: Path, traces: list[Trace | dict]) -> None:
    """Rewrite `path`, one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [t if isinstance(t, dict) else to_dict(t) for t in traces]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def read_traces(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- API: one ask_trace line per /ask (L1, L4) ---

STEPS = ("sort", "search", "rerank", "rewrite", "rewrite_search", "rewrite_rerank", "llm", "citation_check",
         "claim_check")
_write_lock = threading.Lock()


@lru_cache(maxsize=1)
def deploy_commit() -> str:
    """Railway's RAILWAY_GIT_COMMIT_SHA, else `git rev-parse HEAD`, else "unknown" (a Docker image has no .git)."""
    return os.getenv("RAILWAY_GIT_COMMIT_SHA") or commit_sha() or "unknown"


def memory_mb() -> dict:
    """{"rss": now, "peak": highest so far}, in MB. "rss" is read from /proc (Linux: Railway, Docker); None
    elsewhere (macOS). "peak" from getrusage: kilobytes on Linux, bytes on macOS."""
    return {"rss": _rss_now(), "peak": _rss_peak()}


def _rss_now() -> float | None:
    try:
        with open("/proc/self/status") as f:
            line = next(l for l in f if l.startswith("VmRSS:"))
    except (OSError, StopIteration):
        return None
    return round(int(line.split()[1]) / 1024, 1)


def _rss_peak() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


@dataclass
class AskRecord:
    """What RAG.ask() fills in for the trace: step times (ms), the reranked candidates, the hits sent to the LLM, the
    refusal stage, the validator result, the provider's token usage, the claim check, the question rewrite and whether
    the referral line was added and the message sort."""
    steps: dict = field(default_factory=dict)
    reranked: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    refused: str | None = None
    validator: dict | None = None
    usage: dict = field(default_factory=dict)
    claim_check: dict | None = None  # src/claim_check.py CheckResult.trace(); None when the check didn't run
    referral_added: bool = False     # the referral line was appended to an answer (src/health_mention.py)
    rewrite: dict | None = None      # src/rewrite.py RewriteResult.trace(); None when the rewrite didn't run
    sort: dict | None = None         # src/small_talk.py SortResult.trace() (type, time, tokens, error); None: unsorted

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Times the block in ms; a step that raises is still timed."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.steps[name] = round((time.perf_counter() - t0) * 1000, 1)


@dataclass
class AskTrace:
    """One /ask, from the request's arrival to its reply. The API sets the question, the outcome and the answer;
    RAG.ask() fills `record`. Turned into one line by ask_line()."""
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started: float = field(default_factory=time.perf_counter)
    timestamp: str = field(default_factory=now)
    question: str | None = None
    top_k: int | None = None
    collection: str | None = None
    prompt_hash: str | None = None
    outcome: str | None = None         # answered, small_talk, refused:…, busy, rate_limited, daily_limit, …
    reason: str | None = None          # detail: which limit, which error type (never the message)
    status: int | None = None          # HTTP status of the reply
    answer: str | None = None
    record: AskRecord = field(default_factory=AskRecord)

    def fail(self, outcome: str, reason: str | None = None) -> None:
        self.outcome, self.reason = outcome, reason


def timings(trace: AskTrace) -> dict:
    """ms per step (null when the step didn't run) and the total from the request's arrival."""
    out = {name: trace.record.steps.get(name) for name in STEPS}
    out["total"] = round((time.perf_counter() - trace.started) * 1000, 1)
    return out


def ask_fields(trace: AskTrace) -> dict:
    """The ask_trace JSON object (schema v2)."""
    rec = trace.record
    cited = set(rec.validator["valid"]) if rec.validator else set()
    chunks = chunk_traces(rec.reranked, rec.hits, cited, keep_text=True, collection=trace.collection)
    return {"schema_version": SCHEMA_VERSION, "timestamp": trace.timestamp, "request_id": trace.request_id,
            "commit": deploy_commit(), "model": config.LLM_MODEL, "prompt_version": config.LLM_PROMPT_VERSION,
            "prompt_hash": trace.prompt_hash, "search_mode": config.SEARCH_MODE, "knobs": knob_snapshot(),
            "question": trace.question, "top_k": trace.top_k, "collection": trace.collection,
            "outcome": trace.outcome, "reason": trace.reason, "status": trace.status, "answer": trace.answer,
            "validator": rec.validator, "claim_check": rec.claim_check, "rewrite": rec.rewrite,
            "sort": rec.sort, "referral_added": rec.referral_added, "chunks": [asdict(c) for c in chunks],
            "timings_ms": timings(trace),
            "tokens_in": rec.usage.get("prompt_tokens"), "tokens_out": rec.usage.get("completion_tokens"),
            "memory_mb": memory_mb(), "truncated": False}


def dump(fields: dict) -> str:
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def fit_line(fields: dict, limit: int) -> str:
    """JSON for `fields` in at most `limit` characters: chunk texts are cut first (SHRINK_STEPS), scores and IDs
    kept; then, if still too long, the answer. Marks "truncated": true when anything was cut."""
    line = dump(fields)
    if len(line) <= limit:
        return line
    fields["truncated"] = True
    for keep in SHRINK_STEPS:
        for chunk in fields.get("chunks") or []:
            if chunk.get("text"):
                chunk["text"] = chunk["text"][:keep]
        line = dump(fields)
        if len(line) <= limit:
            return line
    answer = fields.get("answer") or ""
    while len(line) > limit and answer:  # rare: the answer alone is over the limit
        answer = answer[:max(0, len(answer) - (len(line) - limit))]
        fields["answer"] = answer
        line = dump(fields)
    return line


def ask_line(trace: AskTrace) -> str:
    return ASK_PREFIX + fit_line(ask_fields(trace), config.TRACE_MAX_CHARS)


def emit(line: str) -> None:
    """One whole line on stdout, never interleaved with another request's."""
    with _write_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def startup_line(load_seconds: float, chunks: int | None) -> str:
    memory = memory_mb()
    fields = {"schema_version": SCHEMA_VERSION, "timestamp": now(), "commit": deploy_commit(),
              "model": config.LLM_MODEL, "prompt_version": config.LLM_PROMPT_VERSION,
              "search_mode": config.SEARCH_MODE, "model_load_s": round(load_seconds, 2),
              "rss_after_load_mb": memory["rss"], "peak_rss_mb": memory["peak"], "chunks": chunks}
    return STARTUP_PREFIX + dump(fields)
