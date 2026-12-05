"""One trace per question: what was asked, which settings answered it, every chunk's scores, the answer, the
validator result, tokens and stage latencies. Written by the answer eval (src/eval_answers.py) and meant to be reused
for API logging.

Never stored: the API key, the LLM base URL or any host / IP. Chunk text is stored only when the caller asks for it
(the eval does, into evals/runs/, which is gitignored); the API log should keep `text` off.
"""
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config

SCHEMA_VERSION = 1
KNOB_NAMES = ("MIN_RERANK_SCORE", "MAX_CHUNKS_PER_PAPER", "MIN_SEARCH_SCORE", "MIN_FALLBACK_RERANK", "SEARCH_MODE",
              "TOP_K")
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


def chunk_trace(hit: dict, sent: bool, cited: set[str], keep_text: bool) -> ChunkTrace:
    """One reranked candidate. `cited` holds lowercase paper ids, as the validator returns them. search_score goes
    to the field for the current SEARCH_MODE; the others stay null."""
    chunk = ChunkTrace(paper_id=hit["paper"], chunk_index=hit["chunk_index"], section=hit.get("section", "unknown"),
                       content_hash=sha(hit.get("text", "")), rerank=hit.get("relevance"),
                       rerank_logit=hit.get("logit"), sent_to_llm=sent, cited=sent and hit["paper"].lower() in cited,
                       text=hit.get("text") if keep_text else None)
    setattr(chunk, SCORE_FIELD[config.SEARCH_MODE], hit.get("search_score"))
    return chunk


def chunk_traces(reranked: list[dict], hits: list[dict], cited: set[str], keep_text: bool = False) -> list[ChunkTrace]:
    """Every reranker candidate, in rank order, flagged if it went to the LLM and if its paper was cited."""
    sent = {(h["paper"], h["chunk_index"]) for h in hits}
    return [chunk_trace(h, (h["paper"], h["chunk_index"]) in sent, cited, keep_text) for h in reranked]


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
