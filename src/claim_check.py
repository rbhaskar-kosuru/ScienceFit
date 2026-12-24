"""Claim check: after the citation validator, a second model reads each cited sentence next to the exact passages it
cites and says whether they support it (numbers, direction of the effect, outcome, population, secondhand findings).
Unsupported sentences are removed silently; if every cited sentence goes, RAG.ask refuses as usual.

One LLM call per answer (all cited sentences in one request, JSON out). It fails open: on an error, a timeout, a
spent quota or unreadable JSON the answer is kept as it is, a warning is logged and the trace says why.
"""
import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from . import config, logs
from .citations import line_sentences, validate_citations
from .llm import warn_rate_limited

log = logs.get("claim_check")

REASON_CHARS = 200
SENTENCE_CHARS = 300  # trace only
LIST_MARKER = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
# Starts of a kept sentence that only made sense after the removed one; dropped, the next word capitalised.
CONNECTOR = re.compile(r"^(?:Additionally|Moreover|Furthermore|In addition|Also|Similarly|Likewise),\s+")
JSON_OBJECT = re.compile(r"\{.*\}", re.S)
HTTP_STATUS = re.compile(r"HTTP \d{3}")

SYSTEM = (
    "You check a research assistant's answer against the paper passages it cites. You get the user's question, "
    "the passages, and the answer's numbered sentences. For each sentence, decide whether the passages it cites "
    "support it. Judge only against those passages; do not use your own knowledge.\n"
    "\n"
    "A sentence is supported only if the cited passages state it. Paraphrase is fine, but check every detail:\n"
    "- Numbers (sets, reps, loads, percentages, durations, doses) must match the passage; no recalculated or added "
    "numbers.\n"
    "- The direction of the effect (more, less, no difference) must match.\n"
    "- The outcome must match: strength, muscle size (hypertrophy), power and performance are different outcomes. A "
    "finding about one does not support a claim about another.\n"
    "- Population: if the passage studied a different group than the question asks about (children, adolescents, "
    "young athletes, older adults, people with a health condition, trained vs untrained) and the sentence does not "
    "name that group, it is unsupported. A finding in one group never supports a claim about another group.\n"
    "- Secondhand: if the passage reports another study's result (\"Smith et al. found\", \"a study by\", a "
    "reference number such as [12]), the sentence is supported only if it says the finding comes from a review or "
    "earlier work (\"a review reports\", \"as reviewed in\"); a sentence presenting it as the cited paper's own "
    "result is unsupported.\n"
    "- A conclusion or recommendation is supported only if the passage states it; it must not be stronger or "
    "broader than the passage.\n"
    "- A sentence saying the passages do not show or compare something is supported unless a cited passage does "
    "show it.\n"
    "\n"
    "Reply with JSON only, one entry per sentence, each reason under 20 words:\n"
    "{\"verdicts\": [{\"id\": \"S1\", \"supported\": true, \"reason\": \"...\"}]}"
)


@dataclass
class CitedSentence:
    index: int          # position among all sentences of the answer (citations.sentences order)
    text: str
    papers: list[str]   # lowercase paper ids it cites


@dataclass
class CheckResult:
    """What the trace records as `claim_check`."""
    model: str
    checked: int = 0
    removed: list[dict] = field(default_factory=list)  # {"index", "reason", "sentence"}
    latency_ms: float | None = None
    error: str | None = None
    usage: dict = field(default_factory=dict)

    def trace(self) -> dict:
        return {"model": self.model, "checked": self.checked, "removed": self.removed, "latency_ms": self.latency_ms,
                "error": self.error, "tokens_in": self.usage.get("prompt_tokens"),
                "tokens_out": self.usage.get("completion_tokens")}


@dataclass
class Checked:
    answer: str
    all_removed: bool
    result: CheckResult


def make_client():
    """The checker's own client: its model and base URL, the LLM key, a short timeout and no retries."""
    from .llm import LLMClient
    client = LLMClient(base_url=config.CLAIM_CHECK_BASE_URL, model=config.CLAIM_CHECK_MODEL,
                       extra_params={"response_format": {"type": "json_object"},
                                     "max_tokens": config.CLAIM_CHECK_MAX_TOKENS, **config.CLAIM_CHECK_EXTRA_PARAMS})
    client.timeout, client.max_retries = config.CLAIM_CHECK_TIMEOUT, 0
    return client


class ClaimChecker:
    """`client_factory()` gives an object with generate(system, prompt), `model` and, after a call, `last_usage`.
    A new client per answer: up to MAX_CONCURRENT_ANSWERS checks run at once."""

    def __init__(self, client_factory: Callable = make_client):
        self.client_factory = client_factory

    def check(self, question: str, answer: str, hits: list[dict]) -> Checked:
        client = self.client_factory()
        result = CheckResult(model=getattr(client, "model", "?"))
        cited = cited_sentences(answer, hits)
        result.checked = len(cited)
        if not cited:
            return Checked(answer, False, result)
        verdicts = self._verdicts(client, build_prompt(question, cited, hits), cited, result)
        if verdicts is None:
            return Checked(answer, False, result)
        removed = {s.index: verdicts[s.index] for s in cited if s.index in verdicts and not verdicts[s.index][0]}
        result.removed = [{"index": i, "reason": reason, "sentence": sentence_text(cited, i)[:SENTENCE_CHARS]}
                          for i, (_, reason) in sorted(removed.items())]
        return Checked(remove_sentences(answer, set(removed)), len(removed) == len(cited), result)

    def _verdicts(self, client, prompt: str, cited: list[CitedSentence], result: CheckResult) -> dict | None:
        """{sentence index: (supported, reason)}, or None when the check failed (logged, kept in the trace)."""
        t0 = time.perf_counter()
        try:
            raw = client.generate(SYSTEM, prompt)
            return parse_verdicts(raw, cited)
        except Exception as e:  # fail open: any failure keeps the answer
            result.error = error_name(e)
            if not warn_rate_limited(log, "claim check", e):
                log.warning("claim check failed, answer kept: %s", result.error)
            return None
        finally:
            result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            result.usage = dict(getattr(client, "last_usage", None) or {})


class BadVerdicts(ValueError):
    pass


def error_name(e: Exception) -> str:
    """The exception type, plus the HTTP status or "timeout" for an LLM error. Never the provider's error text: it
    can name the account."""
    status = HTTP_STATUS.search(str(e))
    detail = status.group(0) if status else ("timeout" if "Timeout" in str(e) else "")
    return f"{type(e).__name__}: {detail}" if detail else type(e).__name__


def cited_sentences(answer: str, hits: list[dict]) -> list[CitedSentence]:
    allowed = {h["paper"] for h in hits}
    out, index = [], 0
    for line in line_sentences(answer):
        for sentence in line:
            cited, _ = validate_citations(sentence, allowed)
            if cited:
                out.append(CitedSentence(index, sentence, sorted(cited)))
            index += 1
    return out


def sentence_text(cited: list[CitedSentence], index: int) -> str:
    return next(s.text for s in cited if s.index == index)


def passage_block(paper: str, hits: list[dict]) -> str:
    """Every sent chunk of one paper, with its section and design (a review retells other studies)."""
    chunks = [h for h in hits if h["paper"].lower() == paper]
    parts = [f"--- section: {h.get('section') or 'unknown'}, design: {h.get('design') or 'unknown'}\n{h['text']}"
             for h in chunks]
    return f"[{paper}]\n" + "\n".join(parts)


def build_prompt(question: str, cited: list[CitedSentence], hits: list[dict]) -> str:
    papers = list(dict.fromkeys(p for s in cited for p in s.papers))
    passages = "\n\n".join(passage_block(p, hits) for p in papers)
    lines = [f"S{n}: (cites {', '.join(s.papers)}) {s.text}" for n, s in enumerate(cited, 1)]
    return (f"Question: {question}\n\nPassages, by paper id:\n\n{passages}\n\nSentences to check (each against the "
            f"passages of the papers it cites):\n\n" + "\n".join(lines) + "\n\nReply with the JSON object only.")


def parse_verdicts(raw: str, cited: list[CitedSentence]) -> dict:
    """{sentence index: (supported, reason)}. A sentence the reply leaves out is kept (no verdict = supported)."""
    match = JSON_OBJECT.search(raw or "")
    try:
        data = json.loads(match.group(0)) if match else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("verdicts"), list):
        raise BadVerdicts("reply is not the verdicts JSON")
    by_label = {f"S{n}": s.index for n, s in enumerate(cited, 1)}
    out = {}
    for v in data["verdicts"]:
        index = by_label.get(str(v.get("id", "")).strip()) if isinstance(v, dict) else None
        if index is not None:
            out[index] = (v.get("supported") is not False, str(v.get("reason") or "")[:REASON_CHARS])
    return out


def remove_sentences(answer: str, removed: set[int]) -> str:
    """The answer without the sentences at `removed`, everything else in order. A line left empty goes; a table row
    with a removed sentence goes whole; a list item keeps its marker; a kept sentence right after a removed one loses
    a leading "Additionally,"-style connector."""
    if not removed:
        return answer
    out, index, prev_removed = [], 0, False
    for line in line_sentences(answer):
        kept, marker = [], ""
        for n, sentence in enumerate(line):
            if index in removed:
                if n == 0:
                    found = LIST_MARKER.match(sentence)
                    marker = found.group(0) if found else ""
                prev_removed = True
            else:
                kept.append(drop_connector(sentence) if prev_removed else sentence)
                prev_removed = False
            index += 1
        out.append(keep_line(line, kept, marker))
    return tidy(out)


def keep_line(line: list[str], kept: list[str], marker: str) -> str | None:
    """None = drop the line. A blank line stays blank (paragraph break)."""
    if not line:
        return ""
    if not kept or (line[0].startswith("|") and len(kept) < len(line)):
        return None
    text = " ".join(kept)
    return marker + text if marker and not LIST_MARKER.match(text) else text


def drop_connector(sentence: str) -> str:
    rest = CONNECTOR.sub("", sentence, count=1)
    return rest[:1].upper() + rest[1:] if rest != sentence else sentence


def tidy(lines: list[str | None]) -> str:
    """Join the kept lines; no runs of blank lines, none at the ends."""
    out = []
    for line in (l for l in lines if l is not None):
        if line == "" and (not out or out[-1] == ""):
            continue
        out.append(line)
    return "\n".join(out).strip()
