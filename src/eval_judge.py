"""Judge eval (offline): Bhaskar's labelled answers, mapped to error types, split into a build half (prompt tuning)
and a locked half (scored once).

    python -m src.eval_judge split                 # stratified split by type, fixed seed -> evals/answer/judge_split.json
    python -m src.eval_judge build --prompt j1     # judge the build half (cached), counts per type
    python -m src.eval_judge locked                # the locked half, once (JUDGE_PROMPT_VERSION); refuses a rerun

Answers are the exact texts Bhaskar labelled (evals/runs/error_analysis_traces.jsonl, labels in
error_analysis_review.md): nothing is regenerated. Judge replies are cached (a rerun costs no tokens); outputs hold
paper text and stay in evals/runs/. The split file holds ids only."""
import argparse
import datetime
import hashlib
import json
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config, once
from . import trace as tr
from .judge import TYPES, BadVerdict, JudgeInput, Passage, judge, make_client

RUNS = config.ROOT / "evals" / "runs"
SPLIT = config.ROOT / "evals" / "answer" / "judge_split.json"
TRACES = RUNS / "error_analysis_traces.jsonl"
CACHE = RUNS / "judge_cache.json"
TOKENS = RUNS / "groq_tokens_judge.jsonl"
LOCKED_INPUTS = RUNS / "judge_locked_inputs.jsonl"
SEED = 13
RATE_WAIT = 20      # seconds after a per-minute 429; a daily 429 (LLMQuotaError) is never retried
RATE_TRIES = 6

# Bhaskar's labels (error_analysis_review.md, never changed) mapped to types; "fine" = none. Mapping in result.md.
LABEL_TYPES = {
    "R11": (), "R13": (), "R15": (), "R17": (), "R23": (), "R25": (), "R32": (), "R48": (), "R49": (),
    "R1": (), "R5": (), "R8": (), "R9": (), "G060": (), "G011": (), "G002": (), "RF09": (),
    "R4": ("a",), "R10": ("a",), "R37": ("a",), "RF23": ("a",), "RF29": ("a",),
    "R6": ("a", "b"), "R38": ("a", "b"), "R42": ("b",), "R21": ("b", "c"), "R34": ("a", "c"),
}


class QuotaStop(RuntimeError):
    """The judge model's daily quota is spent: stop this model's runs."""


# --- split ---

def make_split(labels: dict = LABEL_TYPES, seed: int = SEED) -> dict:
    """Rarest type first: each item goes to the half with fewer items of that type (ties: fewer items, then build),
    so every type with 2+ items is in both halves. Same labels + seed → same split."""
    rng = random.Random(seed)
    halves = {"build": [], "locked": []}
    groups = {t: sorted(i for i, ts in labels.items() if t in ts) for t in TYPES}
    groups["fine"] = sorted(i for i, ts in labels.items() if not ts)
    for name in sorted(groups, key=lambda t: (len(groups[t]), t)):
        items = [i for i in groups[name] if i not in halves["build"] + halves["locked"]]
        rng.shuffle(items)
        for item in items:
            half = min(("build", "locked"), key=lambda h, t=name: (holding(halves[h], t, labels), len(halves[h]),
                                                                   h != "build"))
            halves[half].append(item)
    return {"seed": seed, "build": sorted(halves["build"]), "locked": sorted(halves["locked"])}


def holding(ids: list[str], name: str, labels: dict) -> int:
    """How many of `ids` carry type `name` ("fine" = no type)."""
    return sum(1 for i in ids if name in (labels[i] or ("fine",)))


def load_split(path: Path = SPLIT) -> dict:
    """The stored split; written once from make_split() and never regenerated."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make_split(), indent=1) + "\n")
    return json.loads(path.read_text())


def type_counts(ids: list[str], labels: dict = LABEL_TYPES) -> dict:
    counts = {t: sum(t in labels[i] for i in ids) for t in TYPES}
    counts["fine"] = sum(not labels[i] for i in ids)
    return counts


# --- inputs ---

def trace_input(row: dict) -> JudgeInput:
    """Cited passages; the passages sent to the LLM when nothing is cited; the top retrieved ones for a refusal."""
    chunks = row.get("chunks") or []
    picked, kind = [c for c in chunks if c.get("cited")], "cited"
    if not picked:
        picked = [c for c in chunks if c.get("sent_to_llm")] or chunks[:config.TOP_K]
        kind = "retrieved"
    from .rag import NO_EVIDENCE
    return JudgeInput(id=row["question_id"], question=row["question"], answer=row.get("answer") or NO_EVIDENCE,
                      refused=bool(row.get("refused")), passages_kind=kind,
                      passages=[Passage(c["paper_id"], c.get("section") or "", c.get("text") or "") for c in picked])


def labelled_inputs(ids: list[str], path: Path = TRACES) -> list[JudgeInput]:
    rows = {r["question_id"]: r for r in tr.read_traces(path)}
    return [trace_input(rows[i]) for i in ids]


def input_row(inp: JudgeInput) -> dict:
    return {"id": inp.id, "question": inp.question, "answer": inp.answer, "refused": inp.refused,
            "passages_kind": inp.passages_kind, "passages": [vars(p) for p in inp.passages]}


def input_from_row(row: dict) -> JudgeInput:
    return JudgeInput(id=row["id"], question=row["question"], answer=row["answer"], refused=row["refused"],
                      passages_kind=row["passages_kind"], passages=[Passage(**p) for p in row["passages"]])


# --- cached client ---

class CachedClient:
    """generate(system, prompt) cached by model + params + messages. Per real call: latency, token usage and the
    x-ratelimit-* headers (counts only). Errors raise as the client raises them (type + HTTP status only)."""

    def __init__(self, client, path: Path = CACHE, usage_log: Path = TOKENS, step: str = "judge"):
        self.client, self.model, self.path, self.usage_log, self.step = client, client.model, path, usage_log, step
        self.cache = json.loads(path.read_text()) if path.is_file() else {}
        self.calls, self.limits, self.last = 0, {}, {}

    def key(self, system: str, prompt: str) -> str:
        blob = json.dumps([self.model, self.client.extra_params, system, prompt], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def generate(self, system: str, prompt: str) -> str:
        k = self.key(system, prompt)
        cached = k in self.cache
        if not cached:
            from .eval_claim_check import pace
            pace(self.model)
            t0 = time.perf_counter()
            raw = self.client.generate(system, prompt)
            entry = {"raw": raw, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                     "usage": dict(self.client.last_usage or {})}
            self.calls += 1
            self.limits = dict(self.client.last_limits)
            self._log(entry["usage"])
            self.cache[k] = entry
            self._save()
        self.last = {**self.cache[k], "cached": cached}
        return self.cache[k]["raw"]

    def _log(self, usage: dict) -> None:
        with self.usage_log.open("a") as fh:
            fh.write(json.dumps({"step": self.step, "model": self.model, **{k: usage.get(k) for k in (
                "prompt_tokens", "completion_tokens", "total_tokens")}}) + "\n")

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=0))
        tmp.replace(self.path)


# --- judging ---

@dataclass
class Judged:
    id: str
    passed: dict | None = None
    reasons: dict | None = None
    error: str | None = None
    latency_ms: float | None = None
    usage: dict = field(default_factory=dict)
    cached: bool | None = None


def judge_one(client: CachedClient, inp: JudgeInput, version: str) -> Judged:
    """One answer; a per-minute 429 waits and retries, a daily 429 raises QuotaStop."""
    from .llm import LLMError, LLMQuotaError
    for attempt in range(RATE_TRIES):
        client.last = {}
        try:
            verdict = judge(client, inp, version)
            return Judged(inp.id, verdict.passed, verdict.reasons, None, **timing(client))
        except LLMQuotaError:
            raise QuotaStop(f"{client.model}: daily quota spent at {inp.id}") from None
        except LLMError as e:
            if e.status != 429 or attempt == RATE_TRIES - 1:
                return Judged(inp.id, error=str(e), **timing(client))
            time.sleep(RATE_WAIT)
        except BadVerdict as e:
            return Judged(inp.id, error=f"BadVerdict: {e}", **timing(client))
    return Judged(inp.id, error="rate limited")


def timing(client: CachedClient) -> dict:
    last = client.last or {}
    return {"latency_ms": last.get("latency_ms"), "usage": last.get("usage") or {}, "cached": last.get("cached")}


def judge_all(client: CachedClient, inputs: list[JudgeInput], version: str) -> tuple[list[Judged], str | None]:
    out = []
    for inp in inputs:
        try:
            out.append(judge_one(client, inp, version))
        except QuotaStop as e:
            return out, str(e)
        res = out[-1]
        failed = [t for t in TYPES if res.passed and not res.passed[t]]
        print(f"{inp.id:<6} fail {','.join(failed) or '-':<6} {res.error or ''}")
    return out, None


# --- scoring ---

def score(results: list[Judged], labels: dict = LABEL_TYPES) -> dict:
    """Per type: caught (labelled and failed), labelled, false alarms (failed, not labelled). Plus fine answers
    failed on any type, and errors. Answers with an error count as not judged."""
    ok = [r for r in results if r.passed is not None]
    out = {}
    for t in TYPES:
        labelled = [r for r in ok if t in labels[r.id]]
        out[t] = {"caught": sum(not r.passed[t] for r in labelled), "labelled": len(labelled),
                  "false_alarms": sum(not r.passed[t] for r in ok if t not in labels[r.id]),
                  "unreliable": bool(labelled) and sum(not r.passed[t] for r in labelled) < len(labelled) / 2}
    fine = [r for r in ok if not labels[r.id]]
    out["fine_failed"] = sum(any(not v for v in r.passed.values()) for r in fine)
    out["fine"] = len(fine)
    out["errors"] = len(results) - len(ok)
    return out


def score_lines(s: dict) -> list[str]:
    lines = []
    for t in TYPES:
        x = s[t]
        flag = "  (judge unreliable)" if x["unreliable"] else ""
        lines.append(f"({t}) caught {x['caught']} of {x['labelled']}; {x['false_alarms']} false alarms{flag}")
    lines.append(f"fine answers wrongly failed: {s['fine_failed']} of {s['fine']}; errors {s['errors']}")
    return lines


def result_row(res: Judged, labels: dict = LABEL_TYPES) -> dict:
    return {"id": res.id, "label_types": list(labels.get(res.id, ())), "passed": res.passed, "reasons": res.reasons,
            "error": res.error, "latency_ms": res.latency_ms, "usage": res.usage, "cached": res.cached}


def latency_stats(results: list[Judged]) -> dict:
    lat = sorted(r.latency_ms for r in results if r.latency_ms is not None)
    if not lat:
        return {}
    return {"p50": statistics.median(lat), "p90": lat[min(len(lat) - 1, int(0.9 * len(lat)))], "max": lat[-1]}


# --- commands ---

def today() -> str:
    return datetime.date.today().isoformat()


def cmd_split() -> None:
    split = load_split()
    for half in ("build", "locked"):
        print(half, len(split[half]), type_counts(split[half]))


def cmd_build(version: str) -> None:
    split = load_split()
    client = CachedClient(make_client(), step=f"judge build {version}")
    results, stopped = judge_all(client, labelled_inputs(split["build"]), version)
    out = RUNS / f"judge_build_{version}_{today()}.jsonl"
    tr.write_traces(out, [result_row(r) for r in results])
    print("\n".join(score_lines(score(results))))
    print(f"judge calls {client.calls}; limits {client.limits}; written: {out.name}" + (f"\n{stopped}" if stopped
                                                                                          else ""))


def cmd_locked(force: bool = False) -> None:
    version = config.JUDGE_PROMPT_VERSION
    split = load_split()
    inputs = labelled_inputs(split["locked"])
    mark = once.claim("judge_locked", force=force)
    tr.write_traces(LOCKED_INPUTS, [input_row(i) for i in inputs])
    client = CachedClient(make_client(), step=f"judge locked {version}")
    results, stopped = judge_all(client, inputs, version)
    out = RUNS / f"judge_locked_{version}_{today()}.jsonl"
    tr.write_traces(out, [result_row(r) for r in results])
    s = score(results)
    once.finish(mark, {"prompt": version, "judged": len(results), **{t: s[t] for t in TYPES}})
    print("\n".join(score_lines(s)))
    print(f"judge calls {client.calls}; limits {client.limits}; written: {out.name}" + (f"\n{stopped}" if stopped
                                                                                          else ""))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Judge eval: split, build half (tuning), locked half (once).")
    ap.add_argument("step", choices=["split", "build", "locked"])
    ap.add_argument("--prompt", default=config.JUDGE_PROMPT_VERSION, help="build: judge prompt version")
    ap.add_argument("--force", action="store_true", help="locked: rerun although it ran once (Bhaskar only)")
    args = ap.parse_args(argv)
    if args.step == "split":
        cmd_split()
    elif args.step == "build":
        cmd_build(args.prompt)
    else:
        cmd_locked(args.force)


if __name__ == "__main__":
    main()
