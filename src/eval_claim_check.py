"""Claim-check eval (feature/claim-check): answers before/after, and two checker models compared on the same answers.

    python -m src.eval_claim_check answer --prompt-version v8                         # C0: v8, no check
    python -m src.eval_claim_check compare --traces <baseline.jsonl> --models M1,M2  # checkers on those answers
    python -m src.eval_claim_check score --compare <compare.jsonl>                    # catches / false removals
    python -m src.eval_claim_check answer --prompt-version v9 --checker M1           # after: v9 + check
    python -m src.eval_claim_check answer --prompt-version v9 --checker M1 --only R34   # selected questions only

Question set: the 27 answered error-analysis questions (labels from evals/runs/error_analysis_review.md) and the
smoke set (Q1 is the live Schoenfeld question). Production retrieval settings, local Qdrant only. Every LLM call is
cached: main-model answers in the guardrails cache (shared with evals/run_guardrails.py), checker replies in
CHECK_CACHE with their latency and token counts, so a rerun costs no tokens. Output holds paper text: evals/runs/ only.
"""
import argparse
import datetime
import hashlib
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from . import config
from . import trace as tr

RUNS = config.ROOT / "evals" / "runs"
MAIN_CACHE = RUNS / "guardrails_llm_cache.json"
MAIN_TOKENS = RUNS / "groq_tokens_claimcheck.jsonl"
CHECK_CACHE = RUNS / "claimcheck_checker_cache.json"
CHECK_TOKENS = RUNS / "groq_tokens_claimcheck_checker.jsonl"
ANNOTATIONS = RUNS / "claimcheck_annotations.json"
ERROR_TRACES = RUNS / "error_analysis_traces.jsonl"
ERROR_REVIEW = RUNS / "error_analysis_review.md"
SMOKE = config.ROOT / "evals" / "smoke.json"
PRODUCTION = {"LLM_MODEL": "openai/gpt-oss-120b", "MIN_RERANK_SCORE": 0.1, "MAX_CHUNKS_PER_PAPER": 2,
              "MIN_SEARCH_SCORE": None, "SEARCH_MODE": "dense", "QDRANT_URL": ""}
RATE_WAIT = 20      # seconds between tries after a per-minute 429 (measuring only)
MEASURE_TIMEOUT = 30  # seconds: longer than production's CLAIM_CHECK_TIMEOUT, so slow replies are seen and counted
# Groq has no Llama chat model any more (HTTP 404, Dec 10): the closest small and big models on their own quotas.
MODEL_PARAMS = {"openai/gpt-oss-20b": {"reasoning_effort": "low"}, "qwen/qwen3.8-27b": {}}


def today() -> str:
    return datetime.date.today().isoformat()


def check_settings() -> None:
    differs = {k: getattr(config, k) for k, v in PRODUCTION.items() if getattr(config, k) != v}
    if differs:
        raise SystemExit(f"not the production settings: {sorted(differs)}")


# --- questions ---

def c0_questions() -> list[dict]:
    from .answer_review import parse_labels
    labels = parse_labels(ERROR_REVIEW.read_text())
    rows = tr.read_traces(ERROR_TRACES)
    return [{"id": r["question_id"], "question": r["question"], "bucket": r["eval"]["bucket"],
             "label": labels.get(r["question_id"])} for r in rows if not r["refused"]]


def smoke_questions() -> list[dict]:
    return [{"id": c["id"], "question": c["question"], "bucket": "smoke", "label": None}
            for c in json.loads(SMOKE.read_text())]


# --- cached checker (evals and run_guardrails) ---

# Groq's free plan: 10 requests a minute per model, organization-wide (Dec 14, 2026). Real eval calls to one model
# (the claim check and the message sorter share gpt-oss-20b) start at least this far apart.
CALL_GAP = 6.5
_last_call: dict[str, float] = {}


def pace(model: str, sleep=time.sleep, clock=time.monotonic) -> None:
    """Wait until CALL_GAP seconds have passed since the last real eval call to `model`."""
    last = _last_call.get(model)
    if last is not None:
        wait = CALL_GAP - (clock() - last)
        if wait > 0:
            sleep(wait)
    _last_call[model] = clock()


class CachedChecker:
    """A claim_check client: generate(system, prompt) cached by model + messages; `last_usage` and `latency_ms` are
    the real call's (also kept in the cache, so a cache hit reports the measured values with `cached` True)."""

    def __init__(self, model: str, timeout: float = 10, retries: int | None = 0, path: Path = CHECK_CACHE):
        """retries None = LLM_MAX_RETRIES (waits out per-minute 429s); 0 for the latency comparison."""
        from .claim_check import make_client
        self.client = make_client()
        self.client.model, self.client.timeout, self.client.max_retries = model, timeout, retries
        self.client.extra_params = {**self.client.extra_params, **MODEL_PARAMS.get(model, {})}
        self.model, self.path, self.usage_log = model, path, CHECK_TOKENS
        self.cache = json.loads(path.read_text()) if path.is_file() else {}
        self.last_usage, self.latency_ms, self.cached, self.calls, self.limits = {}, None, False, 0, {}

    def key(self, system: str, prompt: str) -> str:
        blob = json.dumps([self.model, self.client.extra_params, system, prompt], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def generate(self, system: str, prompt: str) -> str:
        k = self.key(system, prompt)
        self.last_usage, self.latency_ms = {}, None  # a failed call reports none
        self.cached = k in self.cache
        if not self.cached:
            self.cache[k] = self._call(system, prompt)
            self._save()
        hit = self.cache[k]
        self.last_usage, self.latency_ms = hit["usage"], hit["latency_ms"]
        return hit["raw"]

    def _call(self, system: str, prompt: str) -> dict:
        pace(self.model)
        t0 = time.perf_counter()
        raw = self.client.generate(system, prompt)
        latency = round((time.perf_counter() - t0) * 1000, 1)
        self.calls += 1
        self.limits = dict(self.client.last_limits)
        usage = dict(self.client.last_usage or {})
        with self.usage_log.open("a") as fh:
            fh.write(json.dumps({"step": "claim_check", "model": self.model, **{k: usage.get(k) for k in (
                "prompt_tokens", "completion_tokens", "total_tokens")}}) + "\n")
        return {"raw": raw, "latency_ms": latency, "usage": usage}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=0))
        tmp.replace(self.path)


# --- answering (C0 baseline and after) ---

@dataclass
class Runner:
    rag: object
    llm: object      # eval_questions.CachedLLM (main model)
    checker: CachedChecker | None
    raw: dict        # last raw answer, before the claim check


def make_runner(version: str, checker_model: str | None) -> Runner:
    from .eval_questions import CachedLLM
    from .llm import LLMClient
    from .rag import RAG
    from .claim_check import ClaimChecker
    llm = CachedLLM(client=LLMClient(), path=MAIN_CACHE, usage_log=MAIN_TOKENS, step=f"claimcheck {version}")
    raw = {}

    def generate(system: str, prompt: str) -> str:
        raw["answer"] = llm.generate(system, prompt)
        return raw["answer"]
    rag = RAG(generate=generate, prompt_version=version)
    checker = CachedChecker(checker_model, retries=None) if checker_model else None
    rag.claim_checker = ClaimChecker(client_factory=lambda: checker) if checker else None
    return Runner(rag, llm, checker, raw)


def hit_row(h: dict) -> dict:
    return {k: h.get(k) for k in ("paper", "chunk_index", "section", "design", "relevance", "text")}


def answer_row(run: Runner, q: dict, version: str) -> dict:
    rec = tr.AskRecord()
    run.raw.clear()
    t0 = time.perf_counter()
    res = run.rag.ask(q["question"], record=rec)
    return {**q, "prompt_version": version, "model": config.LLM_MODEL, "refused": res["refused"],
            "refusal_stage": rec.refused, "raw_answer": run.raw.get("answer"), "answer": res["answer"],
            "cited": [s["paper_id"] for s in res["sources"] if s["cited"]],
            "sources": [s["paper_id"] for s in res["sources"]], "unverified": res["unverified_citations"],
            "claim_check": rec.claim_check, "referral_added": rec.referral_added, "hits": [hit_row(h) for h in rec.hits], "latency_ms": rec.steps,
            "total_ms": round((time.perf_counter() - t0) * 1000, 1), "commit": tr.commit_sha()}


def cmd_answer(version: str, checker_model: str | None, out: Path, only: set[str] | None = None) -> None:
    from .eval_questions import QuotaSpent
    check_settings()
    run = make_runner(version, checker_model)
    saved = config.CLAIM_CHECK_ENABLED
    config.CLAIM_CHECK_ENABLED = checker_model is not None
    rows = []
    try:
        for q in [q for q in c0_questions() + smoke_questions() if not only or q["id"] in only]:
            try:
                rows.append(answer_row(run, q, version))
            except QuotaSpent as e:
                print(f"STOPPED at {q['id']}: main model quota ({str(e)[:120]})")
                break
            cc = rows[-1]["claim_check"] or {}
            print(f"{q['id']:<6} {'refused' if rows[-1]['refused'] else 'answered':<8} "
                  f"removed {len(cc.get('removed') or [])} {cc.get('error') or ''}")
    finally:
        config.CLAIM_CHECK_ENABLED = saved
        run.rag.store.close()
    tr.write_traces(out, rows)
    checker_calls = run.checker.calls if run.checker else 0
    print(f"main LLM calls {run.llm.calls}, cache hits {run.llm.hits}, tokens {run.llm.tokens}; "
          f"checker calls {checker_calls}\nwritten: {out}")


# --- compare checkers on fixed answers ---

def hits_of(row: dict) -> list[dict]:
    return [dict(h) for h in row["hits"]]


def compare_row(row: dict, model: str, checker: CachedChecker) -> dict:
    from .claim_check import ClaimChecker, cited_sentences
    checker.last_usage, checker.latency_ms, checker.cached = {}, None, False  # an answer with no cited sentence
    checked = ClaimChecker(client_factory=lambda: checker).check(row["question"], row["answer"], hits_of(row))
    result = checked.result
    sentences = {s.index: s.text for s in cited_sentences(row["answer"], hits_of(row))}
    removed = {r["index"]: r["reason"] for r in result.removed}
    return {"id": row["id"], "label": row.get("label"), "bucket": row["bucket"], "model": model,
            "checked": result.checked, "sentences": sentences, "removed": removed, "all_removed": checked.all_removed,
            "error": result.error, "latency_ms": checker.latency_ms,
            "usage": checker.last_usage, "cached": checker.cached}


def checked_rows(model: str, rows: list[dict]) -> tuple[list[dict], CachedChecker]:
    """One compare row per answer, and the checker (its real calls and limit headers); a per-minute 429 waits and
    retries, a daily quota stops this model."""
    checker = CachedChecker(model, timeout=MEASURE_TIMEOUT)
    out = []
    for row in rows:
        for _ in range(6):
            res = compare_row(row, model, checker)
            error = res["error"] or ""
            if "HTTP 429" not in error or error.startswith("LLMQuotaError"):
                break
            time.sleep(RATE_WAIT)
        out.append(res)
        if (res["error"] or "").startswith("LLMQuotaError") or "HTTP 404" in (res["error"] or ""):
            print(f"{model}: {res['error'][:80]} at {row['id']}, stopping this model")
            break
        print(f"{model:<26} {row['id']:<6} checked {res['checked']} removed {len(res['removed'])} "
              f"{res['latency_ms']} ms {res['error'] or ''}")
    print(f"{model}: real calls {checker.calls}; rate-limit headers {checker.limits}")
    return out, checker


def cmd_compare(traces: Path, models: list[str], out: Path) -> None:
    rows = [r for r in tr.read_traces(traces) if not r["refused"]]
    result = []
    for model in models:
        result += checked_rows(model, rows)[0]
    tr.write_traces(out, result)
    print(f"written: {out}")


# --- score ---

def annotations() -> dict:
    """Written after reading the v8 answers: {"problem": {qid: [sentence index, ...]}, "fine": [qid, ...]}."""
    return json.loads(ANNOTATIONS.read_text())


def model_stats(rows: list[dict], notes: dict) -> dict:
    problems = {(q, i) for q, idx in notes["problem"].items() for i in idx}
    removed = {(r["id"], int(i)) for r in rows for i in r["removed"]}
    fine_removed = sorted((q, i) for q, i in removed if q in notes["fine"])
    return {"answers": len(rows), "checked": sum(r["checked"] for r in rows), "removed": len(removed),
            "catches": sorted(problems & removed), "problems": len(problems),
            "missed": sorted(problems - removed), "fine_removed": fine_removed,
            "errors": [(r["id"], r["error"]) for r in rows if r["error"]], **cost_stats(rows)}


def cost_stats(rows: list[dict]) -> dict:
    """Latency (ms) and tokens per checked answer."""
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    tokens = [r["usage"].get("total_tokens") or 0 for r in rows if r["usage"]]
    if not lat:
        return {}
    return {"over_10s": sum(x > 10_000 for x in lat), "latency_median": statistics.median(lat),
            "latency_max": max(lat), "tokens_median": statistics.median(tokens), "tokens_total": sum(tokens)}


def cmd_score(compare: Path) -> None:
    rows, notes = tr.read_traces(compare), annotations()
    for model in dict.fromkeys(r["model"] for r in rows):
        stats = model_stats([r for r in rows if r["model"] == model], notes)
        print(model, json.dumps(stats))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Claim-check eval (calls the LLM, cached).")
    ap.add_argument("step", choices=["answer", "compare", "score"])
    ap.add_argument("--prompt-version", default="v8")
    ap.add_argument("--checker", help="answer: run the claim check with this model")
    ap.add_argument("--traces", type=Path)
    ap.add_argument("--models", default=",".join(MODEL_PARAMS))
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--only", help="answer: comma-separated question ids, e.g. R34")
    args = ap.parse_args(argv)
    if args.step == "answer":
        only = {i.strip() for i in args.only.split(",") if i.strip()} if args.only else None
        tag = f"{args.prompt_version}_check" if args.checker else f"{args.prompt_version}_baseline"
        tag += "_" + "_".join(sorted(only)) if only else ""
        cmd_answer(args.prompt_version, args.checker, args.out or RUNS / f"claimcheck_{tag}_{today()}.jsonl", only)
    elif args.step == "compare":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        cmd_compare(args.traces, models, args.out or RUNS / f"claimcheck_compare_{today()}.jsonl")
    else:
        cmd_score(args.compare)


if __name__ == "__main__":
    main()
