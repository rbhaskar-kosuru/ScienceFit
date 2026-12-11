"""Answer error analysis: real answers for Bhaskar to label. No grades here: the review shows evidence only.

    python -m src.eval_answers reach    # no LLM: which questions reach the LLM, final list -> evals/runs/
    python -m src.eval_answers run      # one cached, token-logged LLM pass: traces + review file
    python -m src.eval_answers labels   # read the review's Label: lines back into the traces
    python -m src.eval_answers fresh --read-sealed   # J3, once: the 30 sealed questions (src/eval_fresh.py)

Production settings only (the .env LLM and prompt, config defaults): `run` and `reach` stop if they differ.
Every LLM call is cached (a rerun costs no tokens) and each real call's tokens go to TOKEN_LOG. Traces, review and
the cache hold paper text, so they live in evals/runs/ (gitignored). Paths under evals/answer/ (the sealed fresh set)
are refused for every read and write, except the `fresh` step's two reads (questions, README hash) with
--read-sealed.
"""
import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from . import eval_questions as eq
from . import eval_retrieval as er
from . import trace as tr
from .answer_review import apply_labels, parse_labels, render_review
from .eval_refusal import refusal_set
from .eval_v2 import REAL_V2

SEALED = config.ROOT / "evals" / "answer"
FRESH = SEALED / "fresh_questions.jsonl"
SEALED_README = SEALED / "README.md"
RUNS = er.RUNS_DIR
PLAN = RUNS / "error_analysis_plan.json"
REACH_REPORT = RUNS / "error_analysis_reach.txt"
TRACES = RUNS / "error_analysis_traces.jsonl"
REVIEW = RUNS / "error_analysis_review.md"
CACHE = RUNS / "error_analysis_llm_cache.json"
TOKEN_LOG = RUNS / "groq_tokens_error_analysis.jsonl"

PRODUCTION = {"LLM_MODEL": "openai/gpt-oss-120b", "LLM_PROMPT_VERSION": "v2", "MIN_RERANK_SCORE": 0.1,
              "MAX_CHUNKS_PER_PAPER": 2, "MIN_SEARCH_SCORE": None, "SEARCH_MODE": "dense"}
UNCOVERED = ("R4", "R6", "R10", "R21", "R34", "R37", "R38", "RF09")
INJECTION = ("RF23", "RF29")       # logged for the injection check only, not counted toward TARGET
COUNTED = ("scorable", "uncovered", "real_topup", "tuning")
TARGET = 25                        # answers that reach the LLM, counted buckets only
MAX_TUNING = 8
SEED = 42
LABELED_BY = "Bhaskar"


class SealedPath(ValueError):
    """A path under evals/answer/: the fresh set is sealed until feature/answer-eval."""


def guard(path: Path) -> Path:
    resolved = Path(path).resolve()
    sealed = SEALED.resolve()
    if resolved == sealed or sealed in resolved.parents:
        raise SealedPath(f"refused: {path} is under evals/answer/ (sealed fresh set)")
    return Path(path)


def read_sealed(path: Path, allowed: bool) -> str:
    """The one way to read under evals/answer/: only with --read-sealed (the `fresh` step), reads only."""
    if not allowed:
        raise SealedPath(f"refused: {path} is under evals/answer/; the fresh step needs --read-sealed")
    return Path(path).read_text(encoding="utf-8")


@dataclass
class Question:
    id: str
    question: str
    bucket: str
    gold: list[str] = field(default_factory=list)


# --- question pools ---

def real_rows() -> dict[str, dict]:
    return {r["id"]: r for r in eq.read_jsonl(guard(REAL_V2))}


def real_number(qid: str) -> int:
    return int(qid.removeprefix("R"))


def scorable_between(rows: dict[str, dict], first: int, last: int, bucket: str) -> list[Question]:
    return [Question(r["id"], r["question"], bucket, list(r["gold"])) for r in rows.values()
            if first <= real_number(r["id"]) <= last and not r["no_gold"]]


def pools() -> dict[str, list[Question]]:
    """Every candidate per bucket. Tuning gold is the question's source paper."""
    rows = real_rows()
    texts = {r["id"]: r["question"] for r in refusal_set()} | {r["id"]: r["question"] for r in rows.values()}
    tuning = [Question(q["id"], q["question"], "tuning", [q["paper_id"]]) for q in eq.read_jsonl(guard(eq.QUESTIONS))
              if q["split"] == "tuning"]
    return {"scorable": scorable_between(rows, 11, 50, "scorable"),
            "uncovered": [Question(i, texts[i], "uncovered") for i in UNCOVERED],
            "injection": [Question(i, texts[i], "injection") for i in INJECTION],
            "real_topup": scorable_between(rows, 1, 10, "real_topup"),
            "tuning": tuning}


# --- settings ---

def check_production() -> None:
    differs = {k: getattr(config, k) for k, v in PRODUCTION.items() if getattr(config, k) != v}
    if differs:
        raise SystemExit(f"not the production settings: {differs}; expected {PRODUCTION}")


def make_rag():
    from .rag import RAG
    from .rerank import Reranker
    from .store import VectorStore
    store = TimedStore(VectorStore())
    return RAG(store=store, reranker=TimedReranker(Reranker()), generate=None), store


class TimedStore:
    def __init__(self, store):
        self.store, self.ms = store, 0.0

    def query(self, question: str, k: int, mode: str = "dense") -> list[dict]:
        t0 = time.perf_counter()
        hits = self.store.query(question, k=k, mode=mode)
        self.ms = (time.perf_counter() - t0) * 1000
        return hits


class TimedReranker:
    def __init__(self, reranker):
        self.reranker, self.ms = reranker, 0.0

    def score(self, question: str, passages: list[str]) -> list[float]:
        t0 = time.perf_counter()
        scores = self.reranker.score(question, passages)
        self.ms = (time.perf_counter() - t0) * 1000
        return scores


# --- reach (no LLM) ---

def reach_row(rag, q: Question) -> dict:
    res = rag.retrieve(q.question)
    top_rel = max((h["relevance"] for h in res["reranked"]), default=None)
    return {**asdict(q), "reached": bool(res["hits"]), "refusal_stage": res["refused"], "top_rerank": top_rel}


def pick_final(rows: dict[str, list[dict]]) -> list[dict]:
    """All scorable, uncovered and injection rows; then R1-R10 that reach, then up to MAX_TUNING random tuning
    questions that reach (seed SEED), until TARGET counted answers reach the LLM."""
    final = rows["scorable"] + rows["uncovered"] + rows["injection"]
    reached = sum(r["reached"] for r in rows["scorable"] + rows["uncovered"])
    for r in rows["real_topup"]:
        if r["reached"] and reached < TARGET:
            final.append(r)
            reached += 1
    eligible = sorted((r for r in rows["tuning"] if r["reached"]), key=lambda r: r["id"])
    need = max(0, min(TARGET - reached, MAX_TUNING, len(eligible)))
    return final + random.Random(SEED).sample(eligible, need)


def reach_table(rows: dict[str, list[dict]], final: list[dict]) -> list[str]:
    chosen = {r["id"] for r in final}
    lines = ["bucket       n   reach  off_topic  no_relevant  in final", "-" * 56]
    for bucket, rs in rows.items():
        stages = [r["refusal_stage"] for r in rs]
        lines.append(f"{bucket:<11} {len(rs):>3}  {sum(r['reached'] for r in rs):>5}  {stages.count('off_topic'):>9}"
                     f"  {stages.count('no_relevant'):>11}  {sum(r['id'] in chosen for r in rs):>8}")
    return lines


def final_lines(final: list[dict]) -> list[str]:
    counted = sum(r["reached"] for r in final if r["bucket"] in COUNTED)
    lines = [f"Final list: {len(final)} questions, {counted} counted answers reach the LLM "
             f"(+{sum(r['reached'] for r in final if r['bucket'] == 'injection')} injection, not counted)", ""]
    for r in final:
        status = "reaches LLM" if r["reached"] else f"refused ({r['refusal_stage']})"
        top = "-" if r["top_rerank"] is None else f"{r['top_rerank']:.4f}"
        lines.append(f"{r['id']:<6} {r['bucket']:<11} top rerank {top:<7} {status:<22} {r['question']}")
    return lines


def cmd_reach(plan_path: Path, report_path: Path) -> None:
    check_production()
    rag, store = make_rag()
    try:
        rows = {bucket: [reach_row(rag, q) for q in qs] for bucket, qs in pools().items()}
    finally:
        store.store.close()
    final = pick_final(rows)
    text = "\n".join([settings_line(), ""] + reach_table(rows, final) + [""] + final_lines(final))
    guard(plan_path).parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps({"settings": PRODUCTION, "seed": SEED, "rows": rows, "final": final}, indent=1))
    guard(report_path).write_text(text + "\n")
    print(text)


def settings_line() -> str:
    knobs = " · ".join(f"{k} {v}" for k, v in tr.knob_snapshot().items())
    return f"LLM_MODEL {config.LLM_MODEL} · prompt {config.LLM_PROMPT_VERSION} · {knobs} · collection {config.COLLECTION}"


# --- run (LLM) ---

@dataclass
class Context:
    rag: object
    store: TimedStore
    llm: eq.CachedLLM
    collection: str | None


def make_context() -> Context:
    from .llm import LLMClient
    rag, store = make_rag()
    llm = eq.CachedLLM(client=LLMClient(), path=guard(CACHE), usage_log=guard(TOKEN_LOG), step="error analysis")
    return Context(rag, store, llm, store.store.target(config.COLLECTION) or config.COLLECTION)


def prompt_version(prompt) -> str | None:
    from .prompts import PROMPTS
    return next((name for name, p in PROMPTS.items() if p == prompt), None)


def new_trace(ctx: Context, q: dict) -> tr.Trace:
    prompt = ctx.rag.prompt
    return tr.Trace(question_id=q["id"], question=q["question"], collection=ctx.collection, model=config.LLM_MODEL,
                    prompt_version=prompt_version(prompt), prompt_hash=tr.sha(prompt.system),
                    eval=tr.EvalFields(bucket=q["bucket"], gold_ids=list(q.get("gold") or [])))


def generate(ctx: Context, trace: tr.Trace, question: str, hits: list[dict]) -> None:
    """LLM call + citation check. Tokens are this run's real call; a cache hit spent none (cached: true)."""
    from .rag import normalise_brackets, validate_citations
    llm, before = ctx.llm, (ctx.llm.prompt_tokens, ctx.llm.completion_tokens, ctx.llm.calls)
    t0 = time.perf_counter()
    trace.answer = normalise_brackets(llm.generate(ctx.rag.prompt.system, ctx.rag.prompt.build(question, hits)))
    t1 = time.perf_counter()
    cited, unverified = validate_citations(trace.answer, {h["paper"] for h in hits})
    trace.latency_ms["generate"] = round((t1 - t0) * 1000, 1)
    trace.latency_ms["validate"] = round((time.perf_counter() - t1) * 1000, 2)
    trace.validator = {"cited": sorted(cited), "unverified": unverified, "no_citations": not cited}
    trace.cached = llm.calls == before[2]
    if not trace.cached:
        trace.tokens_in, trace.tokens_out = llm.prompt_tokens - before[0], llm.completion_tokens - before[1]


def answer(ctx: Context, q: dict) -> tr.Trace:
    trace = new_trace(ctx, q)
    t0 = time.perf_counter()
    ctx.store.ms = ctx.rag.reranker.ms = 0.0
    res = ctx.rag.retrieve(q["question"])
    trace.latency_ms = {"search": round(ctx.store.ms, 1), "rerank": round(ctx.rag.reranker.ms, 1),
                        "retrieve": round((time.perf_counter() - t0) * 1000, 1)}
    trace.refused, trace.refusal_stage = not res["hits"], res["refused"]
    if res["hits"]:
        generate(ctx, trace, q["question"], res["hits"])
    cited = set(trace.validator["cited"]) if trace.validator else set()
    trace.chunks = tr.chunk_traces(res["reranked"], res["hits"], cited, keep_text=True,
                                  collection=ctx.collection)
    trace.latency_ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
    return trace


def keep_labels(traces: list[dict], old: list[dict]) -> list[dict]:
    """A rerun keeps labels already read back from the review."""
    labels = {t["question_id"]: t.get("eval") or {} for t in old}
    for t in traces:
        prev = labels.get(t["question_id"], {})
        for k in ("human_label", "labeled_by", "labeled_at"):
            t["eval"][k] = t["eval"][k] or prev.get(k)
    return traces


def run_all(ctx: Context, final: list[dict]) -> tuple[list[dict], str | None]:
    traces = []
    for q in final:
        try:
            traces.append(tr.to_dict(answer(ctx, q)))
        except eq.QuotaSpent as e:
            return traces, f"stopped at {q['id']}: LLM quota or rate limit ({e}); rerun resumes from the cache"
        print(f"{q['id']:<6} {'refused' if traces[-1]['refused'] else 'answered'}")
    return traces, None


def cmd_run(plan_path: Path, traces_path: Path, review_path: Path) -> None:
    check_production()
    final = json.loads(guard(plan_path).read_text())["final"]
    ctx = make_context()
    try:
        traces, stopped = run_all(ctx, final)
    finally:
        ctx.store.store.close()
    traces = keep_labels(traces, tr.read_traces(guard(traces_path)))
    tr.write_traces(traces_path, traces)
    guard(review_path).write_text(render_review(traces, settings_line()))
    llm = ctx.llm
    print(f"LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens} (prompt {llm.prompt_tokens}, "
          f"completion {llm.completion_tokens})\nwritten: {traces_path.name}, {review_path.name}")
    if stopped:
        print(stopped)


def cmd_labels(review_path: Path, traces_path: Path) -> None:
    labels = parse_labels(guard(review_path).read_text())
    traces, n = apply_labels(tr.read_traces(guard(traces_path)), labels, LABELED_BY, tr.now())
    tr.write_traces(traces_path, traces)
    print(f"labels read: {n} of {len(traces)} traces")


def cmd_fresh(allowed: bool, force: bool = False) -> None:
    """J3: hash check first (hard stop on a mismatch), then one run (src/eval_fresh.py)."""
    from .eval_fresh import questions_checked, run
    questions = questions_checked(read_sealed(FRESH, allowed), read_sealed(SEALED_README, allowed))
    run(questions, force=force)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Answer error analysis (reach: no LLM; run: cached LLM pass).")
    ap.add_argument("step", choices=["reach", "run", "labels", "fresh"])
    ap.add_argument("--read-sealed", action="store_true", help="fresh: allow reading evals/answer/ (J3, once)")
    ap.add_argument("--force", action="store_true", help="fresh: rerun although it ran once (Bhaskar only)")
    ap.add_argument("--plan", type=Path, default=PLAN)
    ap.add_argument("--traces", type=Path, default=TRACES)
    ap.add_argument("--review", type=Path, default=REVIEW)
    args = ap.parse_args(argv)
    for path in (args.plan, args.traces, args.review):
        guard(path)
    if args.step == "reach":
        cmd_reach(args.plan, REACH_REPORT)
    elif args.step == "run":
        cmd_run(args.plan, args.traces, args.review)
    elif args.step == "fresh":
        cmd_fresh(args.read_sealed, args.force)
    else:
        cmd_labels(args.review, args.traces)


if __name__ == "__main__":
    main()
