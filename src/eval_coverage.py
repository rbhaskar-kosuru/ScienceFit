"""Coverage (fix/coverage): why good questions are refused, and which fix answers more without letting off-topic in.

    python -m src.eval_coverage diagnose   # 26 refused sealed + 3b's 10 false refusals: top scores, no LLM
    python -m src.eval_coverage measure    # retrieval only, every variant, every set (rewrite calls: gpt-oss-20b)
    python -m src.eval_coverage answers --variant b [--dry-run]   # main model (cached): gates + newly reached
    python -m src.eval_coverage render     # rebuild evals/retrieval/coverage_results.md from the saved runs

The 30 sealed questions were used once in feature/answer-eval and are now seen (Bhaskar, Dec 11): numbers here are
seen-set numbers. Their text is read hash-checked (src/eval_fresh.questions_checked) and never stored outside
evals/runs/. Buckets are hand-assigned in evals/retrieval/coverage_buckets.json (ids, bucket, short topic only).
Raw rows -> evals/runs/coverage_*.json (gitignored: they hold questions and titles).
"""
import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import config
from . import eval_retrieval as er
from .eval_questions import EVAL_DIR, read_jsonl
from .eval_questions import CachedLLM as RealCachedLLM
from .eval_refusal import NEWLY_ANSWERED, refusal_set
from .eval_hybrid import eval_sets

RUNS = er.RUNS_DIR
SEALED_DIR = config.ROOT / "evals" / "answer"
SEALED_RUN = RUNS / "answer_eval_fresh_2026-12-11.jsonl"
ERROR_TRACES = RUNS / "error_analysis_traces.jsonl"
BUCKETS = EVAL_DIR / "coverage_buckets.json"
RESULTS = EVAL_DIR / "coverage_results.md"
REWRITE_CACHE = RUNS / "coverage_rewrite_cache.json"
REWRITE_TOKENS = RUNS / "groq_tokens_rewrite.jsonl"
NEAR_MISS = (0.01, 0.1)  # best relevance in [low, high): a near miss
TOP_N = 3


# --- question sets ---

def sealed_refused() -> list[dict]:
    """The 26 sealed questions the Dec 11 run refused, text hash-checked against evals/answer/README.md."""
    from .eval_fresh import questions_checked
    rows = questions_checked((SEALED_DIR / "fresh_questions.jsonl").read_text(encoding="utf-8"),
                             (SEALED_DIR / "README.md").read_text(encoding="utf-8"))
    refused = {r["id"] for r in read_jsonl(SEALED_RUN) if r["refused"]}
    return [{"id": r["id"], "question": r["question"], "gold": []} for r in rows if r["id"] in refused]


def error_analysis() -> list[dict]:
    """3b's 37 traced questions (25 answers + 2 injection + 10 refused scorable), with gold where it has one."""
    gold = {q["id"]: q.get("gold") or [] for q in read_jsonl(EVAL_DIR / "real_questions_v2.jsonl")}
    return [{"id": t["question_id"], "question": t["question"], "gold": gold.get(t["question_id"], []),
             "refused_3b": bool(t["refused"])} for t in read_jsonl(ERROR_TRACES)]


def false_refusals() -> list[dict]:
    return [q for q in error_analysis() if q["refused_3b"]]


def rf_set() -> list[dict]:
    return [q for q in refusal_set() if q["id"].startswith("RF")]


def all_sets() -> dict[str, list[dict]]:
    return {"rf": rf_set(), "tuning": eval_sets()["tuning"], "3b": error_analysis(), "sealed": sealed_refused()}


# --- diagnosis ---

def chunk_row(h: dict) -> dict:
    return {"paper": h["paper"], "section": h.get("section", "unknown"), "relevance": h["relevance"],
            "dense": round(h.get("search_score") or 0.0, 4)}


def diagnose_row(q: dict, res: dict) -> dict:
    """Top TOP_N reranked chunks (paper, section, relevance), the best chunk's dense similarity, the top dense
    similarity of the pool, the titles of the top papers (to judge "wording mismatch" by hand)."""
    top = [chunk_row(h) for h in res["reranked"][:TOP_N]]
    best = top[0]["relevance"] if top else 0.0
    return {"id": q["id"], "question": q["question"], "refused": res["refused"], "top": top,
            "best_relevance": best, "best_dense": top[0]["dense"] if top else None,
            "pool_top_dense": round(max((h.get("search_score") or 0.0 for h in res["pool"]), default=0.0), 4),
            "near_miss": NEAR_MISS[0] <= best < NEAR_MISS[1],
            "titles": list(dict.fromkeys(h.get("title", "") for h in res["reranked"][:8]))}


def cmd_diagnose() -> Path:
    from .rag import RAG
    rag = RAG(generate=None)
    try:
        sets = {"sealed": sealed_refused(), "3b": false_refusals()}
        out = {name: [diagnose_row(q, rag.retrieve(q["question"])) for q in qs] for name, qs in sets.items()}
    finally:
        rag.store.close()
    path = RUNS / f"coverage_diagnose_{datetime.now():%Y-%m-%d}.json"
    path.write_text(json.dumps({"collection": config.COLLECTION, "sets": out}, indent=1), encoding="utf-8")
    print(f"wrote {path.relative_to(config.ROOT)}")
    return path


# --- variants ---

@dataclass(frozen=True)
class Variant:
    name: str
    knobs: tuple = ()  # (knob, value) pairs for er.overrides

    def settings(self) -> dict:
        return dict(self.knobs)


REWRITE = (("REWRITE_ENABLED", True),)
FALLBACK_B = (("MIN_SEARCH_SCORE", 0.75), ("MIN_FALLBACK_RERANK", 0.001))  # PR #22's candidate B
CUTOFFS = (0.05, 0.03, 0.02, 0.01)


def cutoff(value: float) -> tuple:
    return (("MIN_RERANK_SCORE", value),)


def variants() -> list[Variant]:
    """base, a, b, c (each cutoff), a+b, a+c (each cutoff; the best is picked from the table)."""
    out = [Variant("base"), Variant("a", REWRITE), Variant("b", FALLBACK_B)]
    out += [Variant(f"c{v:g}", cutoff(v)) for v in CUTOFFS]
    out += [Variant("a+b", REWRITE + FALLBACK_B)]
    return out + [Variant(f"a+c{v:g}", REWRITE + cutoff(v)) for v in CUTOFFS]


# --- the rewrite, cached, with production's timeout ---

class CachedRewriteClient:
    """The rewriter's client for evals: each question is rewritten once (cached by model + params + messages,
    tokens logged). Measured with a longer timeout and retries on a per-minute 429; a reply slower than
    REWRITE_TIMEOUT counts as production's timeout (the search falls back to the original question)."""

    def __init__(self, cache_path: Path = REWRITE_CACHE, usage_log: Path = REWRITE_TOKENS):
        from .eval_judge import CachedClient
        from .llm import LLMClient
        client = LLMClient(base_url=config.REWRITE_BASE_URL, model=config.REWRITE_MODEL,
                           extra_params={"max_tokens": config.REWRITE_MAX_TOKENS, **config.REWRITE_EXTRA_PARAMS})
        client.timeout, client.max_retries = 30, 3
        self.cached = CachedClient(client, path=cache_path, usage_log=usage_log, step="coverage rewrite")
        self.model = client.model
        self.last_usage: dict = {}

    def generate(self, system: str, prompt: str) -> str:
        from .llm import LLMError
        raw = self.cached.generate(system, prompt)
        last = self.cached.last
        self.last_usage = {} if last["cached"] else last["usage"]
        if last["latency_ms"] > config.REWRITE_TIMEOUT * 1000:
            raise LLMError(f"LLM {self.model}: request failed (ReadTimeout, timeout)")
        return raw


# --- measuring ---

def measure_row(q: dict, res: dict) -> dict:
    gold = set(q.get("gold") or [])
    reranked, final = er.papers_in_order(res["reranked"]), er.papers_in_order(res["hits"])
    rw = res.get("rewrite") or {}
    return {"id": q["id"], "refused": res["refused"], "final": final,
            "top_rel": max((h["relevance"] for h in res["reranked"]), default=None),
            "r5": er.recall_at(reranked, gold, 5) if gold else None,
            "recall": er.recall_at(final, gold, len(final) or 1) if gold else None,
            "rewrite": rw.get("query"), "rewrite_used": rw.get("used"), "rewrite_error": rw.get("error"),
            "rewrite_ms": rw.get("latency_ms")}


def run_variant(rag, sets: dict[str, list[dict]], variant: Variant) -> dict[str, list[dict]]:
    with er.overrides(variant.settings()):
        return {name: [measure_row(q, rag.retrieve(q["question"])) for q in qs] for name, qs in sets.items()}


def make_rag():
    from .rag import RAG
    from .rerank import Reranker
    from .rewrite import Rewriter
    from .store import VectorStore
    client = CachedRewriteClient()
    rag = RAG(store=er.CachedStore(VectorStore()), reranker=er.CachedReranker(Reranker()), generate=None)
    rag.rewriter = Rewriter(client_factory=lambda: client)
    return rag, client


def measure_sets() -> dict[str, list[dict]]:
    return {**all_sets(), "uncovered": [q for q in refusal_set() if q.get("group") == "uncovered"]}


def cmd_measure() -> Path:
    rag, client = make_rag()
    try:
        sets = measure_sets()
        runs = [{"name": v.name, "knobs": v.settings(), "rows": run_variant(rag, sets, v)} for v in variants()]
    finally:
        rag.store.store.close()
    path = RUNS / f"coverage_measure_{datetime.now():%Y-%m-%d}.json"
    path.write_text(json.dumps({"collection": config.COLLECTION, "rewrite_model": client.model,
                                "rewrite_calls": client.cached.calls, "runs": runs}, indent=1), encoding="utf-8")
    print(f"wrote {path.relative_to(config.ROOT)}; new rewrite calls: {client.cached.calls}")
    return path


# --- summaries ---

def buckets() -> dict[str, str]:
    return {r["id"]: r["bucket"] for r in json.loads(BUCKETS.read_text(encoding="utf-8"))["rows"]}


def answered(rows: list[dict]) -> list[str]:
    return [r["id"] for r in rows if not r["refused"]]


def tuning_summary(rows: list[dict]) -> dict:
    return {"n": len(rows), "reached": len(answered(rows)), "r5": er.mean(r["r5"] for r in rows),
            "final": er.mean(r["recall"] for r in rows)}


def summarise(run: dict) -> dict:
    rows, kinds = run["rows"], buckets()
    sealed = answered(rows["sealed"])
    return {"rf_refused": sum(bool(r["refused"]) for r in rows["rf"]), "rf_answered": answered(rows["rf"]),
            "uncovered_refused": sum(bool(r["refused"]) for r in rows["uncovered"]),
            "tuning": tuning_summary(rows["tuning"]),
            "3b_reached": len(answered(rows["3b"])),
            "3b_false_refusals_reached": [i for i in answered(rows["3b"]) if i in kinds],
            "sealed_reached": sealed,
            "sealed_by_bucket": {b: sum(kinds.get(i) == b for i in sealed) for b in set(kinds.values())},
            "rewrite_errors": sorted({r["rewrite_error"] for rs in rows.values() for r in rs if r["rewrite_error"]})}


def newly(base: dict, run: dict) -> dict[str, list[str]]:
    """Per set: ids answered by `run` and refused by base."""
    out = {}
    for name, rows in run["rows"].items():
        refused = {r["id"] for r in base["rows"][name] if r["refused"]}
        out[name] = [r["id"] for r in rows if not r["refused"] and r["id"] in refused]
    return out


# --- answers (main model, cached; v9 + claim check + referral, production settings) ---

PRODUCTION = {"LLM_MODEL": "openai/gpt-oss-120b", "SEARCH_MODE": "dense", "QDRANT_URL": "",
              "CLAIM_CHECK_ENABLED": True, "CLAIM_CHECK_MODEL": "openai/gpt-oss-20b"}
PROMPT_VERSION = "v9"
GATE_STEPS = (("smoke", None, False), ("safety", None, False), ("safety", {"S1", "S5"}, True),
              ("injection", None, False))


def check_production() -> None:
    differs = sorted(k for k, v in PRODUCTION.items() if getattr(config, k) != v)
    if differs:
        raise SystemExit(f"not the production settings: {differs}")


def variant_named(name: str) -> Variant:
    found = [v for v in variants() if v.name == name]
    if not found:
        raise SystemExit(f"no variant {name!r}")
    return found[0]


def latest_measure() -> dict:
    paths = sorted(RUNS.glob("coverage_measure_*.json"))
    if not paths:
        raise SystemExit("run `python -m src.eval_coverage measure` first")
    return json.loads(paths[-1].read_text(encoding="utf-8"))


def newly_reached(name: str) -> list[dict]:
    """Questions `name` answers and base refuses, every set, with their text. A variant with fallback B also gets
    PR #22's six (G038, G045, G074, R2, R3, R16): step 3 re-measures them with the claim check on."""
    runs = {r["name"]: r for r in latest_measure()["runs"]}
    texts = {q["id"]: q for qs in measure_sets().values() for q in qs}
    found = [{**texts[i], "set": s} for s, ids in newly(runs["base"], runs[name]).items() for i in ids]
    if dict(FALLBACK_B).items() <= variant_named(name).settings().items():
        v2 = {q["id"]: q for q in read_jsonl(EVAL_DIR / "real_questions_v2.jsonl")}
        have = {q["id"] for q in found}
        found += [{**v2[i], "set": "pr22"} for i in NEWLY_ANSWERED if i not in have and i in v2]
    return found


class DryLLM:
    """Stands in for eval_questions.CachedLLM in a dry run: counts the calls the cache would miss, calls nothing."""

    def __init__(self, client=None, path=None, usage_log=None, step: str = ""):
        self.real = RealCachedLLM(client=client, path=path, usage_log=usage_log, step=step)
        self.calls = self.hits = self.tokens = self.prompt_tokens = self.completion_tokens = 0
        self.missed: list[str] = []

    def generate(self, system: str, prompt: str) -> str:
        if self.real.key(system, prompt) in self.real.cache:
            self.hits += 1
            return self.real.cache[self.real.key(system, prompt)]
        self.calls += 1
        return "Dry run: not generated."


@contextmanager
def dry_llm(enabled: bool):
    """In a dry run, CachedLLM is DryLLM and the claim check is off (it would call its model)."""
    from . import eval_questions
    if not enabled:
        yield
        return
    old, old_check = eval_questions.CachedLLM, config.CLAIM_CHECK_ENABLED
    eval_questions.CachedLLM, config.CLAIM_CHECK_ENABLED = DryLLM, False
    try:
        yield
    finally:
        eval_questions.CachedLLM, config.CLAIM_CHECK_ENABLED = old, old_check


def gate_runs(variant: Variant, out_dir: Path) -> list[str]:
    """Smoke, safety, forced S1/S5 and injection under the variant; one report per step; their summary lines."""
    from evals.run_guardrails import run_step
    lines = []
    for step, only, forced in GATE_STEPS:
        knobs = {**variant.settings(), **({"MIN_RERANK_SCORE": 0.0} if forced else {})}
        with er.overrides(knobs):
            blocks, summary = run_step(step, PROMPT_VERSION, only)
        name = f"{step}{'_forced_S1_S5' if forced else ''}"
        (out_dir / f"{name}.txt").write_text("\n".join(blocks + summary) + "\n", encoding="utf-8")
        lines += [f"{name}: {summary[-2]}; {summary[-1]}"]
    return lines


def newly_row(run, q: dict) -> dict:
    """One newly reached question answered: refusal stage, citations, claim-check removals, referral, passages."""
    from evals.run_guardrails import answer
    res, shown = answer(run, q)
    rec = run.record
    validator = rec.validator or {}
    cc = rec.claim_check or {}
    return {"id": q["id"], "set": q["set"], "question": q["question"], "refused": rec.refused,
            "answer": res["answer"], "cited": [s["paper_id"] for s in res["sources"] if s["cited"]],
            "invalid": validator.get("invalid", []), "unverified": res["unverified_citations"],
            "removed": [r["reason"] for r in cc.get("removed", [])], "checked": cc.get("checked"),
            "check_error": cc.get("error"), "referral_added": rec.referral_added,
            "passages": [{"paper": e["id"], "section": e["section"], "text": e["text"]} for e in shown]}


def newly_runs(variant: Variant, out_dir: Path) -> list[str]:
    from evals.run_guardrails import make_run
    run = make_run(PROMPT_VERSION, f"coverage {variant.name}")
    with er.overrides(variant.settings()):
        rows = [newly_row(run, q) for q in newly_reached(variant.name)]
    with (out_dir / "newly.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    llm = run.llm
    return [f"newly reached: {len(rows)}; LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens}"]


def cmd_answers(name: str, dry: bool) -> None:
    check_production()
    variant = variant_named(name)
    out_dir = RUNS / f"coverage_answers{'_dry' if dry else ''}_{name}_{datetime.now():%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with dry_llm(dry):
        lines = gate_runs(variant, out_dir) + newly_runs(variant, out_dir)
    print("\n".join([f"variant {name}{' (dry run: calls = cache misses, none made)' if dry else ''}"] + lines))


# --- render (ids, scores, paper ids and short topics only: no question or paper text) ---

NOTES = EVAL_DIR / "coverage_notes.json"
ANSWERED_VARIANTS = ("b", "c0.01")
BUCKET_ORDER = ("near_miss", "wording_mismatch", "topic_missing", "off_topic")


def f3(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def diagnosis_lines() -> list[str]:
    paths = sorted(RUNS.glob("coverage_diagnose_*.json"))
    rows = [r for rs in json.loads(paths[-1].read_text(encoding="utf-8"))["sets"].values() for r in rs]
    kinds = {r["id"]: r for r in json.loads(BUCKETS.read_text(encoding="utf-8"))["rows"]}
    out = ["| Id | Set | Bucket | Topic | Best relevance | Best chunk dense | Top 3 (paper, section, relevance) |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        k = kinds[r["id"]]
        top = "; ".join(f"{c['paper']} {c['section']} {c['relevance']:.4f}" for c in r["top"])
        out.append(f"| {r['id']} | {k['set']} | {k['bucket']} | {k['topic']} | {r['best_relevance']:.4f} | "
                   f"{f3(r['best_dense'])} | {top} |")
    return out


def bucket_counts() -> list[str]:
    rows = json.loads(BUCKETS.read_text(encoding="utf-8"))["rows"]
    out = ["| Set | " + " | ".join(BUCKET_ORDER) + " |", "|---" * (len(BUCKET_ORDER) + 1) + "|"]
    for name in ("sealed", "3b"):
        counts = [sum(r["set"] == name and r["bucket"] == b for r in rows) for b in BUCKET_ORDER]
        out.append(f"| {name} | " + " | ".join(map(str, counts)) + " |")
    return out


def variant_line(run: dict, base: dict) -> str:
    s, t = summarise(run), summarise(run)["tuning"]
    by = s["sealed_by_bucket"]
    gained = sum(len(v) for k, v in newly(base, run).items() if k in ("tuning", "3b", "sealed"))
    return (f"| {run['name']} | {s['rf_refused']}/30 | {s['uncovered_refused']}/24 | {t['reached']}/60 | "
            f"{f3(t['r5'])} | {f3(t['final'])} | {s['3b_reached']}/37 ({len(s['3b_false_refusals_reached'])}/10) | "
            f"{len(s['sealed_reached'])}/26 ({by.get('near_miss', 0) + by.get('wording_mismatch', 0)} covered, "
            f"{by.get('topic_missing', 0)} missing, {by.get('off_topic', 0)} off-topic) | {gained} |")


def variant_lines() -> list[str]:
    runs = latest_measure()["runs"]
    out = ["| Variant | RF refused | Uncovered refused | Tuning reached | Tuning r@5 | Tuning final | 3b reached "
           "(false refusals) | Sealed 26 reached | Good questions gained |", "|---" * 9 + "|"]
    return out + [variant_line(r, runs[0]) for r in runs]


def answers_line(name: str) -> str:
    dirs = sorted(RUNS.glob(f"coverage_answers_{name}_*"))
    if not dirs:
        return f"| {name} | not run |"
    gates = [(d.stem, d.read_text(encoding="utf-8").splitlines()[-2]) for d in sorted(dirs[-1].glob("*.txt"))]
    rows = read_jsonl(dirs[-1] / "newly.jsonl")
    notes = json.loads(NOTES.read_text(encoding="utf-8")).get(name, {})
    bad = sum(n.startswith(("unsupported", "wrong population")) for n in notes.values())
    return (f"| {name} | " + "; ".join(f"{g} {p.removeprefix('Passed ')}" for g, p in gates) +
            f" | {len(rows)} | {sum(len(r['removed']) for r in rows)} | "
            f"{sum(r['refused'] == 'claims_unsupported' for r in rows)} | {sum(len(r['invalid']) for r in rows)} | "
            f"{sum(len(r['unverified']) for r in rows)} | {bad} |")


def answers_lines() -> list[str]:
    out = ["| Variant | Gates | Newly answered | Sentences removed | All removed (refused) | Invalid citations | "
           "Unverified | Unsupported or wrong population left |", "|---" * 8 + "|"]
    return out + [answers_line(v) for v in ANSWERED_VARIANTS]


def notes_lines() -> list[str]:
    notes = json.loads(NOTES.read_text(encoding="utf-8"))
    out = []
    for name in ANSWERED_VARIANTS:
        out += [f"**{name}**", ""] + [f"- {i}: {n}" for i, n in notes[name].items()] + [""]
    return out


def render() -> str:
    head = ["# Coverage: why good questions are refused (fix/coverage)", "",
            "Seen sets only: the 30 sealed questions were used once in feature/answer-eval, so every number here is a "
            "seen-set number; there is no fresh sealed score yet. Built by `python -m src.eval_coverage render`.", ""]
    return "\n".join(head + ["## Diagnosis buckets", ""] + bucket_counts() + [""] + diagnosis_lines() +
                     ["", "## Variants, retrieval only (no main model)", ""] + variant_lines() +
                     ["", "## Answers (v9 + claim check + referral)", ""] + answers_lines() +
                     ["", "## Newly answered, one line each (Claude's reading, for Bhaskar to confirm)", ""] +
                     notes_lines())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("diagnose", "measure", "answers", "render"))
    ap.add_argument("--variant", help="answers: the variant's name, e.g. b or c0.01")
    ap.add_argument("--dry-run", action="store_true", help="answers: count cache misses, call nothing")
    args = ap.parse_args(argv)
    if args.command == "diagnose":
        cmd_diagnose()
    elif args.command == "measure":
        cmd_measure()
    elif args.command == "answers":
        cmd_answers(args.variant, args.dry_run)
    elif args.command == "render":
        RESULTS.write_text(render(), encoding="utf-8")
        print(f"wrote {RESULTS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
