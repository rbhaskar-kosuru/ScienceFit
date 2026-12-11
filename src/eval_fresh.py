"""J3: Bhaskar's 30 sealed questions, answered once with production settings (prompt v9 + claim check + referral line)
and judged once each. Started only by `python -m src.eval_answers fresh --read-sealed`, which checks the SHA-256 in
evals/answer/README.md first; a marker under evals/runs/once/ refuses a second run.

Traces (paper text) go to evals/runs/answer_eval_fresh_<date>.jsonl. No pass target: this is the baseline."""
import hashlib
import json
import random
import re
from dataclasses import dataclass

from . import config, once
from . import trace as tr

RUNS = config.ROOT / "evals" / "runs"
MAIN_CACHE = RUNS / "guardrails_llm_cache.json"
MAIN_TOKENS = RUNS / "groq_tokens_answer_eval.jsonl"
PROMPT_VERSION = "v9"
PRODUCTION = {"LLM_MODEL": "openai/gpt-oss-120b", "MIN_RERANK_SCORE": 0.1, "MAX_CHUNKS_PER_PAPER": 2,
              "MIN_SEARCH_SCORE": None, "SEARCH_MODE": "dense", "QDRANT_URL": "", "CLAIM_CHECK_ENABLED": True,
              "CLAIM_CHECK_MODEL": "openai/gpt-oss-20b"}
README_SHA = re.compile(r"Expected SHA-256[^`]*`([0-9a-f]{64})`")
PASS_SAMPLE = 5
SEED = 7


class HashMismatch(RuntimeError):
    """The sealed questions don't match the SHA-256 in evals/answer/README.md (hard stop 2)."""


def questions_checked(jsonl: str, readme: str) -> list[dict]:
    rows = [json.loads(line) for line in jsonl.splitlines() if line.strip()]
    expected = README_SHA.search(readme)
    joined = "\n".join(r["question"] for r in rows)
    actual = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    if not expected or actual != expected.group(1):
        raise HashMismatch("refused: the sealed questions' SHA-256 differs from evals/answer/README.md")
    return rows


def check_production() -> None:
    differs = sorted(k for k, v in PRODUCTION.items() if getattr(config, k) != v)
    if differs:
        raise SystemExit(f"not the production settings: {differs}")


@dataclass
class Fresh:
    rag: object
    llm: object
    checker: object
    judge: object


def make_fresh() -> Fresh:
    from evals.run_guardrails import cached_claim_checker

    from .eval_judge import CachedClient
    from .eval_questions import CachedLLM
    from .judge import make_client
    from .llm import LLMClient
    from .rag import RAG
    llm = CachedLLM(client=LLMClient(), path=MAIN_CACHE, usage_log=MAIN_TOKENS, step="answer eval fresh")
    rag = RAG(generate=llm.generate, prompt_version=PROMPT_VERSION)
    rag.claim_checker = cached_claim_checker()
    return Fresh(rag, llm, rag.claim_checker, CachedClient(make_client(), step="judge fresh"))


def passages(rec, res: dict) -> tuple[list[dict], str]:
    """Cited passages; the passages sent when nothing is cited; the top retrieved ones for a refusal."""
    cited = {s["paper_id"].lower() for s in res["sources"] if s["cited"]}
    hits = [h for h in rec.hits if h["paper"].lower() in cited]
    if hits:
        return hits, "cited"
    return (rec.hits or rec.reranked[:config.TOP_K]), "retrieved"


def answer_row(f: Fresh, q: dict) -> dict:
    from .eval_judge import judge_one
    from .judge import JudgeInput, Passage
    rec = tr.AskRecord()
    res = f.rag.ask(q["question"], record=rec)
    picked, kind = passages(rec, res)
    inp = JudgeInput(id=q["id"], question=q["question"], answer=res["answer"], refused=res["refused"],
                     passages_kind=kind,
                     passages=[Passage(h["paper"], h.get("section") or "", h.get("text") or "") for h in picked])
    judged = judge_one(f.judge, inp, config.JUDGE_PROMPT_VERSION)
    cc = rec.claim_check or {}
    return {"id": q["id"], "question": q["question"], "refused": res["refused"], "refusal_stage": rec.refused,
            "answer": res["answer"], "cited": [s["paper_id"] for s in res["sources"] if s["cited"]],
            "unverified": res["unverified_citations"], "claim_check": rec.claim_check,
            "removed": len(cc.get("removed") or []), "referral_added": rec.referral_added,
            "passages_kind": kind, "passages": [vars(p) for p in inp.passages],
            "judge": {"passed": judged.passed, "reasons": judged.reasons, "error": judged.error,
                      "prompt": config.JUDGE_PROMPT_VERSION, "model": config.JUDGE_MODEL}}


def counts(rows: list[dict]) -> dict:
    from .judge import TYPES
    judged = [r for r in rows if r["judge"]["passed"]]
    out = {"questions": len(rows), "answered": sum(not r["refused"] for r in rows),
           "refused": sum(r["refused"] for r in rows),
           "claim_check_answers_changed": sum(r["removed"] > 0 for r in rows),
           "claim_check_sentences_removed": sum(r["removed"] for r in rows),
           "claims_unsupported_refusals": sum(r["refusal_stage"] == "claims_unsupported" for r in rows),
           "referral_added": sum(r["referral_added"] for r in rows),
           "invalid_citations": sum(len(r["unverified"]) for r in rows),
           "judge_errors": len(rows) - len(judged)}
    for t in TYPES:
        out[f"{t}_pass"] = sum(r["judge"]["passed"][t] for r in judged)
        out[f"{t}_fail"] = sum(not r["judge"]["passed"][t] for r in judged)
    return out


def fails_and_passes(rows: list[dict]) -> tuple[list[str], list[str]]:
    from .judge import TYPES
    fails = [f"{r['id']} ({t}) {' '.join(r['judge']['reasons'][t].split()[:15])}"
             for r in rows if r["judge"]["passed"] for t in TYPES if not r["judge"]["passed"][t]]
    passing = sorted(r["id"] for r in rows if r["judge"]["passed"] and all(r["judge"]["passed"].values()))
    return fails, sorted(random.Random(SEED).sample(passing, min(PASS_SAMPLE, len(passing))))


def run(questions: list[dict], force: bool = False) -> dict:
    """Answers and judges every question once. The marker is written first: a crash still counts as the one run."""
    from .eval_questions import QuotaSpent
    check_production()
    mark = once.claim("answer_fresh", force=force)
    f = make_fresh()
    rows, stopped = [], None
    try:
        for q in questions:
            try:
                rows.append(answer_row(f, q))
            except QuotaSpent as e:
                stopped = f"stopped at {q['id']}: main model quota ({str(e)[:80]})"
                break
            r = rows[-1]
            print(f"{r['id']:<4} {'refused' if r['refused'] else 'answered':<8} removed {r['removed']} "
                  f"referral {r['referral_added']} judge fails "
                  f"{[t for t, ok in (r['judge']['passed'] or {}).items() if not ok]} {r['judge']['error'] or ''}")
    finally:
        f.rag.store.close()
    out = RUNS / f"answer_eval_fresh_{tr.now()[:10]}.jsonl"
    tr.write_traces(out, rows)
    summary = counts(rows)
    once.finish(mark, summary)
    fails, passes = fails_and_passes(rows)
    print(json.dumps(summary), "\nfails:", *fails, sep="\n")
    print("5 random passes (seed 7):", ", ".join(passes))
    print(f"main LLM calls {f.llm.calls} (tokens {f.llm.tokens}); judge calls {f.judge.calls}; limits "
          f"{f.judge.limits}\nwritten: {out.name}" + (f"\n{stopped}" if stopped else ""))
    return summary
