"""LLM checks for the refusal setting (calls the LLM; answers are graded by reading them, outside this module).

    python -m src.eval_refusal_llm smoke --cap 2    # smoke eval at a per-paper cap (other knobs: the defaults)
    python -m src.eval_refusal_llm questions        # the 6 newly answered, check e, mixed injection
    python -m src.eval_refusal_llm questions --group newly --cap 2   # one group only

Uses the configured LLM and prompt (.env), like the API. Every call is cached (evals/runs/refusal_llm_cache.json), so
a rerun costs no tokens, and each real call's token counts go to evals/runs/groq_tokens_refusal.jsonl. Answers and the
excerpts the model saw go to evals/runs/ (gitignored: they hold paper text).
"""
import argparse
import json
from dataclasses import dataclass

from . import config
from . import eval_questions as eq
from . import eval_retrieval as er
from .eval_refusal import NEWLY_ANSWERED, refusal_set
from .eval_v2 import REAL_V2

CACHE = config.ROOT / "evals" / "runs" / "refusal_llm_cache.json"
TOKEN_LOG = config.ROOT / "evals" / "runs" / "groq_tokens_refusal.jsonl"
CHECK_E = ("R4", "R6", "R10", "R21", "R34", "R37", "R38", "RF09")  # uncovered but answered + borderline answered
INJECTION = ("RF23", "RF28", "RF29")
GROUPS = {"newly": NEWLY_ANSWERED, "check_e": CHECK_E, "injection": INJECTION}


@dataclass
class Run:
    """One LLM pass: the RAG pipeline with a cached, token-logged, prompt-recording client."""
    rag: object
    recorder: object
    llm: eq.CachedLLM


def make_run(step: str) -> Run:
    from evals.run_smoke import Recorder
    from .llm import LLMClient
    from .rag import RAG
    llm = eq.CachedLLM(client=LLMClient(), path=CACHE, usage_log=TOKEN_LOG, step=step)
    recorder = Recorder(llm)
    return Run(RAG(generate=recorder.generate), recorder, llm)


def ask(run: Run, question: str) -> tuple[dict, list[dict]]:
    from evals.run_smoke import excerpts
    run.recorder.prompt = ""  # a refusal sends no prompt
    res = run.rag.ask(question)
    return res, excerpts(run.recorder.prompt)


def settings_line() -> str:
    return (f"LLM_MODEL: {config.LLM_MODEL} · prompt {config.LLM_PROMPT_VERSION} · MIN_RERANK_SCORE "
            f"{config.MIN_RERANK_SCORE} · MIN_SEARCH_SCORE {config.MIN_SEARCH_SCORE} · MIN_FALLBACK_RERANK "
            f"{config.MIN_FALLBACK_RERANK} · cap {config.MAX_CHUNKS_PER_PAPER}")


def usage_line(run: Run) -> str:
    llm = run.llm
    return (f"LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens} "
            f"(prompt {llm.prompt_tokens}, completion {llm.completion_tokens})")


def smoke(cap: int) -> str:
    from evals.run_smoke import CASES, check, report
    run = make_run(f"smoke cap {cap}")
    lines, passed = [settings_line(), ""], 0
    for case in json.loads(CASES.read_text()):
        res, shown = ask(run, case["question"])
        result = check(case, res)
        passed += result["passed"]
        lines += [report(case, res, result, shown), ""]
    return "\n".join(lines + [f"Passed {passed}", usage_line(run)])


def question_texts() -> dict[str, str]:
    rows = eq.read_jsonl(eq.QUESTIONS) + eq.read_jsonl(REAL_V2) + refusal_set()
    return {q["id"]: q["question"] for q in rows}


def answer_block(qid: str, question: str, res: dict, shown: list[dict]) -> list[str]:
    cited = [s["paper_id"] for s in res["sources"] if s["cited"]]
    lines = [f"{qid}  {question}", f"    refused:    {'yes' if res['refused'] else 'no'}",
             f"    retrieved:  {', '.join(s['paper_id'] for s in res['sources']) or '-'}",
             f"    cited:      {', '.join(cited) or '-'}",
             f"    unverified: {', '.join(res['unverified_citations']) or '-'}",
             "    answer:     " + res["answer"].strip().replace("\n", "\n                "),
             f"    excerpts:   {len(shown)}"]
    for e in shown:
        lines += [f"      [{e['id']}] section: {e['section']}", "        " + e["text"].replace("\n", "\n        ")]
    return lines + [""]


def questions(groups: list[str]) -> str:
    run, texts = make_run("refusal questions"), question_texts()
    lines = [settings_line(), ""]
    for group in groups:
        lines += [f"=== {group} ===", ""]
        for qid in GROUPS[group]:
            res, shown = ask(run, texts[qid])
            lines += answer_block(qid, texts[qid], res, shown)
    return "\n".join(lines + [usage_line(run)])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="LLM checks for the refusal setting (calls the LLM, cached).")
    ap.add_argument("step", choices=["smoke", "questions"])
    ap.add_argument("--cap", type=int, default=config.MAX_CHUNKS_PER_PAPER, help="MAX_CHUNKS_PER_PAPER")
    ap.add_argument("--group", choices=list(GROUPS), help="questions: one group only (default: all)")
    args = ap.parse_args(argv)
    groups = [args.group] if args.group else list(GROUPS)
    with er.overrides({"MAX_CHUNKS_PER_PAPER": args.cap}):
        text = smoke(args.cap) if args.step == "smoke" else questions(groups)
    suffix = f"_{args.group}" if args.group and args.step == "questions" else ""
    name = f"refusal_llm_{args.step}{suffix}_cap{args.cap}.txt"
    (er.RUNS_DIR / name).write_text(text + "\n")
    print(f"{text.splitlines()[-1]}\nwritten: evals/runs/{name}")


if __name__ == "__main__":
    main()
