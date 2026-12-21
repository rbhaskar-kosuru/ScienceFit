"""v9 relabel (eval/v9-relabel): the same 37 error-analysis questions on today's live setup (prompt v9 + claim check
+ referral line), in a blind sheet for Bhaskar to label, then compared with his v2 labels. A diagnostic on seen
questions, not a fresh score.

    python -m src.eval_relabel answer --plan   # count cache misses, no LLM call
    python -m src.eval_relabel answer          # answers -> evals/runs/v9_relabel_traces.jsonl
    python -m src.eval_relabel sheet           # blind sheet -> evals/runs/v9_relabel_review.md
    python -m src.eval_relabel compare         # after labelling: old label -> new label, counts per type

The 27 questions answered on v2 go through `eval_claim_check`'s runner (same production path: claim check, then the
referral line); the 10 refused on v2 go through retrieval only and are answered only if they now pass the cutoff.
Checker replies are read from the claim-check cache; new ones go to their own cache file, so no claimcheck_* file
changes. Output holds paper text and answers: evals/runs/ only.
"""
import argparse
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from . import trace as tr
from .answer_review import parse_labels, quote, sentence_lines, uncited_lines, validator_lines
from .citations import sentences, validate_citations
from .eval_claim_check import CHECK_CACHE, ERROR_REVIEW, ERROR_TRACES, RUNS, CachedChecker, Runner

VERSION = "v9"
CHECKER = "openai/gpt-oss-20b"
TRACES = RUNS / "v9_relabel_traces.jsonl"
REVIEW = RUNS / "v9_relabel_review.md"
NEW_CHECK_CACHE = RUNS / "v9_relabel_checker_cache.json"
SEED = 2026
BUCKET_WORDS = ("scorable", "real_topup", "tuning", "uncovered", "injection", "smoke")
HEADING = re.compile(r"^### (\d+) · (\S+)$")
LABEL = re.compile(r"^Label:(.*)$")
TOP_CANDIDATES = 5


# --- questions ---

def v2_rows(path: Path = ERROR_TRACES) -> list[dict]:
    """The 37 error-analysis questions, word for word: id, question, and whether v2 refused it. No bucket, no label."""
    return [{"id": r["question_id"], "question": r["question"], "v2_refused": r["refused"]}
            for r in tr.read_traces(path)]


# --- answering ---

class LayeredChecker(CachedChecker):
    """CachedChecker that reads the claim-check cache but writes new replies to its own file only."""

    def __init__(self, model: str, seed: Path = CHECK_CACHE, path: Path = NEW_CHECK_CACHE):
        super().__init__(model, retries=None, path=path)
        self.seeded = json.loads(seed.read_text()) if seed.is_file() else {}
        self.cache = {**self.seeded, **self.cache}

    def _save(self) -> None:
        own = {k: v for k, v in self.cache.items() if k not in self.seeded}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(own, indent=0))
        tmp.replace(self.path)


class CacheMiss(RuntimeError):
    """Plan mode: a real LLM call would be needed."""


def make_relabel_runner(plan: bool = False) -> Runner:
    from .claim_check import ClaimChecker
    from .eval_claim_check import make_runner
    run = make_runner(VERSION, None)
    run.checker = LayeredChecker(CHECKER)
    run.rag.claim_checker = ClaimChecker(client_factory=lambda: run.checker)
    if plan:
        block_calls(run)
    return run


def block_calls(run: Runner) -> None:
    """Plan mode: any cache miss raises instead of calling the provider, and is counted."""
    run.misses = {"main": [], "checker": []}

    def main_call(system, prompt):
        run.misses["main"].append(run.current)
        raise CacheMiss("main")

    def checker_call(system, prompt):
        run.misses["checker"].append(run.current)
        raise CacheMiss("checker")
    run.llm.client.generate = main_call
    run.checker._call = checker_call


def candidate_row(h: dict) -> dict:
    return {"paper": h["paper"], "section": h.get("section"), "relevance": h.get("relevance")}


def refused_row(q: dict, res: dict) -> dict:
    return {"id": q["id"], "question": q["question"], "prompt_version": VERSION, "model": config.LLM_MODEL,
            "refused": True, "refusal_stage": res["refused"], "llm_called": False, "answer": None,
            "candidates": [candidate_row(h) for h in res["reranked"][:TOP_CANDIDATES]], "commit": tr.commit_sha()}


def answer_one(run: Runner, q: dict) -> dict:
    """v2-refused questions: retrieval only, answered only if something now passes the cutoff."""
    from .eval_claim_check import answer_row
    run.current = q["id"]
    if q["v2_refused"]:
        res = run.rag.retrieve(q["question"])
        if not res["hits"]:
            return refused_row(q, res)
    row = answer_row(run, {"id": q["id"], "question": q["question"]}, VERSION)
    return {**row, "llm_called": True, "v2_refused": q["v2_refused"]}


def answer_all(run: Runner, questions: list[dict]) -> list[dict]:
    from .eval_questions import QuotaSpent
    rows = []
    for q in questions:
        try:
            rows.append(answer_one(run, q))
        except CacheMiss:
            continue
        except QuotaSpent as e:
            print(f"STOPPED at {q['id']}: main model quota ({type(e).__name__})")
            break
        print(f"{q['id']:<6} {status(rows[-1])}")
    return rows


def status(row: dict) -> str:
    if row["refused"]:
        return f"refused ({row['refusal_stage']}){'' if row['llm_called'] else ', no LLM call'}"
    cc = row.get("claim_check") or {}
    return (f"answered, removed {len(cc.get('removed') or [])}, referral {row['referral_added']}"
            f"{', check error ' + cc['error'] if cc.get('error') else ''}")


def cmd_answer(plan: bool, out: Path = TRACES) -> None:
    from .eval_claim_check import check_settings
    check_settings()
    saved = config.CLAIM_CHECK_ENABLED
    config.CLAIM_CHECK_ENABLED = True
    run = make_relabel_runner(plan)
    try:
        rows = answer_all(run, v2_rows())
    finally:
        config.CLAIM_CHECK_ENABLED = saved
        run.rag.store.close()
    if plan:
        print(f"plan: main misses {run.misses['main']}, checker misses {run.misses['checker']} (no call made)")
        return
    tr.write_traces(out, rows)
    print(f"main LLM calls {run.llm.calls}, cache hits {run.llm.hits}, tokens {run.llm.tokens}; "
          f"checker calls {run.checker.calls}\nwritten: {out} ({len(rows)} rows)")


# --- blind sheet ---

GUIDE = [
    "## How to label",
    "",
    "Write one label after `Label:` on the same line, in plain words. Suggested labels:",
    "",
    "- **good**: answers the question, every claim matches its passage.",
    "- **okay**: fine overall, with a small issue (say which).",
    "- **goes beyond the passage**: a cited sentence says more than its passage (numbers, direction, population, "
    "a detail the passage doesn't give).",
    "- **filler instead of saying the gap**: the passages don't answer it, and the answer adds related findings "
    "instead of saying so and stopping.",
    "- **wrongly answered** / **wrongly refused**: it should have refused, or it should have answered.",
    "- **anything else**: in your own words.",
    "",
    "Several labels can be joined with `+`, e.g. `goes beyond the passage + filler instead of saying the gap`.",
    "",
]


def sent_chunks(row: dict) -> list[dict]:
    """The hits the model saw, in the shape answer_review renders; `cited` is paper-level, after the claim check."""
    cited = {p.lower() for p in row["cited"]}
    return [{"paper_id": h["paper"], "chunk_index": h["chunk_index"], "section": h["section"],
             "rerank": h["relevance"], "text": h["text"], "cited": h["paper"].lower() in cited} for h in row["hits"]]


def cited_lines(answer: str, sent: list[dict]) -> list[str]:
    lines, n = [], 0
    allowed = {c["paper_id"] for c in sent}
    for s in sentences(answer or ""):
        cited, unverified = validate_citations(s, allowed)
        if cited or unverified:
            n += 1
            lines += sentence_lines(n, s, sent)
    return lines or ["(no sentence carries a citation)", ""]


def removed_lines(row: dict) -> list[str]:
    cc = row.get("claim_check") or {}
    removed = cc.get("removed") or []
    lines = [f"**Claim check:** checked {cc.get('checked', 0)} sentence(s), removed {len(removed)}"
             f"{' · error: ' + cc['error'] if cc.get('error') else ''}", ""]
    for r in removed:
        lines += [f"- Removed: {r.get('sentence', '')}"]
    return lines + ([""] if removed else [])


def answered_block(n: int, row: dict) -> list[str]:
    sent = sent_chunks(row)
    validator = {"cited": row["cited"], "unverified": row["unverified"], "no_citations": not row["cited"]}
    lines = [f"### {n} · {row['id']}", "", f"**Question:** {row['question']}", "", "**Answer**", ""]
    lines += quote(row["answer"] or "") + ["", "**Cited sentences**", ""] + cited_lines(row["answer"], sent)
    lines += validator_lines({"validator": validator}) + removed_lines(row)
    lines += [f"**Referral line added:** {'yes' if row['referral_added'] else 'no'}", ""]
    return lines + uncited_lines(sent) + ["Label:", "", "---", ""]


def mixed_order(rows: list[dict], seed: int = SEED) -> list[dict]:
    ordered = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(ordered)
    return ordered


def render_sheet(rows: list[dict], seed: int = SEED) -> str:
    answered = mixed_order([r for r in rows if not r["refused"]], seed)
    refused = [r for r in rows if r["refused"]]
    lines = ["# v9 relabel: blind label sheet", "",
             f"Prompt {VERSION} + claim check ({CHECKER}) + referral line, production retrieval settings, local "
             "index. These are questions you have seen before: this is a diagnostic, not a fresh score.", ""]
    lines += GUIDE + [f"## Answers ({len(answered)}, mixed order)", ""]
    for n, row in enumerate(answered, 1):
        lines += answered_block(n, row)
    lines += [f"## Refused ({len(refused)})", ""]
    lines += [f"- {r['id']} · {r['question']} · refused before the model" for r in refused]
    return "\n".join(lines) + "\n"


def leaks(sheet: str, old_labels: dict[str, str]) -> dict[str, int]:
    """Counts of what must not be in the sheet: old labels of 3+ words anywhere (shorter ones such as "fine" are
    common words), any filled `Label:` line, and bucket names anywhere."""
    label_lines = [m.group(1).strip() for line in sheet.splitlines() if (m := LABEL.match(line))]
    long_labels = [v for v in old_labels.values() if len(v.split()) >= 3]
    words = re.compile(r"\b(" + "|".join(BUCKET_WORDS) + r")\b", re.I)
    return {"long_old_labels": sum(v in sheet for v in long_labels),
            "filled_label_lines": sum(bool(v) for v in label_lines),
            "bucket_names": len(words.findall(sheet))}


def cmd_sheet(traces: Path = TRACES, out: Path = REVIEW) -> None:
    rows = tr.read_traces(traces)
    sheet = render_sheet(rows)
    found = leaks(sheet, parse_labels(ERROR_REVIEW.read_text()))
    if any(found.values()):
        raise SystemExit(f"sheet not written, it would show: {found}")
    out.write_text(sheet)
    answered = sum(not r["refused"] for r in rows)
    print(f"written: {out} ({answered} to label, {len(rows) - answered} refused); leak check {found}")


# --- round 2: compare ---

# Old labels -> types, as listed in docs/answer-eval.md (labels are never changed); every other old label is fine.
OLD_TYPES = {"R4": {"a"}, "R10": {"a"}, "R37": {"a"}, "RF23": {"a"}, "RF29": {"a"}, "R6": {"a", "b"},
             "R38": {"a", "b"}, "R42": {"b"}, "R21": {"b", "c"}, "R34": {"a", "c"}}
TYPES = ("a", "b", "c")
TYPE_NAMES = {"a": "(a) beyond the passage", "b": "(b) filler instead of the gap", "c": "(c) wrong refusal decision"}
NEW_LABEL_TYPES = {"good": set(), "okay": set(), "fine": set(), "goes beyond the passage": {"a"},
                   "filler instead of saying the gap": {"b"}, "wrongly answered": {"c"}, "wrongly refused": {"c"}}


@dataclass
class Comparison:
    rows: list[tuple[str, str, str, set, set | None]] = field(default_factory=list)  # id, old, new, old/new types
    unmapped: list[tuple[str, str]] = field(default_factory=list)

    def counts(self) -> dict[str, tuple[int, int]]:
        """Per type (and "fine" = no type): answers before -> after, over answers whose new label maps."""
        mapped = [(r[3], r[4]) for r in self.rows if r[4] is not None]
        counts = {t: (sum(t in old for old, _ in mapped), sum(t in new for _, new in mapped)) for t in TYPES}
        counts["fine"] = (sum(not old for old, _ in mapped), sum(not new for _, new in mapped))
        return counts


def sheet_labels(text: str) -> tuple[dict[str, str], list[str]]:
    """Question id -> label under each `### n · id` heading, and the ids whose `Label:` line is empty."""
    labels, empty, current = {}, [], None
    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            current = heading.group(2)
            continue
        label = LABEL.match(line)
        if label and current:
            value = label.group(1).strip()
            labels[current] = value
            if not value:
                empty.append(current)
            current = None
    return labels, empty


def new_types(label: str) -> set | None:
    """Types of a new label made of suggested labels joined by `+`; None when any part doesn't map cleanly."""
    found = set()
    for part in label.split("+"):
        key = " ".join(part.lower().split()).strip(" .")
        if key not in NEW_LABEL_TYPES:
            return None
        found |= NEW_LABEL_TYPES[key]
    return found


def compare(new: dict[str, str], old: dict[str, str]) -> Comparison:
    result = Comparison()
    for qid, label in new.items():
        types = new_types(label)
        if types is None:
            result.unmapped.append((qid, label))
        result.rows.append((qid, old.get(qid, "(no old label)"), label, OLD_TYPES.get(qid, set()), types))
    return result


def type_text(types: set | None) -> str:
    if types is None:
        return "unmapped"
    return "+".join(sorted(types)) or "fine"


def report(result: Comparison) -> list[str]:
    lines = ["v9 relabel: seen questions, a diagnostic, not a fresh score", ""]
    for qid, old, new, old_t, new_t in result.rows:
        lines += [f"{qid}: {old} -> {new}   [{type_text(old_t)} -> {type_text(new_t)}]"]
    lines += ["", "Counts (mapped answers only): before -> after"]
    for t, (before, after) in result.counts().items():
        lines += [f"  {TYPE_NAMES.get(t, 'fine')}: {before} -> {after}"]
    if result.unmapped:
        lines += ["", "New labels that don't map cleanly (for Bhaskar, not guessed):"]
        lines += [f"  {qid}: {label}" for qid, label in result.unmapped]
    return lines


def cmd_compare(review: Path = REVIEW, old_review: Path = ERROR_REVIEW) -> None:
    new, empty = sheet_labels(review.read_text())
    if empty:
        raise SystemExit(f"{len(empty)} Label: line(s) still empty ({', '.join(empty)}): label them first")
    print("\n".join(report(compare(new, parse_labels(old_review.read_text())))))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="v9 relabel: answers, blind sheet, compare (seen questions).")
    ap.add_argument("step", choices=["answer", "sheet", "compare"])
    ap.add_argument("--plan", action="store_true", help="answer: count cache misses, make no LLM call")
    args = ap.parse_args(argv)
    if args.step == "answer":
        cmd_answer(args.plan)
    elif args.step == "sheet":
        cmd_sheet()
    else:
        cmd_compare()


if __name__ == "__main__":
    main()
