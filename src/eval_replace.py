"""B13: replace generated questions that do not test retrieval of training evidence.

    python -m src.eval_replace

A question is replaced if it is anchored in an introduction, methods or unknown section (background or procedure,
not findings), if its wording is about study methods or statistics (ABOUT_METHODS), or if reading it showed the
same problem (BY_READING). Each replacement comes from a results, discussion or abstract chunk of the same
(text_source, design) stratum, at most 2 questions per paper, through the same two LLM calls and filters as Part A,
and keeps the replaced question's ID and split. questions.jsonl is rewritten only when every replacement succeeded;
the log (IDs, old and new question and anchor, reason) goes to evals/retrieval/replacements.json.
"""
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field

from . import eval_questions as eq

KEEP_SECTIONS = ("results", "discussion", "abstract")
ABOUT_METHODS = re.compile(r"meta-?analys|statistic|effect sizes?|\bstudies\b|\bgroups?\b", re.I)
BY_READING = {
    "G025": "asks about the paper's stated limitation, not about training",
    "G058": "asks about a sensitivity analysis (leaving out an outlier study)",
    "G066": "asks whether a measurement reflects swelling: a measurement question in heavy jargon",
    "G070": "about IGF-1 and the brain, not training (spot check: bad)",
}
REPLACEMENTS = eq.REPLACEMENTS


@dataclass
class Picker:
    """Walks one queue of candidate chunks per stratum, keeping the per-paper cap across the whole set."""
    chunks: list[dict]
    llm: eq.CachedLLM
    per_paper: Counter
    used_anchors: set[str]
    queues: dict = field(default_factory=dict)
    dropped: int = 0

    def queue(self, stratum: tuple[str, str]):
        if stratum not in self.queues:
            pool = [c for c in self.chunks if (c["text_source"], c["design"]) == stratum
                    and c["section"] in KEEP_SECTIONS
                    and eq.anchor(c["paper"], c["section"], c["position"]) not in self.used_anchors]
            rng = random.Random(f"{eq.SEED}:{'/'.join(stratum)}")
            self.queues[stratum] = iter(eq.stratum_queue(pool, rng))
        return self.queues[stratum]

    def pick(self, stratum: tuple[str, str]) -> tuple[dict, str] | None:
        for chunk in self.queue(stratum):
            if self.per_paper[chunk["paper"]] >= eq.PER_PAPER:
                continue
            question = eq.make_question(self.llm, chunk)
            if question is None or ABOUT_METHODS.search(question):
                self.dropped += 1
                continue
            self.per_paper[chunk["paper"]] += 1
            return chunk, question
        return None


def replace_reason(row: dict) -> str | None:
    if row["section"] not in KEEP_SECTIONS:
        return f"anchored in {row['section']}"
    if ABOUT_METHODS.search(row["question"]):
        return "about study methods or statistics (wording rule)"
    return BY_READING.get(row["id"])


def new_row(old: dict, chunk: dict, question: str) -> dict:
    return {"id": old["id"], "question": question, "paper_id": chunk["paper"], "section": chunk["section"],
            "position": chunk["position"], "text_source": chunk["text_source"], "design": chunk["design"],
            "anchor": eq.anchor(chunk["paper"], chunk["section"], chunk["position"]), "split": old["split"]}


def replace_all(rows: list[dict], chunks: list[dict], llm: eq.CachedLLM) -> tuple[list[dict], list[dict], int]:
    """(new question set, replacement log, dropped drafts). Raises RuntimeError if a stratum runs out."""
    reasons = {r["id"]: why for r in rows if (why := replace_reason(r))}
    kept = Counter(r["paper_id"] for r in rows if r["id"] not in reasons)
    picker = Picker(chunks, llm, kept, {r["anchor"] for r in rows})
    out, log = [], []
    for row in rows:
        if row["id"] not in reasons:
            out.append(row)
            continue
        picked = picker.pick((row["text_source"], row["design"]))
        if picked is None:
            raise RuntimeError(f"no replacement left in stratum {row['text_source']}/{row['design']} for {row['id']}")
        fresh = new_row(row, *picked)
        out.append(fresh)
        log.append({"id": row["id"], "split": row["split"], "reason": reasons[row["id"]],
                    "old_question": row["question"], "old_anchor": row["anchor"],
                    "new_question": fresh["question"], "new_anchor": fresh["anchor"]})
    return out, log, picker.dropped


def main() -> None:
    rows = eq.read_jsonl(eq.QUESTIONS)
    if REPLACEMENTS.is_file():
        print("replacements.json exists: B13 already applied; delete it and restore questions.jsonl to redo.")
        return
    llm = eq.CachedLLM()
    try:
        new, log, dropped = replace_all(rows, eq.load_chunks(), llm)
    except eq.QuotaSpent as e:
        print(f"Stopped: LLM quota or rate limit ({e}). questions.jsonl unchanged; progress is cached.",
              file=sys.stderr)
        raise SystemExit(2)
    eq.write_jsonl(eq.QUESTIONS, new)
    REPLACEMENTS.write_text(json.dumps({"dropped_drafts": dropped, "llm_calls": llm.calls, "tokens": llm.tokens,
                                        "replaced": log}, indent=2, ensure_ascii=False) + "\n")
    print(f"replaced {len(log)} ({Counter(x['split'] for x in log)}), dropped drafts {dropped}; "
          f"LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens}")


if __name__ == "__main__":
    main()
