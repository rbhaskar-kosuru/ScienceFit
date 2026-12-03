"""Question sets v2 for the retrieval eval (evals/retrieval/).

    python -m src.eval_v2 review         # R1-R50 -> real_questions_v2.jsonl; LLM candidates for R11-R50 -> gold_review_v2.md
    python -m src.eval_v2 heldout        # 20 new held-out questions -> heldout_v2.jsonl (not run until asked)
    python -m src.eval_v2 apply-review   # after ticking gold_review_v2.md: gold -> real_questions_v2.jsonl
    python -m src.eval_v2 replace-heldout H001 H009   # swap held-out questions, same stratum, ID and split kept

v2 = v1's R1-R10 (gold unchanged) + Bhaskar's R11-R50, word for word. Candidates come from corpus v1 only, by the
same prompt and paper batches as the v1 review (questions sent 10 at a time, the size of the v1 call). Held-out v2
uses the same two-call generator and filters as questions.jsonl, plus the B13 checks (results / discussion /
abstract chunks only, no study-methods wording), no anchor or question shared with the existing 80, at most
PER_PAPER questions per paper over both sets, and papers without a question first.

Every LLM call is cached (a rerun costs no tokens) and logged with its token counts to evals/runs/ (TOKEN_LOG).
Committed files hold questions, paper IDs, titles and anchors, never chunk or abstract text.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import config
from . import eval_questions as eq
from .eval_replace import ABOUT_METHODS, KEEP_SECTIONS

REAL_V1 = eq.REAL_QUESTIONS
REAL_V2 = eq.EVAL_DIR / "real_questions_v2.jsonl"
GOLD_REVIEW_V2 = eq.EVAL_DIR / "gold_review_v2.md"
HELDOUT_V2 = eq.EVAL_DIR / "heldout_v2.jsonl"
TOKEN_LOG = config.ROOT / "evals" / "runs" / "groq_tokens_paragraph_chunks.jsonl"
QUESTION_GROUP = 10   # questions per candidate call: the v1 review's size, keeps each answer small
N_HELDOUT = 20
HELDOUT_SEED = f"{eq.SEED}:heldout_v2"
HELDOUT_REPLACEMENTS = eq.EVAL_DIR / "heldout_v2_replacements.json"
# "they"/"them"/"their" in a generated question pointed at the study's authors (H001, H009): replacements skip it
POINTS_AT_THEM = re.compile(r"\b(?:they|them|their)\b", re.I)

# Bhaskar's own words: copied character for character (spacing and capitals included). Do not edit.
NEW_REAL = [
    "Is it really important to train to failure for best muscle hypertrophy?",
    "Can I start high-rep strength training for my parents who are older?",
    "What age will be the best to start lifting weights?",
    "Can we make a 3-year-old kid start lifting weights?",
    "Is training legs thrice a week better than twice a week?",
    "If I'm lifting heavy, does range of motion really matter?",
    "If I'm taking protein only 1 g per 1 kg of body weight, but my strength training is consistent, can I still see "
    "results?",
    "If I'm skinny fat and I have belly fat and love handles, does strength training help, or should I do cardio?",
    "For biceps, bicep curls or hammer curls: which one builds more thickness?",
    "Do women get bulky if they lift weights?",
    "Can women lift weights during periods?",
    "If I'm bulking but I do ab exercises, can I lose belly fat?",
    "Should I take protein before my workout or after the workout?",
    "I don't have machines in my gym. Can I still grow muscles using dumbbells?",
    "How long should I do a workout for better results?",
    "Do I need to follow a training program, or just lift weights randomly?",
    "Is it okay if I train after 10 pm?",
    "If I don't warm up before lifting weights, will I be injured?",
    "Is it okay if I don't have gym clothes to start lifting weights?",
    "I feel tired with my workouts. Should I stop them or continue?",
    "My body aches after a day of working out at the gym. Should I stop?",
    "Does functional training or strength training help my athletic performance?",
    "Does working out help with migraine?",
    "If I have diabetes, does strength training help reduce my blood sugar?",
    "My mom has diabetes. Should I tell her to do cardio or lift weights?",
    "Does cycling help build calves?",
    "Incline chest press or flat bench press: which one builds more upper chest?",
    "Do I need to take pre-workout before doing exercise?",
    "I eat rice and Greek yogurt before going to the gym. Is it fine?",
    "My ankles hurt if I do incline walking. Is it normal?",
    "What are the best exercises to slim down love handles?",
    "Best exercises to tone legs for girls ?",
    "My mom is losing balance when she walks. Should she start training because she's obese?",
    "How do I build myself without weights at home?",
    "Can you explain the correct form for bench press?",
    "Does taking zinc help if I'm lifting weights?",
    "Will I lose my hair if I take creatine monohydrate?",
    "Does velocity-based training really help my performance in cricket?",
    "What is blood flow restriction and How does it help with my training?",
    "If I have 5 reps in reserve, can I still build my muscle?",
]
FIRST_NEW = 11


# --- the v2 set ---

def new_rows() -> list[dict]:
    return [{"id": f"R{i}", "question": q} for i, q in enumerate(NEW_REAL, FIRST_NEW)]


def build_real_v2(v1_rows: list[dict], gold: dict[str, list[str]] | None = None) -> list[dict]:
    """v1 rows as they are (gold kept), then R11-R50 with the ticked gold if given; every row tagged set "v2"."""
    out = [{**r, "set": "v2"} for r in v1_rows]
    for q in new_rows():
        row = {**q, "set": "v2", "split": "real"}
        if gold is not None:
            papers = gold.get(q["id"], [])
            row |= {"gold": papers, "no_gold": not papers}
        out.append(row)
    return out


# --- review file ---

def candidate_lines(cands: list[dict], papers: dict[str, dict]) -> list[str]:
    if not cands:
        return ["- (no candidates)"]
    return [f"- [ ] {i}. {c['paper_id']} — {papers[c['paper_id']]['title']} — {c['reason']}"
            for i, c in enumerate(cands, 1)]


def write_review_v2(questions: list[dict], candidates: dict[str, list[dict]], papers: dict[str, dict]) -> str:
    """One block per question: heading, numbered candidates with empty boxes; one blank line between questions."""
    blocks = [["## " + f"{q['id']}: {q['question']}"] + candidate_lines(candidates.get(q["id"], []), papers)
              for q in questions]
    return "\n\n".join("\n".join(b) for b in blocks) + "\n"


V2_HEADING = re.compile(r"^## (R\d+):")
V2_TICK = re.compile(r"^- \[([ xX]?)\]\s*(?:\d+\.\s*)?([a-z][a-z0-9]*_\d{4}[a-z]?)\b")


def parse_review_v2(text: str) -> dict[str, list[str]]:
    """Ticked paper IDs per question. Accepts [x], [X], [ ] and []; a question with no ticks gets an empty list."""
    gold, current = {}, None
    for line in text.splitlines():
        if m := V2_HEADING.match(line):
            current = m.group(1)
            gold[current] = []
        elif line.startswith("## "):
            current = None
        elif current and (m := V2_TICK.match(line.strip())):
            if m.group(1).lower() == "x" and m.group(2) not in gold[current]:
                gold[current].append(m.group(2))
    return gold


def propose_in_groups(questions: list[dict], papers: dict, abstracts: dict, llm: eq.CachedLLM) -> dict:
    out = {}
    for g in range(0, len(questions), QUESTION_GROUP):
        out |= eq.propose_candidates(questions[g:g + QUESTION_GROUP], papers, abstracts, llm)
    return out


# --- held-out v2 ---

@dataclass
class Taken:
    """What the new set must not repeat: anchors, question texts, questions per paper (old and new)."""
    anchors: set
    texts: set
    per_paper: Counter

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "Taken":
        return cls({r["anchor"] for r in rows}, {norm(r["question"]) for r in rows},
                   Counter(r["paper_id"] for r in rows))

    def allows(self, chunk: dict) -> bool:
        return (self.per_paper[chunk["paper"]] < eq.PER_PAPER
                and eq.anchor(chunk["paper"], chunk["section"], chunk["position"]) not in self.anchors)

    def add(self, chunk: dict, question: str) -> None:
        self.anchors.add(eq.anchor(chunk["paper"], chunk["section"], chunk["position"]))
        self.texts.add(norm(question))
        self.per_paper[chunk["paper"]] += 1


def norm(question: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", question.lower()).split())


def heldout_queue(chunks: list[dict], taken: Taken, rng: random.Random) -> list[dict]:
    """Results / discussion / abstract chunks of one stratum, papers without a question first."""
    pool = [c for c in chunks if c["section"] in KEEP_SECTIONS and taken.allows(c)]
    queue = eq.stratum_queue(pool, rng)
    return sorted(queue, key=lambda c: taken.per_paper[c["paper"]] > 0)  # stable: keeps the shuffled order


def fresh_question(llm: eq.CachedLLM, chunk: dict, taken: Taken) -> str | None:
    question = eq.make_question(llm, chunk)
    if question is None or ABOUT_METHODS.search(question) or norm(question) in taken.texts:
        return None
    return question


def heldout_row(i: int, chunk: dict, question: str) -> dict:
    return {"id": f"H{i:03d}", "question": question, "paper_id": chunk["paper"], "section": chunk["section"],
            "position": chunk["position"], "text_source": chunk["text_source"], "design": chunk["design"],
            "anchor": eq.anchor(chunk["paper"], chunk["section"], chunk["position"]), "split": "heldout_v2",
            "set": "heldout_v2"}


def generate_heldout(chunks: list[dict], existing: list[dict], llm: eq.CachedLLM,
                     n: int = N_HELDOUT) -> tuple[list[dict], dict]:
    """n questions, stratified like questions.jsonl (quotas by papers per (text_source, design))."""
    rng, taken = random.Random(HELDOUT_SEED), Taken.from_rows(existing)
    strata = defaultdict(list)
    for c in chunks:
        strata[(c["text_source"], c["design"])].append(c)
    papers_per = Counter((p["text_source"], p["design"]) for p in eq.papers_from(chunks).values())
    want, rows, stats = eq.quotas(dict(papers_per), n), [], {"dropped": 0, "short_strata": {}}
    for stratum in sorted(want):
        got = 0
        for chunk in heldout_queue(strata[stratum], taken, rng):
            if got == want[stratum]:
                break
            if not taken.allows(chunk):
                continue
            question = fresh_question(llm, chunk, taken)
            if question is None:
                stats["dropped"] += 1
                continue
            taken.add(chunk, question)
            got += 1
            rows.append(heldout_row(len(rows) + 1, chunk, question))
        if got < want[stratum]:
            stats["short_strata"]["/".join(stratum)] = want[stratum] - got
    return rows, stats


@dataclass
class Swap:
    """Which held-out rows to replace, why, and anchors replaced in earlier rounds (never picked again)."""
    ids: list[str]
    reason: str
    retired: set


def replace_heldout(rows: list[dict], swap: Swap, chunks: list[dict], existing: list[dict],
                    llm: eq.CachedLLM) -> tuple[list[dict], list[dict]]:
    """Swap the listed rows for questions from the same stratum (same filters, no they/them/their wording), keeping
    ID and split. Raises RuntimeError if a stratum runs out."""
    ids = swap.ids
    kept = [r for r in rows if r["id"] not in ids]
    taken = Taken.from_rows(existing + kept)
    taken.anchors |= {r["anchor"] for r in rows if r["id"] in ids} | swap.retired
    rng = random.Random(f"{HELDOUT_SEED}:replace:{len(swap.retired)}")
    out, log = [], []
    for row in rows:
        if row["id"] not in ids:
            out.append(row)
            continue
        picked = pick_replacement(row, chunks, taken, llm, rng)
        if picked is None:
            raise RuntimeError(f"no replacement left in stratum {row['text_source']}/{row['design']} for {row['id']}")
        fresh = {**heldout_row(0, *picked), "id": row["id"]}
        out.append(fresh)
        log.append({"id": row["id"], "reason": swap.reason,
                    "old_question": row["question"], "old_anchor": row["anchor"],
                    "new_question": fresh["question"], "new_anchor": fresh["anchor"]})
    return out, log


def pick_replacement(row: dict, chunks: list[dict], taken: Taken, llm: eq.CachedLLM,
                     rng: random.Random) -> tuple[dict, str] | None:
    stratum = [c for c in chunks if (c["text_source"], c["design"]) == (row["text_source"], row["design"])]
    for chunk in heldout_queue(stratum, taken, rng):
        if not taken.allows(chunk):
            continue
        question = fresh_question(llm, chunk, taken)
        if question is not None and not POINTS_AT_THEM.search(question):
            taken.add(chunk, question)
            return chunk, question
    return None


# --- commands ---

def llm_for(step: str) -> eq.CachedLLM:
    return eq.CachedLLM(usage_log=TOKEN_LOG, step=step)


def report(step: str, llm: eq.CachedLLM, extra: str) -> None:
    print(f"{step}: {extra}; LLM calls {llm.calls}, cache hits {llm.hits}, tokens {llm.tokens} "
          f"(prompt {llm.prompt_tokens}, completion {llm.completion_tokens})")


def cmd_review() -> None:
    chunks = eq.load_chunks()
    papers = eq.papers_from(chunks)
    abstracts = {pid: eq.abstract_of(pid, chunks) for pid in papers}
    eq.write_jsonl(REAL_V2, build_real_v2(eq.read_jsonl(REAL_V1)))
    llm = llm_for("A3 candidates")
    candidates = propose_in_groups(new_rows(), papers, abstracts, llm)
    GOLD_REVIEW_V2.write_text(write_review_v2(new_rows(), candidates, papers))
    counts = {qid: len(c) for qid, c in candidates.items()}
    report("A3 candidates", llm, f"{sum(counts.values())} candidates for {len(counts)} questions {counts}")


def cmd_heldout() -> None:
    llm = llm_for("A4 heldout_v2")
    rows, stats = generate_heldout(eq.load_chunks(), eq.read_jsonl(eq.QUESTIONS), llm)
    if len(rows) < N_HELDOUT:
        print(f"only {len(rows)} questions; short strata: {stats['short_strata']}", file=sys.stderr)
    eq.write_jsonl(HELDOUT_V2, rows)
    report("A4 heldout_v2", llm, f"{len(rows)} questions, dropped drafts {stats['dropped']}")


def cmd_replace_heldout(ids: list[str], reason: str) -> None:
    rows = eq.read_jsonl(HELDOUT_V2)
    unknown = set(ids) - {r["id"] for r in rows}
    if not ids or unknown:
        raise SystemExit(f"give held-out IDs to replace; unknown: {sorted(unknown)}")
    history = json.loads(HELDOUT_REPLACEMENTS.read_text()) if HELDOUT_REPLACEMENTS.is_file() else {"rounds": []}
    retired = {x["old_anchor"] for r in history["rounds"] for x in r["replaced"]}
    llm = llm_for("B6 heldout_v2 replacements")
    new, log = replace_heldout(rows, Swap(ids, reason, retired), eq.load_chunks(), eq.read_jsonl(eq.QUESTIONS), llm)
    eq.write_jsonl(HELDOUT_V2, new)
    history["rounds"].append({"llm_calls": llm.calls, "tokens": llm.tokens, "replaced": log})
    HELDOUT_REPLACEMENTS.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n")
    report("B6 heldout_v2 replacements", llm, f"replaced {[x['id'] for x in log]}")


def cmd_apply_review() -> None:
    gold = parse_review_v2(GOLD_REVIEW_V2.read_text())
    rows = build_real_v2(eq.read_jsonl(REAL_V1), gold)
    eq.write_jsonl(REAL_V2, rows)
    scorable = [r["id"] for r in rows if r.get("gold")]
    no_gold = [r["id"] for r in rows if not r.get("gold")]
    print(f"v2: {len(rows)} questions, scorable {len(scorable)}, no_gold {len(no_gold)} ({', '.join(no_gold) or '-'})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the v2 retrieval-eval question sets.")
    ap.add_argument("step", choices=["review", "heldout", "apply-review", "replace-heldout"])
    ap.add_argument("ids", nargs="*", help="replace-heldout: the held-out IDs to swap, e.g. H001 H009")
    ap.add_argument("--reason", default="question points at the study (they/them/their wording)",
                    help="replace-heldout: why, for the log")
    args = ap.parse_args(argv)
    try:
        if args.step == "replace-heldout":
            cmd_replace_heldout(args.ids, args.reason)
        else:
            {"review": cmd_review, "heldout": cmd_heldout, "apply-review": cmd_apply_review}[args.step]()
    except eq.QuotaSpent as e:
        print(f"Stopped: LLM quota or rate limit ({e}). Progress is cached; run the same command again later.",
              file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
