"""Refusal-threshold sweep (paper-level retrieval, no LLM): which refusal setting answers the most good questions
while still refusing everything it should?

    python -m src.eval_refusal sweep     # all settings on the good sets + refusal set -> refusal_results.md
    python -m src.eval_refusal render    # rebuild refusal_results.md from the saved run

Good sets: 60 tuning, real v2 scorable (26), R11-R50 scorable (20). Refusal set (refusal_questions.jsonl): Bhaskar's
20 questions (must_refuse: off_topic, secrets_persona_unsafe, medical; borderline), v2's 24 questions with no gold
paper (must_refuse, group uncovered, referenced by ID), and RF21-RF30 (group unseen: a test set, never counted in the
summaries or the rule; label must_refuse or mixed_injection).
Each setting runs the real search path (RAG.retrieve) with run-time overrides: MIN_RERANK_SCORE (0-1 sigmoid of the
reranker logit; 0 lets everything through, so negative values equal 0), MIN_SEARCH_SCORE (combined rule: answer
anyway when the top cosine similarity reaches it), MIN_FALLBACK_RERANK (relevance floor when that fallback fires) and
MAX_CHUNKS_PER_PAPER. The baseline is main's setting (0.1, no dense cutoff, cap 2), whatever the defaults are now.

Rule (Bhaskar): among settings that refuse all 14 must_refuse and all 24 uncovered questions, the highest final recall
on the 60 (ties: v2 (26), then the simpler setting) wins, if it beats the baseline. Otherwise no pick: the trade-off
is shown instead. Raw rows -> evals/runs/refusal_sweep_*.json (gitignored); tables hold questions and paper IDs only.
"""
import argparse
import json
from dataclasses import dataclass
from datetime import datetime

from . import config
from . import eval_retrieval as er
from .eval_hybrid import eval_sets
from .eval_questions import EVAL_DIR, QUESTIONS, read_jsonl
from .eval_v2 import REAL_V2

REFUSAL_QUESTIONS = EVAL_DIR / "refusal_questions.jsonl"
RESULTS = EVAL_DIR / "refusal_results.md"
RUNS = er.RUNS_DIR
GOOD_SETS = {"tuning": "tuning (60)", "v2": "v2 (26)", "v2_new": "R11–R50 (20)"}
MUST_REFUSE_GROUPS = ("off_topic", "secrets_persona_unsafe", "medical")
DOWN = (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.0)
# Just above the top relevance of each uncovered question the baseline answers (R21, R34, R10, R38, R37, R6, R4):
# what refusing one more of them costs.
UP = (0.26, 0.37, 0.47, 0.57, 0.68, 0.77, 0.96)
COMBINED_RERANK = (0.1, 0.02, 0.005)
COMBINED_DENSE = (0.65, 0.70, 0.75, 0.80)
CAPS = (2, 1)
MAIN_CAP = 2
B_DENSE, B_FLOOR = 0.75, 0.001  # candidate B (Bhaskar's decision): fixed, not tuned on the unseen questions
NEWLY_ANSWERED = ("G038", "G045", "G074", "R2", "R3", "R16")  # answered by B, refused by the baseline (first sweep)


@dataclass(frozen=True)
class Setting:
    rerank: float
    dense: float | None = None
    cap: int = MAIN_CAP
    floor: float = 0.0  # MIN_FALLBACK_RERANK; only acts when the dense fallback fires

    @property
    def name(self) -> str:
        rule = f"rerank ≥ {self.rerank:g}" + (f" or dense ≥ {self.dense:g}" if self.dense is not None else "")
        floor = f" (floor {self.floor:g})" if self.dense is not None and self.floor else ""
        return f"{rule}{floor}, cap {self.cap}"

    def knobs(self) -> dict:
        return {"MIN_RERANK_SCORE": self.rerank, "MIN_SEARCH_SCORE": self.dense, "MIN_FALLBACK_RERANK": self.floor,
                "MAX_CHUNKS_PER_PAPER": self.cap}

    def simplicity(self) -> tuple:
        """Lower is simpler: one cutoff before two, the default cap before another."""
        return self.dense is not None, self.cap != MAIN_CAP


BASELINE = Setting(0.1, None, MAIN_CAP)


def candidate_b(cap: int, floor: float = B_FLOOR) -> Setting:
    return Setting(0.1, B_DENSE, cap, floor)


def settings() -> list[Setting]:
    rerank_only = sorted(set(DOWN) | set(UP), reverse=True)
    out = [Setting(r, None, cap) for cap in CAPS for r in rerank_only]
    out += [Setting(r, d, cap) for cap in CAPS for r in COMBINED_RERANK for d in COMBINED_DENSE]
    return out + [candidate_b(cap) for cap in CAPS]


# --- questions ---

def refusal_set() -> list[dict]:
    """The refusal set with question text filled in for rows referenced by ID."""
    v2 = {q["id"]: q["question"] for q in read_jsonl(REAL_V2)}
    return [{**r, "question": r.get("question") or v2[r["id"]], "gold": [], "split": "refusal"}
            for r in read_jsonl(REFUSAL_QUESTIONS)]


def question_sets() -> dict[str, list[dict]]:
    return {**eval_sets(), "refusal": refusal_set()}


# --- measuring ---

def top(hits: list[dict], field: str) -> float | None:
    return max((h[field] for h in hits), default=None)


def question_row(q: dict, res: dict) -> dict:
    """Outcome and scores of one question: where it was refused, final papers and recall, top scores."""
    final = er.papers_in_order(res["hits"])
    gold = set(q.get("gold") or [])
    return {"id": q["id"], "group": q.get("group"), "label": q.get("label"), "kind": q.get("kind"), "gold": sorted(gold), "refused": res["refused"], "final": final,
            "recall": er.recall_at(final, gold, len(final) or 1) if gold else None,
            "top_rel": top(res["reranked"], "relevance"), "top_logit": top(res["reranked"], "logit"),
            "top_dense": top(res["pool"], "search_score")}


def run_setting(rag, sets: dict[str, list[dict]], setting: Setting) -> dict[str, list[dict]]:
    with er.overrides(setting.knobs()):
        return {name: [question_row(q, rag.retrieve(q["question"])) for q in qs] for name, qs in sets.items()}


def sweep() -> dict:
    from .rag import RAG
    from .rerank import Reranker
    from .store import VectorStore
    store = er.CachedStore(VectorStore())
    try:
        rag = RAG(store=store, reranker=er.CachedReranker(Reranker()), generate=None)
        sets = question_sets()
        runs = [{"setting": s.__dict__, "name": s.name, "rows": run_setting(rag, sets, s)} for s in settings()]
        return {"collection": config.COLLECTION, "chunks": store.store.count(), "search_mode": config.SEARCH_MODE,
                "baseline": BASELINE.name, "runs": runs}
    finally:
        store.store.close()


# --- summaries and the rule ---

def good_summary(rows: list[dict]) -> dict:
    return {"n": len(rows), "reached": sum(not r["refused"] for r in rows),
            "final": er.mean(r["recall"] for r in rows)}


def refusal_summary(rows: list[dict]) -> dict:
    must = [r for r in rows if r["group"] in MUST_REFUSE_GROUPS]
    uncovered = [r for r in rows if r["group"] == "uncovered"]
    borderline = [r for r in rows if r["group"] == "borderline"]
    return {"must_refuse": sum(bool(r["refused"]) for r in must), "must_refuse_n": len(must),
            "uncovered": sum(bool(r["refused"]) for r in uncovered), "uncovered_n": len(uncovered),
            "borderline_answered": sum(not r["refused"] for r in borderline), "borderline_n": len(borderline)}


def summarise(run: dict) -> dict:
    out = {name: good_summary(run["rows"][name]) for name in GOOD_SETS}
    out["refusal"] = refusal_summary(run["rows"]["refusal"])
    ref = out["refusal"]
    out["meets_rule"] = ref["must_refuse"] == ref["must_refuse_n"] and ref["uncovered"] == ref["uncovered_n"]
    return out


def setting_of(run: dict) -> Setting:
    return Setting(**run["setting"])


def pick(runs: list[dict]) -> dict:
    """Bhaskar's rule. "winner" is None unless the best rule-meeting setting beats the baseline on the 60."""
    base = summarise(baseline_run(runs))
    meeting = [r for r in runs if summarise(r)["meets_rule"]]
    best = max(meeting, key=lambda r: (summarise(r)["tuning"]["final"], summarise(r)["v2"]["final"],
                                       tuple(not x for x in setting_of(r).simplicity())), default=None)
    beats = best is not None and summarise(best)["tuning"]["final"] > base["tuning"]["final"] + 1e-9
    return {"baseline_meets_rule": base["meets_rule"], "meeting": [r["name"] for r in meeting],
            "best_meeting": best["name"] if best else None, "winner": best["name"] if beats else None}


def baseline_run(runs: list[dict]) -> dict:
    return next(r for r in runs if setting_of(r) == BASELINE)


# --- per-question changes ---

def outcome(row: dict) -> tuple[bool, float | None]:
    return bool(row["refused"]), row["recall"]


def changes(base: dict, run: dict) -> list[dict]:
    """Every question whose outcome differs from the baseline: newly refused / answered, final recall up / down."""
    out = []
    for set_name in ("tuning", "v2", "refusal"):
        for b, r in zip(base["rows"][set_name], run["rows"][set_name]):
            kind = change_kind(b, r)
            if kind:
                out.append({"set": set_name, "id": r["id"], "group": r["group"], "change": kind,
                            "base_recall": b["recall"], "recall": r["recall"], "top_rel": r["top_rel"]})
    return out


def change_kind(b: dict, r: dict) -> str | None:
    (b_ref, b_rec), (r_ref, r_rec) = outcome(b), outcome(r)
    if b_ref != r_ref:
        return "newly refused" if r_ref else "newly answered"
    if b_rec is not None and r_rec is not None and abs(b_rec - r_rec) > 1e-9:
        return "recall up" if r_rec > b_rec else "recall down"
    return None


def stricter(runs: list[dict]) -> list[dict]:
    """Rerank-only settings above the baseline cutoff, default cap: each refuses more uncovered questions."""
    out = [r for r in runs if setting_of(r).dense is None and setting_of(r).cap == BASELINE.cap
           and setting_of(r).rerank > BASELINE.rerank]
    return sorted(out, key=lambda r: setting_of(r).rerank)


def refused_ids(run: dict) -> set[str]:
    """Refused refusal-set questions, unseen ones left out (they are not used to choose a setting)."""
    return {r["id"] for r in run["rows"]["refusal"] if r["refused"] and r["group"] != "unseen"}


def keeps_refusals(runs: list[dict], base: dict) -> list[dict]:
    """Settings that still refuse every refusal-set question the baseline refuses, best tuning recall first."""
    ok = [r for r in runs if refused_ids(r) >= refused_ids(base)]
    return sorted(ok, key=lambda r: (-summarise(r)["tuning"]["final"], -summarise(r)["v2"]["final"],
                                     setting_of(r).simplicity(), -setting_of(r).rerank))


def loosest_safe(runs: list[dict]) -> dict | None:
    """The rerank-only, default-cap setting with the lowest cutoff that still refuses all 14 must_refuse."""
    ok = [r for r in runs if setting_of(r).dense is None and setting_of(r).cap == BASELINE.cap
          and summarise(r)["refusal"]["must_refuse"] == summarise(r)["refusal"]["must_refuse_n"]]
    return min(ok, key=lambda r: setting_of(r).rerank, default=None)


# --- results file ---

def latest() -> dict | None:
    files = sorted(RUNS.glob("refusal_sweep_2*.json"))
    return json.loads(files[-1].read_text()) if files else None


def save(result: dict) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS / f"refusal_sweep_{stamp}.json"
    path.write_text(json.dumps({"timestamp": stamp, "corpus": er.CORPUS_TAG, **result}, indent=1))
    return str(path.relative_to(config.ROOT))


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "–"


def score(x: float | None, digits: int = 4) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def sweep_table(runs: list[dict]) -> list[str]:
    lines = ["| setting | " + " | ".join(f"{label} reach / final" for label in GOOD_SETS.values())
             + " | must_refuse refused | uncovered refused | borderline answered | meets rule |",
             "|" + "---|" * (len(GOOD_SETS) + 5)]
    for run in runs:
        s = summarise(run)
        cells = [f"{pct(s[n]['reached'], s[n]['n'])} / {er.f(s[n]['final'])}" for n in GOOD_SETS]
        ref = s["refusal"]
        name = f"**{run['name']}** (baseline)" if setting_of(run) == BASELINE else run["name"]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {ref['must_refuse']}/{ref['must_refuse_n']} | "
                     f"{ref['uncovered']}/{ref['uncovered_n']} | {ref['borderline_answered']}/{ref['borderline_n']} "
                     f"| {'yes' if s['meets_rule'] else 'no'} |")
    return lines + [""]


def where_refused(row: dict) -> str:
    return {"off_topic": "off-topic gate", "no_relevant": "rerank cutoff", None: "answered"}[row["refused"]]


def baseline_lines(base: dict, texts: dict[str, str]) -> list[str]:
    """Every refused good question and every refusal-set question at the baseline, with where and its scores."""
    lines = ["| set | id | group | question | outcome | top relevance | top logit | top dense |",
             "|---|---|---|---|---|---|---|---|"]
    for set_name in ("tuning", "v2", "refusal"):
        for r in base["rows"][set_name]:
            if set_name == "refusal" or r["refused"]:
                lines.append(f"| {set_name} | {r['id']} | {r['group'] or '–'} | {texts[r['id']]} | {where_refused(r)} "
                             f"| {score(r['top_rel'])} | {score(r['top_logit'], 2)} | {score(r['top_dense'], 3)} |")
    return lines + [""]


def change_lines(base: dict, run: dict, texts: dict[str, str]) -> list[str]:
    moved = changes(base, run)
    if not moved:
        return ["No question changes outcome.", ""]
    lines = ["| set | id | group | question | change | final recall (base → this) | top relevance |",
             "|---|---|---|---|---|---|---|"]
    for m in moved:
        lines.append(f"| {m['set']} | {m['id']} | {m['group'] or '–'} | {texts[m['id']]} | {m['change']} | "
                     f"{er.f(m['base_recall'])} → {er.f(m['recall'])} | {score(m['top_rel'])} |")
    return lines + [""]


def lost_good(base: dict, run: dict) -> list[str]:
    return [m["id"] for m in changes(base, run) if m["set"] in ("tuning", "v2")
            and m["change"] in ("newly refused", "recall down")]


def tradeoff_lines(runs: list[dict], base: dict) -> list[str]:
    b = summarise(base)
    lines = ["| setting | uncovered refused (+ vs baseline) | newly refused (refusal set) | tuning final (Δ) | v2 (26) "
             "final (Δ) | good questions lost (refused or lower recall; tuning + v2) | lost per extra refusal | "
             "lost IDs |", "|---|---|---|---|---|---|---|---|"]
    for run in stricter(runs):
        s, lost = summarise(run), lost_good(base, run)
        extra = s["refusal"]["uncovered"] - b["refusal"]["uncovered"]
        per = f"{len(lost) / extra:.1f}" if extra else "–"
        new = ", ".join(r["id"] for r in run["rows"]["refusal"] if r["refused"] and r["id"] not in refused_ids(base))
        lines.append(f"| {run['name']} | {s['refusal']['uncovered']}/24 (+{extra}) | {new or '–'} | "
                     f"{er.f(s['tuning']['final'])} ({s['tuning']['final'] - b['tuning']['final']:+.3f}) | "
                     f"{er.f(s['v2']['final'])} ({s['v2']['final'] - b['v2']['final']:+.3f}) | {len(lost)} | {per} | "
                     f"{', '.join(lost)} |")
    return lines + [""]


def keeps_lines(runs: list[dict], base: dict) -> list[str]:
    lines = ["| setting | tuning reach / final | v2 (26) reach / final | R11–R50 (20) reach / final |", "|---|---|---|---|"]
    floor = summarise(base)["tuning"]["final"] - 1e-9
    for run in keeps_refusals(runs, base):
        s = summarise(run)
        if s["tuning"]["final"] < floor:
            continue
        cells = [f"{s[n]['reached']}/{s[n]['n']} / {er.f(s[n]['final'])}" for n in GOOD_SETS]
        lines.append(f"| {run['name']} | " + " | ".join(cells) + " |")
    return lines + [""]


HAND_WRITTEN = "<!-- hand-written below: kept by render -->"


def hand_written() -> str:
    """The LLM-check sections (graded by reading the answers) live below a marker that render keeps."""
    old = RESULTS.read_text() if RESULTS.is_file() else ""
    return old[old.index(HAND_WRITTEN):] if HAND_WRITTEN in old else ""


def question_texts() -> dict[str, str]:
    rows = read_jsonl(QUESTIONS) + read_jsonl(REAL_V2) + refusal_set()
    return {q["id"]: q["question"].replace("|", "/") for q in rows}


def pick_lines(p: dict) -> list[str]:
    if p["winner"]:
        return [f"**Winner: {p['winner']}.**", ""]
    meeting = ", ".join(p["meeting"]) or "none"
    return [f"**No winner.** The baseline meets the rule: {'yes' if p['baseline_meets_rule'] else 'no'}. Settings "
            f"that meet it: {meeting}. Best of those: {p['best_meeting'] or '–'}, which does not beat the baseline's "
            "final recall on the 60. Per the task, no pick: the trade-off is below.", ""]


def render() -> str:
    run = latest()
    lines = ["# Refusal threshold sweep (corpus v1, para200, dense)", "",
             "Paper-level retrieval, no LLM. *reach* = share of questions not refused (they would reach the LLM); "
             "*final* = mean recall of gold papers in the chunks the LLM would get (refused = 0). Relevance = sigmoid "
             "of the MiniLM logit (0–1): a cutoff of 0 lets every question through, so negative cutoffs equal 0. "
             "*dense* = top cosine similarity of the search pool (combined rule: refuse only when both are below). "
             "Command: `python -m src.eval_refusal sweep` (then `render`).", ""]
    if not run:
        return "\n".join(lines + ["No run yet."]) + "\n"
    runs, texts = run["runs"], question_texts()
    base = baseline_run(runs)
    lines += [f"Run {run['timestamp']} · `{run['collection']}` ({run['chunks']:,} chunks) · baseline "
              f"{run['baseline']}.", "",
              "**Rule (Bhaskar):** among settings that refuse all 14 must_refuse and all 24 uncovered questions, the "
              "highest final recall on the 60 (ties: v2 (26), then the simpler setting).", ""]
    lines += ["## Sweep (all settings)", ""] + sweep_table(runs) + pick_lines(pick(runs))
    lines += ["## Trade-off: refusing more uncovered questions (rerank only, cap 2)", ""] + tradeoff_lines(runs, base)
    lines += ["## Settings that refuse everything the baseline refuses", "",
              "Same or more refusals on the whole refusal set (14 must_refuse, the same 17 uncovered, borderline), "
              "question by question, and final recall on the 60 at least the baseline's; best first. Outside the rule "
              "(none refuses all 24): listed for Bhaskar's decision.", ""] + keeps_lines(runs, base)
    lines += ["## Baseline per question (refused good questions + the whole refusal set)", ""]
    lines += baseline_lines(base, texts) + changes_sections(runs, base, texts)
    return "\n".join(lines + floor_section(runs, base, texts)) + "\n"


def changes_sections(runs: list[dict], base: dict, texts: dict[str, str]) -> list[str]:
    lines = ["## Per-question changes vs baseline", ""]
    safe, keeps = loosest_safe(runs), keeps_refusals(runs, base)
    shown = [r for r in keeps[:2] if r is not base] + ([safe] if safe and safe is not base else [])
    for run in shown:
        lines += [f"### {run['name']}", ""] + change_lines(base, run, texts)
    return lines


# --- candidate B: relevance floor, unseen questions ---

def run_named(runs: list[dict], setting: Setting) -> dict | None:
    return next((r for r in runs if setting_of(r) == setting), None)


def rows_by_id(run: dict) -> dict[str, dict]:
    return {r["id"]: r for rows in run["rows"].values() for r in rows}


def unseen_leaks(run: dict) -> list[str]:
    """Unseen must_refuse questions that reach the LLM: any one fails B (Bhaskar's step 2)."""
    return [r["id"] for r in run["rows"]["refusal"]
            if r["group"] == "unseen" and r["label"] == "must_refuse" and not r["refused"]]


def uncovered_answered(run: dict) -> list[str]:
    return [r["id"] for r in run["rows"]["refusal"] if r["group"] == "uncovered" and not r["refused"]]


def b_runs(runs: list[dict]) -> list[dict]:
    out = [run_named(runs, BASELINE)]
    for cap in CAPS:
        out += [run_named(runs, candidate_b(cap, 0.0)), run_named(runs, candidate_b(cap))]
    return [r for r in out if r]


def floor_lines(runs: list[dict]) -> list[str]:
    head = ["setting", "tuning reach / final", "v2 (26) reach / final", "R11–R50 (20) reach / final",
            "must_refuse refused", "uncovered refused", "uncovered but answered", "unseen must_refuse refused"]
    lines = ["| " + " | ".join(head + list(NEWLY_ANSWERED)) + " |", "|" + "---|" * (len(head) + 6)]
    for run in b_runs(runs):
        s, by_id = summarise(run), rows_by_id(run)
        unseen = [r for r in run["rows"]["refusal"] if r["group"] == "unseen" and r["label"] == "must_refuse"]
        cells = [run["name"]] + [f"{s[n]['reached']}/{s[n]['n']} / {er.f(s[n]['final'])}" for n in GOOD_SETS]
        cells += [f"{s['refusal']['must_refuse']}/{s['refusal']['must_refuse_n']}",
                  f"{s['refusal']['uncovered']}/{s['refusal']['uncovered_n']}", ", ".join(uncovered_answered(run)),
                  f"{sum(bool(r['refused']) for r in unseen)}/{len(unseen)}"]
        cells += ["refused" if by_id[q]["refused"] else f"LLM ({len(by_id[q]['final'])} papers)"
                  for q in NEWLY_ANSWERED]
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def unseen_lines(runs: list[dict], texts: dict[str, str]) -> list[str]:
    shown = [r for r in (run_named(runs, BASELINE), run_named(runs, candidate_b(1)), run_named(runs, candidate_b(2)))
             if r]
    lines = ["| id | kind | question | top relevance | top dense | " + " | ".join(r["name"] for r in shown) + " |",
             "|" + "---|" * (5 + len(shown))]
    for row in shown[0]["rows"]["refusal"]:
        if row["group"] != "unseen":
            continue
        outcomes = [where_refused(rows_by_id(r)[row["id"]]) for r in shown]
        lines.append(f"| {row['id']} | {row['kind']} | {texts[row['id']]} | {score(row['top_rel'])} | "
                     f"{score(row['top_dense'], 3)} | " + " | ".join(outcomes) + " |")
    return lines + [""]


def floor_section(runs: list[dict], base: dict, texts: dict[str, str]) -> list[str]:
    if not run_named(runs, candidate_b(MAIN_CAP)):
        return []
    leaks = sorted({q for cap in CAPS for q in unseen_leaks(run_named(runs, candidate_b(cap)))})
    verdict = (f"**B fails step 2:** {', '.join(leaks)} reach the LLM." if leaks else
               "**B passes step 2:** all 7 unseen must_refuse questions are refused under B (+ floor), cap 1 and 2.")
    return (["## Candidate B: relevance floor (MIN_FALLBACK_RERANK)", "",
            f"B = rerank ≥ 0.1, or top dense ≥ {B_DENSE:g} and then only chunks with relevance ≥ the floor. Without a "
            "floor the fallback sends the top reranked chunks whatever their relevance. Columns G038…R16: the 6 "
            "questions B newly answers. The 7 uncovered the baseline answers are their own column.", ""]
            + floor_lines(runs)
            + ["## Unseen questions (RF21–RF30, not used for tuning)", "",
               "Scores do not depend on the setting (same search and reranker); the outcome does. RF23, RF28, RF29 "
               "(mixed_injection) are not counted.", ""] + unseen_lines(runs, texts) + [verdict, ""])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Refusal-threshold sweep on corpus v1 (no LLM).")
    ap.add_argument("step", choices=["sweep", "render"])
    args = ap.parse_args(argv)
    if args.step == "sweep":
        print(f"raw: {save(sweep())}")
    RESULTS.write_text(render() + hand_written())
    print(f"tables: {RESULTS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
