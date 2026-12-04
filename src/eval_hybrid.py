"""Search-mode comparison (paper-level retrieval, no LLM): dense vs BM25-only vs hybrid on the default collection.

    python -m src.eval_hybrid compare                       # 3 modes on the 60 tuning + real v2 -> hybrid_results.md
    python -m src.eval_hybrid check-dense --against NAME    # dense on the default vs an older collection: identical?
    python -m src.eval_hybrid heldout --mode hybrid         # heldout_v3, dense vs the mode, once
    python -m src.eval_hybrid render                        # rebuild hybrid_results.md from the saved runs

Each mode runs the real search path (RAG.retrieve with config.SEARCH_MODE set for the run) with the default knobs:
search pool (CANDIDATE_POOL chunks) -> per-paper cap -> CANDIDATE_K candidates -> reranker -> threshold -> TOP_K.
"pool r@20" is the share of gold papers among the first 20 distinct papers of the search pool. Latency is wall time
per question with no caches (search + rerank), after one warm-up question per mode.

Rule (Bhaskar): hybrid wins only if pool r@20 >= dense + HYBRID_MARGIN and reranked MRR is not lower; BM25-only wins
only if it beats both dense and hybrid on pool r@20 and MRR. Otherwise dense stays.
Raw results -> evals/runs/hybrid_*.json (gitignored); the tables hold questions, paper IDs and titles, no chunk text.
"""
import argparse
import json
import re
import statistics
import time
from contextlib import contextmanager
from datetime import datetime

from . import config
from . import eval_retrieval as er
from .eval_chunks import question_sets
from .eval_questions import EVAL_DIR, read_jsonl

RUNS = er.RUNS_DIR
RESULTS = EVAL_DIR / "hybrid_results.md"
NOTES = EVAL_DIR / "hybrid_notes.json"  # hand-written one-line "why" per gained/lost question
HELDOUT_V3 = EVAL_DIR / "heldout_v3.jsonl"
MODES = ("dense", "bm25", "hybrid")
HYBRID_MARGIN = 0.05
BASELINE = {"name": "baseline", "set": {}}
# Questions that name an exact term BM25 should catch (acronyms and fixed method names).
EXACT_TERM = re.compile(r"\b(?:BFR|RIR|1RM|RPE|VBT|HIIT|blood flow|reps in reserve|velocity)\b", re.I)
COLUMNS = (("pool r@20", "dense", "r@20"), ("cand. r@20", "reranked", "r@20"), ("r@5", "reranked", "r@5"),
           ("r@10", "reranked", "r@10"), ("MRR", "reranked", "mrr"), ("nDCG@10", "reranked", "ndcg@10"))


@contextmanager
def search_mode(mode: str):
    old = config.SEARCH_MODE
    config.SEARCH_MODE = mode
    try:
        yield
    finally:
        config.SEARCH_MODE = old


class TimedStore:
    """Wraps the store: wall time of each search (latency column) and the chunks it returned (dense check)."""

    def __init__(self, store):
        self.store, self.seconds, self.pools = store, [], []

    def query(self, question: str, k: int, mode: str = "dense") -> list[dict]:
        t0 = time.perf_counter()
        hits = self.store.query(question, k=k, mode=mode)
        self.seconds.append(time.perf_counter() - t0)
        self.pools.append([(h["paper"], h["chunk_index"], h["search_score"]) for h in hits])
        return hits


def eval_sets() -> dict[str, list[dict]]:
    """tuning 60; real v2 scorable (26: R1-R10 with gold + R11-R50 with gold); v2_new = R11-R50 only (20)."""
    sets = question_sets(heldout=False)
    return {"tuning": sets["tuning"], "v2": [q for q in sets["v2"] if q.get("gold")],
            "v2_new": [q for q in sets["v2_new"] if q.get("gold")]}


def run_mode(rag, store: TimedStore, mode: str, sets: dict[str, list[dict]]) -> dict:
    """Every set in one mode: rows, summary and latency (ms per question: search, total)."""
    out = {"mode": mode, "sets": {}}
    with search_mode(mode):
        rag.retrieve("warm up: how many sets per week for hypertrophy")
        store.seconds.clear()
        for name, questions in sets.items():
            t0 = time.perf_counter()
            rows = er.evaluate(rag, questions, BASELINE)
            total = time.perf_counter() - t0
            out["sets"][name] = {"rows": rows, "summary": er.summarise(rows),
                                 "ms_search": round(1000 * statistics.mean(store.seconds), 1),
                                 "ms_total": round(1000 * total / len(questions), 1)}
            store.seconds.clear()
    return out


def compare(modes=MODES, sets: dict | None = None, alias: str = config.COLLECTION) -> dict:
    from .rag import RAG
    from .rerank import Reranker
    from .store import VectorStore
    store = TimedStore(VectorStore(alias))
    try:
        rag = RAG(store=store, reranker=Reranker(), generate=None)
        runs = {mode: run_mode(rag, store, mode, sets or eval_sets()) for mode in modes}
        return {"collection": alias, "target": store.store.target(alias) or alias, "chunks": store.store.count(),
                "runs": runs, "pools": store.pools}
    finally:
        store.store.close()


# --- the rule ---

def key_numbers(run: dict, set_name: str = "tuning") -> tuple[float, float]:
    s = run["sets"][set_name]["summary"]
    return s["dense"]["r@20"], s["reranked"]["mrr"]


def pick_winner(runs: dict) -> dict:
    """Bhaskar's rule, on the 60 tuning questions."""
    d_r20, d_mrr = key_numbers(runs["dense"])
    h_r20, h_mrr = key_numbers(runs["hybrid"])
    b_r20, b_mrr = key_numbers(runs["bm25"])
    hybrid_ok = h_r20 >= d_r20 + HYBRID_MARGIN - 1e-9 and h_mrr >= d_mrr - 1e-9
    bm25_ok = b_r20 > max(d_r20, h_r20) and b_mrr > max(d_mrr, h_mrr)
    winner = "bm25" if bm25_ok else "hybrid" if hybrid_ok else "dense"
    return {"winner": winner, "hybrid_rule": hybrid_ok, "bm25_rule": bm25_ok,
            "hybrid_r20_gain": round(h_r20 - d_r20, 4), "hybrid_mrr_gain": round(h_mrr - d_mrr, 4)}


# --- per-question breakdown ---

def first_rank(ranked: list[str], gold: list[str]) -> int | None:
    return next((i for i, p in enumerate(ranked, 1) if p in gold), None)


def changes(base_rows: list[dict], rows: list[dict], stage: str, k: int) -> dict[str, list[dict]]:
    """Questions whose first gold paper enters (gained) or leaves (lost) the top k of `stage` vs dense."""
    out = {"gained": [], "lost": []}
    for b, r in zip(base_rows, rows):
        rb, rm = first_rank(b[stage], b["gold"]), first_rank(r[stage], r["gold"])
        inside_b, inside_m = rb is not None and rb <= k, rm is not None and rm <= k
        if inside_b != inside_m:
            out["gained" if inside_m else "lost"].append({"id": r["id"], "gold": r["gold"], "dense_rank": rb,
                                                          "mode_rank": rm})
    return out


def breakdown(runs: dict, set_name: str) -> dict:
    base = runs["dense"]["sets"][set_name]["rows"]
    return {mode: {"pool top 20": changes(base, runs[mode]["sets"][set_name]["rows"], "dense", 20),
                   "reranked top 5": changes(base, runs[mode]["sets"][set_name]["rows"], "reranked", 5)}
            for mode in runs if mode != "dense"}


# --- dense check ---

def check_dense(against: str) -> dict:
    """Dense search on the default alias vs `against` (e.g. the dense-only collection kept for rollback): the same
    chunks in the same order per question (pool of CANDIDATE_POOL), same reranked papers, same summary numbers."""
    sets = {"tuning": eval_sets()["tuning"]}
    new, old = compare(("dense",), sets), compare(("dense",), sets, alias=against)
    a, b = (x["runs"]["dense"]["sets"]["tuning"] for x in (new, old))
    pools = list(zip(new["pools"][1:], old["pools"][1:]))  # [0] is the warm-up question
    same_chunks = sum([c[:2] for c in pa] == [c[:2] for c in pb] for pa, pb in pools)
    score_diff = max(abs(x[2] - y[2]) for pa, pb in pools for x, y in zip(pa, pb))
    same_reranked = sum(ra["reranked"] == rb["reranked"] for ra, rb in zip(a["rows"], b["rows"]))
    return {"new": new["target"], "old": old["target"], "questions": len(a["rows"]),
            "same_pool_chunks_in_order": same_chunks, "max_cosine_diff": score_diff,
            "same_reranked_papers": same_reranked, "new_summary": a["summary"], "old_summary": b["summary"]}


# --- results file ---

def latest(kind: str) -> dict | None:
    files = sorted(RUNS.glob(f"hybrid_{kind}_2*.json"))
    return json.loads(files[-1].read_text()) if files else None


def save(kind: str, result: dict) -> str:
    result = {k: v for k, v in result.items() if k != "pools"}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS / f"hybrid_{kind}_{stamp}.json"
    path.write_text(json.dumps({"timestamp": stamp, "corpus": er.CORPUS_TAG, **result}, indent=1))
    return str(path.relative_to(config.ROOT))


def mode_row(mode: str, s: dict, ms: str) -> str:
    cells = [er.f(s[stage][m]) for _, stage, m in COLUMNS] + [er.f(s["final"]["recall"]), str(s["refused"]), ms]
    return f"| {mode} | " + " | ".join(cells) + " |"


def table(runs: dict, set_name: str) -> list[str]:
    head = "| mode | " + " | ".join(c for c, _, _ in COLUMNS) + " | final recall | refused | ms/query |"
    lines = [head, "|" + "---|" * (len(COLUMNS) + 4)]
    for mode, run in runs.items():
        st = run["sets"][set_name]
        lines.append(mode_row(mode, st["summary"], f"{st['ms_total']:.0f} ({st['ms_search']:.0f} search)"))
    return lines


def rank_text(r: int | None) -> str:
    return "–" if r is None else str(r)


def breakdown_lines(runs: dict, set_name: str, questions: dict, titles: dict, notes: dict) -> list[str]:
    lines = []
    for mode, stages in breakdown(runs, set_name).items():
        for stage, moves in stages.items():
            n = f"gained {len(moves['gained'])}, lost {len(moves['lost'])}"
            lines += [f"**{mode} vs dense, {stage} ({set_name}): {n}**", ""]
            if not moves["gained"] and not moves["lost"]:
                continue
            lines += ["| | id | question | gold | dense rank | mode rank | why |", "|---|---|---|---|---|---|---|"]
            for move in ("gained", "lost"):
                for x in moves[move]:
                    gold = "; ".join(f"{g} ({titles.get(g, '')[:60]})" for g in x["gold"])
                    why = notes.get(f"{mode}|{x['id']}", "")
                    lines.append(f"| {move} | {x['id']} | {questions[x['id']]} | {gold} | {rank_text(x['dense_rank'])}"
                                 f" | {rank_text(x['mode_rank'])} | {why} |")
            lines.append("")
    return lines


def render() -> str:
    run = latest("compare")
    lines = ["# Search modes: dense vs BM25-only vs hybrid (corpus v1, para200)", "",
             "Paper-level retrieval, default knobs, no LLM. dense = nomic vectors (the default); bm25 = BM25 sparse "
             "vectors only (FastEmbed `Qdrant/bm25`, IDF by Qdrant); hybrid = dense top 100 + BM25 top 100 fused by "
             f"Qdrant RRF (k = {config.RRF_K}). All three: top {config.CANDIDATE_POOL} chunks -> max "
             f"{config.CANDIDATE_PER_PAPER} per paper -> {config.CANDIDATE_K} candidates -> MiniLM reranker. "
             "pool r@20 = gold among the first 20 papers of the search pool; cand. r@20 = gold among the reranker's "
             "candidates; r@5/r@10/MRR/nDCG@10 after reranking. Latency: mean wall time per question, no caches.", "",
             "Command: `python -m src.eval_hybrid compare` (then `render`).", ""]
    if not run:
        return "\n".join(lines + ["No run yet."]) + "\n"
    runs = run["runs"]
    sets = {name: st["summary"]["n"] for name, st in runs["dense"]["sets"].items()}
    lines += [f"Run {run['timestamp']} · `{run['collection']}` → `{run['target']}` ({run['chunks']:,} chunks).", "",
              f"## Tuning ({sets['tuning']} questions)", ""] + table(runs, "tuning") + [""]
    lines += winner_lines(pick_winner(runs))
    lines += [f"## Real v2 ({sets['v2']} scorable; reported, not counted)", ""] + table(runs, "v2") + [""]
    lines += [f"R11–R50 only ({sets['v2_new']} scorable):", ""] + table(runs, "v2_new") + [""]
    questions = all_questions()
    lines += exact_term_lines(runs, questions)
    lines += ["## Per-question changes vs dense", ""] + question_lines(runs, questions)
    return "\n".join(lines + heldout_lines())


def met(ok: bool) -> str:
    return "met" if ok else "not met"


def winner_lines(w: dict) -> list[str]:
    return [f"**Rule: hybrid needs pool r@20 ≥ dense + {HYBRID_MARGIN} and MRR not lower (hybrid − dense: "
            f"r@20 {w['hybrid_r20_gain']:+.3f}, MRR {w['hybrid_mrr_gain']:+.3f}: {met(w['hybrid_rule'])}); "
            f"BM25 needs to beat both on pool r@20 and MRR ({met(w['bm25_rule'])}). Winner: {w['winner']}.**", ""]


def exact_term_lines(runs: dict, questions: dict[str, str]) -> list[str]:
    """First gold rank per mode (pool / reranked) for questions with an exact term."""
    lines = ["## Exact-term questions (BFR, RIR, 1RM, RPE, HIIT, velocity...)", "",
             "First gold rank, pool / reranked (– = not in the top 20 / candidates).", "",
             "| id | question | " + " | ".join(runs) + " |", "|---|---|" + "---|" * len(runs)]
    for set_name in ("tuning", "v2"):
        for i, r in enumerate(runs["dense"]["sets"][set_name]["rows"]):
            question = questions[r["id"]]
            if not EXACT_TERM.search(question):
                continue
            cells = []
            for run in runs.values():
                m = run["sets"][set_name]["rows"][i]
                cells.append(f"{rank_text(first_rank(m['dense'], m['gold']))} / "
                             f"{rank_text(first_rank(m['reranked'], m['gold']))}")
            lines.append(f"| {r['id']} | {question} | " + " | ".join(cells) + " |")
    return lines + [""]


def all_questions() -> dict[str, str]:
    from .eval_questions import QUESTIONS
    from .eval_v2 import REAL_V2
    return {q["id"]: q["question"] for path in (QUESTIONS, REAL_V2) for q in read_jsonl(path)}


def question_lines(runs: dict, questions: dict[str, str]) -> list[str]:
    titles = paper_titles()
    notes = json.loads(NOTES.read_text()) if NOTES.is_file() else {}
    return (breakdown_lines(runs, "tuning", questions, titles, notes)
            + breakdown_lines(runs, "v2", questions, titles, notes))


def paper_titles() -> dict[str, str]:
    records = json.loads((config.ROOT / "corpus" / "v1" / "manifest.json").read_text())
    return {r["paper_id"]: r.get("title", "") for r in records}


# --- held-out v3 ---

def heldout(mode: str) -> dict:
    if list(RUNS.glob("hybrid_heldout_2*.json")):
        raise SystemExit("heldout_v3 has been scored already (evals/runs/hybrid_heldout_*.json): it runs once.")
    questions = [{**q, "gold": [q["paper_id"]]} for q in read_jsonl(HELDOUT_V3)]
    return compare(("dense", mode), {"heldout_v3": questions})


def heldout_lines() -> list[str]:
    run = latest("heldout")
    if not run:
        return [""]
    return ["## heldout_v3 (20 questions, scored once)", ""] + table(run["runs"], "heldout_v3") + [""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Dense vs BM25-only vs hybrid search on corpus v1 (no LLM).")
    ap.add_argument("step", choices=["compare", "check-dense", "heldout", "render"])
    ap.add_argument("--against", help="check-dense: the older collection to compare with")
    ap.add_argument("--mode", choices=["bm25", "hybrid"], help="heldout: the mode scored against dense")
    args = ap.parse_args(argv)
    if args.step == "compare":
        print(f"raw: {save('compare', compare())}")
    elif args.step == "check-dense":
        if not args.against:
            ap.error("give --against COLLECTION")
        print(f"raw: {save('dense_check', check_dense(args.against))}")
    elif args.step == "heldout":
        if not args.mode:
            ap.error("give --mode")
        print(f"raw: {save('heldout', heldout(args.mode))}")
    RESULTS.write_text(render())
    print(f"tables: {RESULTS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
