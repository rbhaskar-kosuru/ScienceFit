"""Chunking comparison (paper-level retrieval, no LLM): baseline 800/150-character chunks vs paragraph chunks.

    python -m src.eval_chunks ingest --tokens 250        # build corpus_v1__nomic-v1.5__para250 (own collection)
    python -m src.eval_chunks eval --label baseline      # 60 tuning + v1 + v2 on corpus_v1__nomic-v1.5__chars
    python -m src.eval_chunks eval --label para250       # the same on the paragraph collection
    python -m src.eval_chunks eval --label para250 --heldout   # heldout_v2, once per label
    python -m src.eval_chunks render                     # evals/retrieval/chunking_results.md from the saved runs

Retrieval runs the real search path (RAG.retrieve) with the default knobs, as the eval's "baseline" variant does,
against the label's collection. The default alias and chunking are never changed here: para200 is now the default
(config.COLLECTION), so its collection is rebuilt with `python -m src.ingest --rebuild`, not here. Ingest runs in a child
process so its peak RAM is measured alone. Raw results go to evals/runs/ (gitignored); the tables hold no text.

Winner: highest reranked recall@5 + MRR on the 60 tuning questions. v2 joins the decision only with at least
V2_MIN_SCORABLE scorable questions; otherwise it is reported, and a size that wins on the 60 but trails the
baseline on v2 by FLAG_MARGIN or more (recall@5 + MRR) is flagged.
"""
import argparse
import json
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime

from . import config
from . import eval_retrieval as er
from .eval_questions import EVAL_DIR, QUESTIONS, REAL_QUESTIONS, read_jsonl
from .eval_v2 import HELDOUT_V2, REAL_V2

RUNS = er.RUNS_DIR
RESULTS = EVAL_DIR / "chunking_results.md"
SIZES = (200, 250, 350, 450)
V2_MIN_SCORABLE = 35
FLAG_MARGIN = 0.10
BASELINE = {"name": "baseline", "set": {}}


def alias_for(label: str) -> str:
    """baseline = the character chunks (the default until para200 replaced it), under their own alias."""
    return f"{config.COLLECTION}__chars" if label == "baseline" else f"{config.COLLECTION}__{label}"


# --- question sets ---

def question_sets(heldout: bool) -> dict[str, list[dict]]:
    """Questions with gold, tagged with their set version. v2_new = R11-R50 only."""
    if heldout:
        return {"heldout_v2": [{**q, "gold": [q["paper_id"]]} for q in read_jsonl(HELDOUT_V2)]}
    tuning = [{**q, "gold": [q["paper_id"]], "set": "v1"} for q in read_jsonl(QUESTIONS) if q["split"] == "tuning"]
    v1 = [{**q, "split": "real", "set": "v1"} for q in read_jsonl(REAL_QUESTIONS)]
    v2 = [{**q, "split": "real"} for q in read_jsonl(REAL_V2)]
    v2_new = [q for q in v2 if int(q["id"][1:]) > 10]
    return {"tuning": tuning, "v1": v1, "v2": v2, "v2_new": v2_new}


# --- ingest with measurements ---

def ingest(tokens: int) -> dict:
    """Rebuild the paragraph collection for `tokens` in a child process: seconds, peak RAM, chunk-token stats."""
    label = f"para{tokens}"
    if config.CHUNKER == "paragraph" and tokens == config.CHUNK_TOKENS:
        raise SystemExit(f"{label} is the default chunking (the default alias): use `python -m src.ingest --rebuild`")
    log = RUNS / f"chunk_ingest_{label}_{datetime.now():%Y-%m-%d}.txt"
    t0 = time.time()
    with log.open("w") as fh:
        proc = subprocess.run([sys.executable, "-m", "src.ingest", "--rebuild", "--chunker", "paragraph",
                               "--tokens", str(tokens)], stdout=fh, stderr=subprocess.STDOUT, cwd=config.ROOT)
    if proc.returncode:
        raise SystemExit(f"ingest {label} failed (exit {proc.returncode}); see {log.relative_to(config.ROOT)}")
    stats = {"label": label, "seconds": round(time.time() - t0), "batch": config.EMBED_BATCH,
             "peak_rss_mb": child_peak_mb(), **token_stats(alias_for(label))}
    (RUNS / f"chunk_ingest_{label}.json").write_text(json.dumps(stats, indent=1))
    return stats


def child_peak_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(rss / 1e6 if sys.platform == "darwin" else rss / 1e3, 1)  # bytes on macOS, KB on Linux


def token_stats(alias: str) -> dict:
    """Chunk count and MiniLM tokens per chunk (contextual header included, as the reranker sees it)."""
    from .chunking import MiniLMTokens
    from .ingest import contextual_header
    from .store import connect
    count, client, sizes, offset = MiniLMTokens(), connect(), [], None
    try:
        while True:
            points, offset = client.scroll(alias, limit=2048, offset=offset, with_vectors=False,
                                           with_payload=["title", "section", "text"])
            sizes += [count(contextual_header(p.payload.get("title"), p.payload.get("section")) + p.payload["text"])
                      for p in points]
            if offset is None:
                break
    finally:
        client.close()
    return {"chunks": len(sizes), "mean_tokens": round(statistics.mean(sizes), 1), "max_tokens": max(sizes)}


# --- retrieval ---

def evaluate(label: str, heldout: bool = False) -> dict:
    from .rag import RAG
    from .rerank import Reranker
    from .store import VectorStore
    store = er.CachedStore(VectorStore(alias_for(label)))
    if not store.store.count():
        raise SystemExit(f"{alias_for(label)} is empty: run `python -m src.eval_chunks ingest` first")
    rag = RAG(store=store, reranker=er.CachedReranker(Reranker()), generate=None)
    out = {"label": label, "collection": alias_for(label), "chunks": store.store.count(), "sets": {}}
    try:
        for name, questions in question_sets(heldout).items():
            rows = er.evaluate(rag, questions, BASELINE)
            out["sets"][name] = {"rows": rows, "summary": er.summarise(rows)}
    finally:
        store.store.close()
    return out


def save_eval(label: str, heldout: bool) -> str:
    kind = "heldout" if heldout else "tuning"
    if heldout and list(RUNS.glob(f"chunks_heldout_{label}_*.json")):
        raise SystemExit(f"heldout_v2 has been run on {label} already: it runs once.")
    result = evaluate(label, heldout)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RUNS / f"chunks_{kind}_{label}_{stamp}.json"
    path.write_text(json.dumps({"timestamp": stamp, "corpus": er.CORPUS_TAG, **result}, indent=1))
    return str(path.relative_to(config.ROOT))


# --- comparison ---

def latest(kind: str, label: str) -> dict | None:
    files = sorted(RUNS.glob(f"chunks_{kind}_{label}_2*.json"))
    return json.loads(files[-1].read_text()) if files else None


def score(summary: dict) -> float:
    return summary["reranked"]["r@5"] + summary["reranked"]["mrr"]


def pick_winner(runs: dict[str, dict]) -> dict:
    """Best recall@5 + MRR on the 60; v2 decides only with enough scorable questions, else it flags."""
    v2_n = next(iter(runs.values()))["sets"]["v2"]["summary"]["n"]
    use_v2 = v2_n >= V2_MIN_SCORABLE
    total = {lab: score(r["sets"]["tuning"]["summary"]) + (score(r["sets"]["v2"]["summary"]) if use_v2 else 0)
             for lab, r in runs.items()}
    winner = max(total, key=total.get)
    base_v2 = score(runs["baseline"]["sets"]["v2"]["summary"]) if "baseline" in runs else None
    flags = [lab for lab, r in runs.items() if base_v2 is not None and lab != "baseline"
             and score(r["sets"]["tuning"]["summary"]) > score(runs["baseline"]["sets"]["tuning"]["summary"])
             and base_v2 - score(r["sets"]["v2"]["summary"]) >= FLAG_MARGIN]
    return {"winner": winner, "v2_counts": use_v2, "v2_scorable": v2_n, "flags": flags}


def ingest_cells(label: str) -> list[str]:
    path = RUNS / f"chunk_ingest_{label}.json"
    s = json.loads(path.read_text()) if path.is_file() else {}
    return [str(s.get(k, "–")) for k in ("mean_tokens", "max_tokens", "seconds", "peak_rss_mb")]


def set_cells(run: dict, name: str) -> list[str]:
    s = run["sets"][name]["summary"]
    return [f"{er.f(s['reranked']['r@5'])} / {er.f(s['reranked']['mrr'])}"]


def table(runs: dict[str, dict]) -> list[str]:
    head = ("| chunks | count | mean tok | max tok | ingest s | peak RAM MB | tuning r@5 | tuning r@10 | tuning r@20 | "
            "tuning MRR | tuning nDCG@10 | tuning final recall | refused | v1 r@5 / MRR | v2 r@5 / MRR | "
            "v2 R11–R50 r@5 / MRR | v2 final recall |")
    lines = [head, "|" + "---|" * 17]
    for label, run in runs.items():
        t = run["sets"]["tuning"]["summary"]
        cells = [label, f"{run['chunks']:,}", *ingest_cells(label),
                 *(er.f(t["reranked"][m]) for m in ("r@5", "r@10", "r@20", "mrr", "ndcg@10")),
                 er.f(t["final"]["recall"]), str(t["refused"]),
                 *set_cells(run, "v1"), *set_cells(run, "v2"), *set_cells(run, "v2_new"),
                 er.f(run["sets"]["v2"]["summary"]["final"]["recall"])]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def heldout_lines(labels: list[str]) -> list[str]:
    runs = {lab: r for lab in labels if (r := latest("heldout", lab))}
    if not runs:
        return []
    lines = ["## heldout_v2 (20 questions, run once)", "", "| chunks | n | r@5 | r@10 | MRR | nDCG@10 | final recall "
             "| refused |", "|---|---|---|---|---|---|---|---|"]
    for lab, r in runs.items():
        s = r["sets"]["heldout_v2"]["summary"]
        lines.append(f"| {lab} | {s['n']} | " + " | ".join(er.f(s["reranked"][m]) for m in ("r@5", "r@10", "mrr",
                     "ndcg@10")) + f" | {er.f(s['final']['recall'])} | {s['refused']} |")
    return lines + [""]


def winner_lines(w: dict) -> list[str]:
    if w["v2_counts"]:
        basis = "the 60 tuning questions + v2"
    else:
        basis = f"the 60 tuning questions; v2 has {w['v2_scorable']} scorable (< {V2_MIN_SCORABLE}): reported, not counted"
    return [f"**Winner (recall@5 + MRR on {basis}): {w['winner']}.**",
            f"Flagged (beats baseline on the 60, trails it on v2 by ≥ {FLAG_MARGIN} recall@5 + MRR): "
            f"{', '.join(w['flags']) or 'none'}.", ""]


def render() -> str:
    labels = ["baseline"] + [f"para{n}" for n in SIZES]
    runs = {lab: r for lab in labels if (r := latest("tuning", lab))}
    lines = ["# Chunking comparison: corpus v1", "",
             "Paper-level retrieval, default knobs, no LLM. `baseline` = 800/150-character chunks (the default until "
             "2026-12-03, now `corpus_v1__nomic-v1.5__chars`); "
             "`paraN` = paragraph chunks capped at N MiniLM tokens, header included (`src/chunking.py`). Metrics are "
             "reranked-stage means over questions with gold; tokens count the contextual header. "
             "Rerun: `python -m src.eval_chunks` (see its docstring).", ""]
    if not runs:
        return "\n".join(lines + ["No run yet."]) + "\n"
    sets = next(iter(runs.values()))["sets"]
    lines += [f"Scorable questions: tuning {sets['tuning']['summary']['n']}, v1 {sets['v1']['summary']['n']}, "
              f"v2 {sets['v2']['summary']['n']} (R11–R50: {sets['v2_new']['summary']['n']}).", ""]
    lines += table(runs) + [""]
    if "baseline" in runs:
        w = pick_winner(runs)
        lines += winner_lines(pick_winner(runs))
    return "\n".join(lines + heldout_lines(labels))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chunking comparison on corpus v1 (no LLM).")
    ap.add_argument("step", choices=["ingest", "eval", "render"])
    ap.add_argument("--tokens", type=int, choices=SIZES, help="ingest: token cap")
    ap.add_argument("--label", help="eval: baseline or paraN")
    ap.add_argument("--heldout", action="store_true", help="eval: heldout_v2 only (once per label)")
    args = ap.parse_args(argv)
    if args.step == "ingest":
        print(json.dumps(ingest(args.tokens)))
    elif args.step == "eval":
        print(f"raw: {save_eval(args.label, args.heldout)}")
    RESULTS.write_text(render())
    print(f"tables: {RESULTS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
