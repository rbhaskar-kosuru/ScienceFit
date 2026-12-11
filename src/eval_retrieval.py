"""Retrieval eval (paper level): does search find the right papers? No answer generation, no LLM calls.

    python -m src.eval_retrieval                    # 60 tuning questions + real set: baseline, ablations, sweeps, rerankers
    python -m src.eval_retrieval --only baseline    # one config
    python -m src.eval_retrieval --split heldout    # the 20 held-out questions, baseline only, once

Runs the real search path (RAG.retrieve) with run-time overrides of config knobs; the defaults are never changed.
Chunks are deduped to papers in rank order at three stages:
  dense     the vector-search pool (CANDIDATE_POOL chunks)
  reranked  the capped candidates after reranking, before the MIN_RERANK_SCORE filter and the TOP_K cut
  final     the chunks the LLM would get (threshold, per-paper cap, TOP_K)
Metrics: recall@5/10/20, MRR, nDCG@10 (binary gain) at dense and reranked; recall of the final papers; precision@5
and F1@5 (reranked) only for real questions with 2+ gold papers. A refused question counts as a miss. Questions
with no gold (real set, corpus gaps) are left out of the means and listed with their top 3 papers.

Raw per-question results -> evals/runs/retrieval_<timestamp>.json (gitignored); tables -> evals/retrieval/results.md.
Local Qdrant is one process at a time: stop the API / Streamlit first.
"""
import argparse
import json
import math
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config
from .eval_questions import EVAL_DIR, QUESTIONS, REAL_QUESTIONS, SPOT_CHECK, read_jsonl

RUNS_DIR = config.ROOT / "evals" / "runs"
RESULTS = EVAL_DIR / "results.md"
CORPUS_TAG = "corpus v1"
NO_CAP = 10 ** 6  # "none" for a per-paper cap
RERANKERS = {"minilm": config.RERANK_MODEL, "bge-base": "BAAI/bge-reranker-base"}
KNOBS = ("MIN_RERANK_SCORE", "MIN_SEARCH_SCORE", "MIN_FALLBACK_RERANK", "INTRO_PENALTY", "QUALITY_WEIGHT",
         "CANDIDATE_PER_PAPER", "MAX_CHUNKS_PER_PAPER", "REWRITE_ENABLED")
STAGES = ("dense", "reranked")
METRICS = ("r@5", "r@10", "r@20", "mrr", "ndcg@10")


# --- metrics ---

def papers_in_order(hits: list[dict]) -> list[str]:
    """Chunk hits -> paper IDs, first occurrence wins (rank order kept)."""
    seen, out = set(), []
    for h in hits:
        if h["paper"] not in seen:
            seen.add(h["paper"])
            out.append(h["paper"])
    return out


def recall_at(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold) if gold else 0.0


def precision_at(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / k


def f1_at(ranked: list[str], gold: set[str], k: int) -> float:
    p, r = precision_at(ranked, gold, k), recall_at(ranked, gold, k)
    return 2 * p * r / (p + r) if p + r else 0.0


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    return next((1 / i for i, p in enumerate(ranked, 1) if p in gold), 0.0)


def ndcg_at(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, p in enumerate(ranked[:k], 1) if p in gold)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def stage_metrics(ranked: list[str], gold: set[str]) -> dict:
    return {"r@5": recall_at(ranked, gold, 5), "r@10": recall_at(ranked, gold, 10),
            "r@20": recall_at(ranked, gold, 20), "mrr": reciprocal_rank(ranked, gold),
            "ndcg@10": ndcg_at(ranked, gold, 10)}


def question_metrics(ranks: dict[str, list[str]], gold: set[str]) -> dict:
    out = {stage: stage_metrics(ranks[stage], gold) for stage in STAGES}
    out["final"] = {"recall": recall_at(ranks["final"], gold, len(ranks["final"]) or 1)}
    if len(gold) > 1:
        out["reranked"] |= {"p@5": precision_at(ranks["reranked"], gold, 5), "f1@5": f1_at(ranks["reranked"], gold, 5)}
    return out


def mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def summarise(rows: list[dict]) -> dict:
    """Means over rows with gold; refusals counted over all rows."""
    scored = [r for r in rows if r["gold"]]
    out = {"n": len(scored), "refused": sum(bool(r["refused"]) for r in rows),
           "refused_off_topic": sum(r["refused"] == "off_topic" for r in rows)}
    for stage in STAGES:
        out[stage] = {m: mean(r["metrics"][stage][m] for r in scored) for m in METRICS}
    multi = [r for r in scored if "p@5" in r["metrics"]["reranked"]]
    if multi:
        out["reranked"] |= {"p@5": mean(r["metrics"]["reranked"]["p@5"] for r in multi),
                            "f1@5": mean(r["metrics"]["reranked"]["f1@5"] for r in multi), "n_multi": len(multi)}
    out["final"] = {"recall": mean(r["metrics"]["final"]["recall"] for r in scored)}
    return out


# --- variants ---

def variants() -> list[dict]:
    """Baseline, ablations, one-knob sweeps (x0, x0.5, x2 of the hand-set weights; caps 1/2/4/none), rerankers."""
    v = [{"name": "baseline", "group": "baseline", "set": {}, "reranker": "minilm"},
         {"name": "no reranker", "group": "ablation", "reranker": "none",
          "set": {"QUALITY_WEIGHT": 0.0, "INTRO_PENALTY": 0.0, "MIN_RERANK_SCORE": 0.0}},
         {"name": "no per-paper cap", "group": "ablation", "reranker": "minilm",
          "set": {"CANDIDATE_PER_PAPER": NO_CAP, "MAX_CHUNKS_PER_PAPER": NO_CAP}},
         {"name": "no intro penalty", "group": "ablation", "reranker": "minilm", "set": {"INTRO_PENALTY": 0.0}},
         {"name": "no quality term", "group": "ablation", "reranker": "minilm", "set": {"QUALITY_WEIGHT": 0.0}}]
    for knob in ("MIN_RERANK_SCORE", "INTRO_PENALTY", "QUALITY_WEIGHT"):
        base = getattr(config, knob)
        for factor in (0, 0.5, 2):
            v.append({"name": f"{knob} x{factor} = {round(base * factor, 4)}", "group": "sweep", "reranker": "minilm",
                      "set": {knob: round(base * factor, 4)}})
    for knob in ("CANDIDATE_PER_PAPER", "MAX_CHUNKS_PER_PAPER"):
        for cap in (1, 2, 4, None):
            v.append({"name": f"{knob} = {cap or 'none'}", "group": "cap", "reranker": "minilm",
                      "set": {knob: cap or NO_CAP}})
    v.append({"name": "bge-reranker-base", "group": "reranker", "reranker": "bge-base", "set": {}})
    return v


def config_key(variant: dict) -> str:
    """Same key = same retrieval: knobs set to their default value drop out, so `x1` duplicates share a run."""
    changed = {k: v for k, v in variant["set"].items() if getattr(config, k) != v}
    return json.dumps([variant["reranker"], sorted(changed.items())])


@contextmanager
def overrides(values: dict):
    """Set config knobs for the duration of a run, then restore them (defaults are never edited)."""
    unknown = set(values) - set(KNOBS)
    if unknown:
        raise ValueError(f"not an eval knob: {sorted(unknown)}")
    old = {k: getattr(config, k) for k in values}
    try:
        for k, v in values.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


# --- search path with caches ---

class CachedStore:
    """The search pool per question and mode is the same in every config: search once, hand out fresh copies."""

    def __init__(self, store):
        self.store, self.cache = store, {}

    def query(self, question: str, k: int, mode: str = "dense") -> list[dict]:
        if (question, k, mode) not in self.cache:
            self.cache[(question, k, mode)] = self.store.query(question, k=k, mode=mode)
        return [dict(h) for h in self.cache[(question, k, mode)]]


class CachedReranker:
    """Cross-encoder logits per (question, passage) don't depend on the knobs: score each pair once."""

    def __init__(self, reranker):
        self.reranker, self.cache = reranker, {}

    def score(self, question: str, passages: list[str]) -> list[float]:
        todo = [p for p in dict.fromkeys(passages) if (question, p) not in self.cache]
        for p, s in zip(todo, self.reranker.score(question, todo) if todo else []):
            self.cache[(question, p)] = s
        return [self.cache[(question, p)] for p in passages]


class OrderReranker:
    """"No reranker": keeps the vector order (strictly decreasing scores, all above any threshold of 0)."""

    def score(self, question: str, passages: list[str]) -> list[float]:
        return [10.0 - i * 1e-3 for i in range(len(passages))]


def evaluate(rag, questions: list[dict], variant: dict) -> list[dict]:
    rows = []
    with overrides(variant["set"]):
        for q in questions:
            res = rag.retrieve(q["question"])
            ranks = {"dense": papers_in_order(res["pool"]), "reranked": papers_in_order(res["reranked"]),
                     "final": papers_in_order(res["hits"])}
            gold = set(q["gold"])
            titles = {h["paper"]: h.get("title", "") for h in res["pool"]}
            rows.append({"id": q["id"], "split": q["split"], "set": q.get("set", "v1"), "gold": sorted(gold),
                         "refused": res["refused"],
                         "text_source": q.get("text_source"), "design": q.get("design"),
                         "dense": ranks["dense"][:20], "reranked": ranks["reranked"], "final": ranks["final"],
                         "top3_titles": [titles.get(p, "") for p in ranks["reranked"][:3]],
                         "metrics": question_metrics(ranks, gold) if gold else None})
    return rows


def load_questions(split: str) -> tuple[list[dict], list[dict]]:
    generated = [{**q, "gold": [q["paper_id"]], "set": "v1"} for q in read_jsonl(QUESTIONS) if q["split"] == split]
    real = [{**q, "split": "real", "set": "v1"} for q in read_jsonl(REAL_QUESTIONS) if "gold" in q]
    return generated, real


def breakdown(rows: list[dict]) -> dict:
    out = {"all": summarise(rows)}
    for field in ("text_source", "design"):
        for value in sorted({r[field] for r in rows}):
            out[f"{field}={value}"] = summarise([r for r in rows if r[field] == value])
    return out


def run(split: str = "tuning", only: list[str] | None = None, measure: bool = True) -> Path:
    from .rag import RAG
    from .rerank import Reranker
    from .store import VectorStore

    generated, real = load_questions(split)
    if not generated:
        raise SystemExit(f"no {split} questions in {QUESTIONS}")
    chosen = [v for v in variants() if (split == "tuning" or v["name"] == "baseline")
              and (not only or v["name"] in only)]
    store = CachedStore(VectorStore())
    chunks = store.store.count()
    rerankers = {}
    done, results = {}, []
    try:
        for v in chosen:
            key = config_key(v)
            if key not in done:
                if v["reranker"] not in rerankers:
                    rerankers[v["reranker"]] = OrderReranker() if v["reranker"] == "none" \
                        else CachedReranker(Reranker(RERANKERS[v["reranker"]]))
                rag = RAG(store=store, reranker=rerankers[v["reranker"]], generate=None)
                t0 = time.time()
                rows = evaluate(rag, generated, v)
                real_rows = evaluate(rag, real, v) if split == "tuning" else []
                done[key] = {"rows": rows, "real_rows": real_rows, "summary": breakdown(rows),
                             "real": summarise(real_rows) if real_rows else None, "seconds": round(time.time() - t0, 1)}
                print(f"{v['name']}: {done[key]['seconds']} s", file=sys.stderr)
            results.append({**v, "key": key, **({"same_as": next(r["name"] for r in results if r["key"] == key)}
                                                if any(r["key"] == key for r in results) else done[key])})
    finally:
        store.store.close()
    reranker_stats = {}
    if measure and split == "tuning" and any(v["group"] == "reranker" for v in chosen):
        reranker_stats = measure_rerankers(generated)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RUNS_DIR / f"retrieval_{split}_{stamp}.json"
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"corpus": CORPUS_TAG, "collection": config.COLLECTION, "chunks": chunks, "split": split,
                               "timestamp": stamp, "defaults": {k: getattr(config, k) for k in KNOBS},
                               "variants": results, "rerankers": reranker_stats}, indent=1))
    write_results()
    return out


# --- reranker cost (separate processes, so peak RAM is the reranker's own) ---

def model_size_mb(model_name: str, cache_dir: Path = config.MODEL_CACHE_DIR) -> float | None:
    """MB on disk for a FastEmbed model: the files its snapshot links to (blobs may sit in a shared folder), each
    counted once."""
    snapshots = Path(cache_dir) / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return None
    real = {p.resolve() for p in snapshots.rglob("*") if p.is_file()}
    return round(sum(p.stat().st_size for p in real) / 1e6, 1)


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 1e6 if sys.platform == "darwin" else rss / 1e3, 1)  # bytes on macOS, KB on Linux


def measure_one(model_name: str, pairs_path: Path) -> dict:
    """Load one reranker and score the saved candidate sets: load time, seconds per query, peak RAM."""
    from .rerank import Reranker
    pairs = json.loads(pairs_path.read_text())
    before = peak_rss_mb()
    t0 = time.time()
    r = Reranker(model_name)
    r.score("warm up", ["warm up"])
    load = time.time() - t0
    t0 = time.time()
    for item in pairs:
        r.score(item["question"], item["passages"])
    per_query = (time.time() - t0) / max(len(pairs), 1)
    return {"model": model_name, "download_mb": model_size_mb(model_name), "load_s": round(load, 1),
            "s_per_query": round(per_query, 3), "passages_per_query": round(mean(len(p["passages"]) for p in pairs), 1),
            "peak_rss_mb": peak_rss_mb(), "rss_before_load_mb": before}


def measure_rerankers(questions: list[dict]) -> dict:
    """Baseline candidate passages per tuning question (from the vector store), scored by each reranker in its own
    process."""
    from .ingest import contextual_header
    from .rag import select
    from .store import VectorStore
    store = VectorStore()
    try:
        pairs = []
        for q in questions:
            cands = select(store.query(q["question"], k=config.CANDIDATE_POOL), config.CANDIDATE_K,
                           config.CANDIDATE_PER_PAPER)
            pairs.append({"question": q["question"],
                          "passages": [contextual_header(h.get("title"), h.get("section")) + h["text"] for h in cands]})
    finally:
        store.close()
    path = RUNS_DIR / "retrieval_rerank_pairs.json"  # paper text: gitignored folder
    path.write_text(json.dumps(pairs))
    out = {}
    for name, model in RERANKERS.items():
        proc = subprocess.run([sys.executable, "-m", "src.eval_retrieval", "--measure-reranker", model,
                               "--pairs", str(path)], capture_output=True, text=True, cwd=config.ROOT)
        if proc.returncode:
            out[name] = {"model": model, "error": (proc.stderr.strip().splitlines() or ["failed"])[-1][:200]}
        else:
            out[name] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


# --- results.md ---

def latest(split: str) -> dict | None:
    files = sorted(RUNS_DIR.glob(f"retrieval_{split}_*.json"))
    return json.loads(files[-1].read_text()) if files else None


def f(x: float | None) -> str:
    return "–" if x is None else f"{x:.3f}"


def summary_cells(s: dict) -> list[str]:
    return [str(s["n"])] + [f(s[st][m]) for st in STAGES for m in METRICS] + [f(s["final"]["recall"]), str(s["refused"])]


SUMMARY_HEAD = ("| rows | n | " + " | ".join(f"{st[:5]} {m}" for st in STAGES for m in METRICS)
                + " | final recall | refused |\n|" + "---|" * (3 + 2 * len(METRICS) + 1))


def resolve(run: dict, v: dict) -> dict:
    return next(x for x in run["variants"] if x["name"] == v["same_as"]) if "same_as" in v else v


def render(tuning: dict | None, heldout: dict | None, spot: dict | None = None) -> str:
    lines = [f"# Retrieval eval: {CORPUS_TAG}", "",
             "Paper-level retrieval, no answer generation. `dense` = vector-search pool; `reranked` = capped candidates "
             "after reranking, before the threshold and top-5 cut; `final` = papers in the chunks the LLM would get. "
             "Recall/MRR/nDCG are means over questions with gold; refused questions count as misses. "
             "Generated questions have one gold paper (the source); real questions can have several. "
             "Rerun: `python -m src.eval_retrieval` (see README.md).", ""]
    if not tuning:
        return "\n".join(lines + ["No run yet."]) + "\n"
    lines += [f"Run {tuning['timestamp']} · collection `{tuning['collection']}` ({tuning['chunks']:,} chunks) · "
              f"defaults {json.dumps(tuning['defaults'])}", ""]
    base = next((v for v in tuning["variants"] if v["name"] == "baseline"), None)
    if base:
        lines += ["## Baseline (60 tuning questions + real set)", "", SUMMARY_HEAD]
        for name, s in base["summary"].items():
            lines.append(f"| tuning {name} | " + " | ".join(summary_cells(s)) + " |")
        if base.get("real"):
            lines.append("| **real set** | " + " | ".join(summary_cells(base["real"])) + " |")
            r = base["real"]["reranked"]
            if "p@5" in r:
                lines += ["", f"Real set, reranked, multi-paper questions only (n = {r['n_multi']}): "
                              f"precision@5 {f(r['p@5'])}, F1@5 {f(r['f1@5'])}."]
        lines.append("")
    others = [v for v in tuning["variants"] if v["group"] in ("baseline", "ablation", "sweep", "cap")]
    if len(others) > 1:
        lines += ["## Ablations and sweeps (tuning 60; real set in the last 3 columns)", "",
                  "| config | dense r@10 | reranked r@5 | reranked r@10 | reranked MRR | reranked nDCG@10 | final recall "
                  "| refused | real r@5 | real MRR | real final recall |", "|" + "---|" * 11]
        for v in others:
            s, real = resolve(tuning, v)["summary"]["all"], resolve(tuning, v).get("real")
            same = " (= " + v["same_as"] + ")" if "same_as" in v else ""
            rc = [f(real["reranked"]["r@5"]), f(real["reranked"]["mrr"]), f(real["final"]["recall"])] if real \
                else ["–"] * 3
            lines.append(f"| {v['name']}{same} | {f(s['dense']['r@10'])} | {f(s['reranked']['r@5'])} | "
                         f"{f(s['reranked']['r@10'])} | {f(s['reranked']['mrr'])} | {f(s['reranked']['ndcg@10'])} | "
                         f"{f(s['final']['recall'])} | {s['refused']} | " + " | ".join(rc) + " |")
        lines.append("")
    rr = [v for v in tuning["variants"] if v["name"] in ("baseline", "bge-reranker-base")]
    if len(rr) == 2:
        stats = tuning.get("rerankers", {})
        lines += ["## Rerankers (baseline otherwise)", "",
                  "| reranker | download MB | peak RAM MB | load s | s/query | reranked r@5 | reranked MRR | "
                  "reranked nDCG@10 | final recall | refused | real r@5 | real MRR |", "|" + "---|" * 12]
        for v, key in zip(rr, ("minilm", "bge-base")):
            s, real, m = v["summary"]["all"], v.get("real"), stats.get(key, {})
            rc = [f(real["reranked"]["r@5"]), f(real["reranked"]["mrr"])] if real else ["–"] * 2
            lines.append(f"| {RERANKERS[key]} | {m.get('download_mb', '–')} | {m.get('peak_rss_mb', '–')} | "
                         f"{m.get('load_s', '–')} | {m.get('s_per_query', '–')} | {f(s['reranked']['r@5'])} | "
                         f"{f(s['reranked']['mrr'])} | {f(s['reranked']['ndcg@10'])} | {f(s['final']['recall'])} | "
                         f"{s['refused']} | " + " | ".join(rc) + " |")
        if stats:
            lines += ["", "Peak RAM: whole process (Python + onnxruntime + model) scoring the baseline candidates of "
                          "the 60 tuning questions, one process per reranker; s/query over those candidates "
                          f"(~{next(iter(stats.values())).get('passages_per_query', '?')} passages)."]
        lines.append("")
    if base and base.get("real_rows"):
        lines += ["## Real set per question (baseline)", "", "| id | gold | reranked top 5 | first gold rank | "
                  "final recall |", "|---|---|---|---|---|"]
        for r in base["real_rows"]:
            if r["gold"]:
                rank = next((i for i, p in enumerate(r["reranked"], 1) if p in r["gold"]), None)
                lines.append(f"| {r['id']} | {', '.join(r['gold'])} | {', '.join(r['reranked'][:5])} | "
                             f"{rank or 'miss'} | {f(r['metrics']['final']['recall'])} |")
        gaps = [r for r in base["real_rows"] if not r["gold"]]
        if gaps:
            lines += ["", "**Corpus gaps (no gold, left out of the means).** Top 3 retrieved:", ""]
            lines += [f"- {r['id']}: " + "; ".join(t for t in r["top3_titles"]) for r in gaps]
        lines.append("")
    if heldout:
        hb = next(v for v in heldout["variants"] if v["name"] == "baseline")
        lines += [f"## Held-out 20 (baseline, run once: {heldout['timestamp']})", "", SUMMARY_HEAD,
                  "| heldout all | " + " | ".join(summary_cells(hb["summary"]["all"])) + " |", ""]
    if spot:
        lines += spot_lines(spot)
    return "\n".join(lines)


def spot_lines(spot: dict) -> list[str]:
    items = spot["items"]
    replaced = [f"{k} ({v['verdict']})" for k, v in items.items() if v.get("replaced")]
    lines = ["## Spot check (8 generated questions)", "",
             f"ok {spot['ok']}, bad {spot['bad']}, unfilled {spot['unfilled']}."]
    if replaced:
        lines.append(f"Replaced under B13 (verdict kept, no new item picked): {', '.join(replaced)}.")
    lines += [f"- {k}: {v['note']}" for k, v in items.items() if v["verdict"] == "bad"]
    return lines + [""]


def write_results() -> None:
    spot = json.loads(SPOT_CHECK.read_text()) if SPOT_CHECK.is_file() else None
    RESULTS.write_text(render(latest("tuning"), latest("heldout"), spot))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper-level retrieval eval on corpus v1.")
    ap.add_argument("--split", choices=["tuning", "heldout"], default="tuning")
    ap.add_argument("--only", action="append", help="run only this config name (repeatable)")
    ap.add_argument("--no-measure", action="store_true", help="skip reranker size/RAM/time measurement")
    ap.add_argument("--measure-reranker", help=argparse.SUPPRESS)
    ap.add_argument("--pairs", help=argparse.SUPPRESS)
    ap.add_argument("--render", action="store_true", help="only rebuild results.md from the saved runs")
    args = ap.parse_args(argv)
    if args.measure_reranker:
        print(json.dumps(measure_one(args.measure_reranker, Path(args.pairs))))
        return
    if args.render:
        write_results()
        return
    if args.split == "heldout" and list(RUNS_DIR.glob("retrieval_heldout_*.json")):
        raise SystemExit("The held-out set has been run already (evals/runs/retrieval_heldout_*.json): it runs once.")
    out = run(args.split, args.only, measure=not args.no_measure)
    print(f"raw: {out.relative_to(config.ROOT)}; tables: {RESULTS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
