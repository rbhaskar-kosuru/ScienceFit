"""Label a stratified sample of curate candidates against config.CURATE_SCOPE with the configured LLM (gpt-oss-120b).

    python -m evals.gate_label evals/runs/gate_pool_2026-11-27.csv           # sample (once), then label; resumable
    python -m evals.gate_label evals/runs/gate_pool_2026-11-27.csv --relabel # re-ask items a scope change may flip

The prompt and parser live in src/scope_check.py, shared with curate's LLM check. One fresh-context call per
candidate. Labels go to evals/gate_labels.json after every call (IDs, titles, labels: no abstracts), so a stop on
Groq's daily limit loses nothing: run the same command again to resume. Tokens are counted per day; a run stops
at DAILY_BUDGET (Groq free tier: 200K/day).

Scope v2 (2026-11-27) added bodyweight/band/kettlebell/suspension loads and nutrition with muscle outcomes. It only
widens "in", so an earlier "in" stands; --relabel re-asks the earlier "out" items that weren't clinical or animal.
"""
import csv
import json
import random
import re
import sys

from src import config
from src.llm import LLMClient, LLMError
from src.redact import redact
from src.scope_check import (DAILY_BUDGET, EXTRA, MAX_CHARS, POPULATIONS, SCOPE_VERSION, SYSTEM,  # noqa: F401
                             ask, ask_patiently, over_budget, parse)

SEED = 42
LABELS = config.ROOT / "evals" / "gate_labels.json"
SAMPLE = config.ROOT / "evals" / "runs" / "gate_sample.json"  # sampled IDs + strata (no text, but kept with the pool)
STRATA = {"clear_reject": 42, "near_reject": 70, "near_pass": 60, "clear_pass": 80}  # 252: what ~150K tokens buys
HELD_OUT = 1 / 3
NOT_FLIPPABLE = re.compile(r"animal|rats?\b|mice|mouse|rodent|in vitro|cell", re.I)  # reasons scope v2 can't change


def strata(row: dict) -> str:
    count = lambda s: len([t for t in s.split("; ") if t])
    near = count(row["gate_include"]) == 1 or count(row["gate_exclude"]) == 1
    return ("near_" if near else "clear_") + ("pass" if row["gate_pass"] == "True" else "reject")


def draw_sample(rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    picked = []
    for name, n in STRATA.items():
        group = sorted((r for r in rows if strata(r) == name), key=lambda r: r["openalex_id"])
        picked += [{"openalex_id": r["openalex_id"], "stratum": name} for r in rng.sample(group, min(n, len(group)))]
    ids = sorted(p["openalex_id"] for p in picked)
    held = set(random.Random(SEED + 1).sample(ids, round(len(ids) * HELD_OUT)))
    for p in picked:
        p["split"] = "heldout" if p["openalex_id"] in held else "tuning"
    return picked


def needs_relabel(item: dict) -> bool:
    """An earlier-scope "out" that the wider scope might turn "in": not clinical, not animal or cell work."""
    return (item.get("scope_version", 1) < SCOPE_VERSION and item["label"] == "out"
            and item["population"] != "clinical" and not NOT_FLIPPABLE.search(item["reason"]))


def main(pool_path: str, relabel: bool = False) -> int:
    rows = {r["openalex_id"]: r for r in csv.DictReader(open(pool_path))}
    if SAMPLE.exists():
        sample = json.loads(SAMPLE.read_text())
    else:
        sample = draw_sample(list(rows.values()))
        SAMPLE.write_text(json.dumps(sample, indent=1))
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {"tokens_used": 0, "items": []}
    client = LLMClient(extra_params=EXTRA)
    save = lambda: LABELS.write_text(json.dumps(labels, indent=1, ensure_ascii=False))
    if relabel:
        todo = [it for it in labels["items"] if needs_relabel(it)]
        flipped = 0
        for item in todo:
            if over_budget(labels):
                break
            try:
                result = ask_patiently(client, rows[item["openalex_id"]], labels)
            except LLMError as e:
                print(f"Paused: {redact(e)[:200]}. Run the same command again to resume.")
                break
            if result:
                flipped += result["label"] != item["label"]
                item.update({"label_scope_v1": item["label"], **result, "scope_version": SCOPE_VERSION})
                save()
        left = sum(needs_relabel(it) for it in labels["items"])
        print(f"Re-labelled {len(todo) - left} of {len(todo)} ({flipped} changed). Tokens used: {labels['tokens_used']}.")
        return 0 if not left else 1
    done = {item["openalex_id"] for item in labels["items"]}
    for s in sample:
        if s["openalex_id"] in done:
            continue
        if over_budget(labels):
            break
        row = rows[s["openalex_id"]]
        try:
            result = ask_patiently(client, row, labels)
        except LLMError as e:
            print(f"Paused: {redact(e)[:200]}. Run the same command again to resume.")
            break
        if result is None:
            print(f"  unparseable twice: {s['openalex_id']}")
            continue
        labels["items"].append({"openalex_id": s["openalex_id"], "title": row["title"], "stratum": s["stratum"],
                                "split": s["split"], **result, "scope_version": SCOPE_VERSION})
        save()
        if len(labels["items"]) % 20 == 0:
            print(f"  {len(labels['items'])} labelled, {labels['tokens_used']} tokens")
    n = len(labels["items"])
    save()
    print(f"Labelled {n} of {len(sample)}. Tokens used: {labels['tokens_used']}.")
    return 0 if n == len(sample) else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], relabel="--relabel" in sys.argv[2:]))
