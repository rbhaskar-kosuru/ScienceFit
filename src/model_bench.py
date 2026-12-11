"""Model bench (M1): score any model in a role on a fixed labelled set; each run appends one row to docs/models.md.

    python -m src.model_bench --role checker --model openai/gpt-oss-20b
    python -m src.model_bench --role judge --model qwen/qwen3.8-27b

checker: the v8 baseline answers with claim-check annotations (evals/runs/claimcheck_annotations.json: problem
sentences + answers labelled fine, PR #35). Catch = an annotated problem sentence removed; false alarm = any sentence
removed from an answer labelled fine (PR #35's "clear false removals" were a hand-checked subset of these).
judge: the locked half's stored inputs (evals/runs/judge_locked_inputs.jsonl), re-scorable for comparison only:
"seen" (the judge prompt was chosen before, but the set was already scored once). Catch = a labelled type failed;
false alarm = a type failed that the label doesn't name.

Calls are cached (src/eval_claim_check.py, src/eval_judge.py): a cache hit reports the latency and tokens measured
when it was made. Groq limits come from the x-ratelimit-* headers of a real call (counts only), else from the last
ones stored for that model in evals/runs/groq_limits.json. Seen sets compare models; they don't claim accuracy."""
import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from . import trace as tr

RUNS = config.ROOT / "evals" / "runs"
DOC = config.ROOT / "docs" / "models.md"
LIMITS = RUNS / "groq_limits.json"
CHECKER_ANSWERS = RUNS / "claimcheck_v8_baseline_2026-12-10.jsonl"
PRICE_SOURCE = "console.groq.com/docs/models, read 2026-12-11"
# USD per 1M tokens (input, output), Groq's published paid prices; the free tier costs $0.
PRICES = {"openai/gpt-oss-20b": (0.17, 0.36), "openai/gpt-oss-120b": (0.33, 0.71), "qwen/qwen3.8-27b": (0.80, 4.00)}
NOTES = {"openai/gpt-oss-120b": "reference only: it writes the answers",
         "qwen/qwen3.8-27b": "Groq preview model"}
HEADER = ("| Date | Role | Model | Set | Catches | Misses | False alarms | Latency p50 / p90 / max (ms) | "
          "Tokens in / out per call (median) | Calls | Errors | Timeouts | Groq limits (req/day, tokens/min) | "
          "Est. $ per 1,000 answers | Note |")


@dataclass
class Bench:
    role: str
    model: str
    set_name: str
    catches: int = 0
    misses: int = 0
    false_alarms: int = 0
    latencies: list = field(default_factory=list)
    tokens_in: list = field(default_factory=list)
    tokens_out: list = field(default_factory=list)
    calls: int = 0
    errors: int = 0
    timeouts: int = 0
    limits: dict = field(default_factory=dict)


def add_call(b: Bench, latency_ms, usage: dict, error: str | None) -> None:
    if latency_ms is not None:
        b.latencies.append(latency_ms)
    if usage:
        b.tokens_in.append(usage.get("prompt_tokens") or 0)
        b.tokens_out.append(usage.get("completion_tokens") or 0)
    if error:
        b.errors += 1
        b.timeouts += "timeout" in error.lower()


# --- checker ---

def checker_rows() -> list[dict]:
    from .eval_claim_check import annotations
    notes = annotations()
    ids = set(notes["problem"]) | set(notes["fine"])
    return [r for r in tr.read_traces(CHECKER_ANSWERS) if r["id"] in ids and not r["refused"]]


def bench_checker(model: str) -> Bench:
    from .eval_claim_check import annotations, checked_rows
    rows, checker = checked_rows(model, checker_rows())
    stats = model_stats_counts(rows, annotations())
    b = Bench("checker", model, f"claim-check annotations, {len(rows)} answers (seen)", **stats)
    for r in rows:
        if r["checked"]:
            add_call(b, r["latency_ms"], r["usage"], r["error"])
    b.calls, b.limits = checker.calls, checker.limits
    return b


def model_stats_counts(rows: list[dict], notes: dict) -> dict:
    problems = {(q, i) for q, idx in notes["problem"].items() for i in idx}
    removed = {(r["id"], int(i)) for r in rows for i in r["removed"]}
    return {"catches": len(problems & removed), "misses": len(problems - removed),
            "false_alarms": sum(1 for q, _ in removed if q in notes["fine"])}


# --- judge ---

def bench_judge(model: str) -> Bench:
    from .eval_judge import (
        LOCKED_INPUTS,
        CachedClient,
        input_from_row,
        judge_all,
        score,
    )
    from .judge import TYPES, make_client
    inputs = [input_from_row(r) for r in tr.read_traces(LOCKED_INPUTS)]
    if not inputs:
        raise SystemExit("no stored locked-half inputs: run python -m src.eval_judge locked first")
    client = CachedClient(make_client(model), step=f"bench judge {config.JUDGE_PROMPT_VERSION}")
    results, stopped = judge_all(client, inputs, config.JUDGE_PROMPT_VERSION)
    if stopped:
        print(stopped)
    s = score(results)
    b = Bench("judge", model, f"locked half, {len(inputs)} answers (seen)",
              catches=sum(s[t]["caught"] for t in TYPES),
              misses=sum(s[t]["labelled"] - s[t]["caught"] for t in TYPES),
              false_alarms=sum(s[t]["false_alarms"] for t in TYPES))
    for r in results:
        add_call(b, r.latency_ms, r.usage, r.error)
    b.calls, b.limits = client.calls, client.limits
    return b


# --- row ---

def stored_limits(model: str, seen: dict) -> dict:
    """Keeps the limit headers (counts only) of a real call; returns them, or the last stored for the model."""
    data = json.loads(LIMITS.read_text()) if LIMITS.is_file() else {}
    if seen:
        data[model] = {k: v for k, v in seen.items() if k in ("x-ratelimit-limit-requests",
                                                               "x-ratelimit-limit-tokens")}
        LIMITS.parent.mkdir(parents=True, exist_ok=True)
        LIMITS.write_text(json.dumps(data, indent=1) + "\n")
    return data.get(model, {})


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def cost_per_1000(model: str, tokens_in: float, tokens_out: float) -> str:
    if model not in PRICES:
        return "no published price"
    price_in, price_out = PRICES[model]
    return f"${1000 * (tokens_in * price_in + tokens_out * price_out) / 1e6:.2f} ($0 free tier)"


def row(b: Bench, date: str) -> str:
    lat = b.latencies
    latency = (f"{statistics.median(lat):.0f} / {percentile(lat, 0.9):.0f} / {max(lat):.0f}" if lat else "-")
    t_in = statistics.median(b.tokens_in) if b.tokens_in else 0
    t_out = statistics.median(b.tokens_out) if b.tokens_out else 0
    limits = stored_limits(b.model, b.limits)
    groq = (f"{limits['x-ratelimit-limit-requests']}, {limits['x-ratelimit-limit-tokens']}" if limits
            else "not seen (all cached)")
    cells = [date, b.role, f"`{b.model}`", b.set_name, b.catches, b.misses, b.false_alarms, latency,
             f"{t_in:.0f} / {t_out:.0f}", f"{b.calls} new, {len(lat)} measured", b.errors, b.timeouts, groq,
             cost_per_1000(b.model, t_in, t_out), NOTES.get(b.model, "")]
    return "| " + " | ".join(str(c) for c in cells) + " |"


def append_row(line: str, doc: Path = DOC) -> None:
    text = doc.read_text()
    if HEADER not in text:
        raise SystemExit(f"{doc.name} has no bench table header")
    doc.write_text(text.replace("<!-- bench rows end -->", line + "\n<!-- bench rows end -->"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score a model in a role on a fixed labelled set; one docs row.")
    ap.add_argument("--role", choices=["checker", "judge"], required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args(argv)
    bench = bench_checker(args.model) if args.role == "checker" else bench_judge(args.model)
    line = row(bench, tr.now()[:10])
    append_row(line)
    print(line)


if __name__ == "__main__":
    main()
