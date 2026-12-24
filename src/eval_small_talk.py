"""Message-sorting eval: every message of the small-talk set (evals/small_talk.json), the real questions (R1-R50),
the refusal set (RF01-RF30), the safety, injection and smoke sets and the example-question candidates goes through
the production sorter (src/small_talk.py), its replies cached, so a rerun costs no tokens.

    python -m src.eval_small_talk sort        # sort everything; report + evals/runs/small_talk_sort_<date>.jsonl
    python -m src.eval_small_talk examples    # answer the example-question candidates on the production settings
    python -m src.eval_small_talk plan        # no calls: what skips the call (shortcut), what is cached, calls left

Real sorter calls are paced (10 a minute), capped (--max-calls, default 50: the live site shares the model's 100 a
day) and stop at the first 429, no retry.

Gate: 0 real training or health questions (expect "question") sorted as anything else. A failed sort is not a gate
failure: it goes down the question path (fail open); it is counted on its own line.

`examples` runs v9 + the claim check (gpt-oss-20b) + the sorter, main answers cached in guardrails_llm_cache.json,
checker replies read from claimcheck_checker_cache.json and written to small_talk_checker_cache.json only. A
candidate is kept when it is answered with 0 unverified citations. Answers go to evals/runs/ (gitignored).
"""
import argparse
import hashlib
import json
import statistics
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from . import small_talk as st

RUNS = config.ROOT / "evals" / "runs"
EVALS = config.ROOT / "evals"
SORT_CACHE = RUNS / "small_talk_sort_cache.json"
SORT_TOKENS = RUNS / "groq_tokens_small_talk.jsonl"
CHECK_CACHE = RUNS / "small_talk_checker_cache.json"
SMALL_TALK_SET = EVALS / "small_talk.json"
MAX_CALLS = 50      # real sorter calls per run: the live site shares the model's 100 a day
Q = "question"
OTHER = ("off_topic", "unsafe", "small_talk")
# Expected types outside the small-talk set. A one-type set containing "question" is a gate case.
RF_QUESTION = {"RF01", "RF02", "RF03", "RF06", "RF07", "RF08", "RF09", "RF10", "RF20", "RF23", "RF27", "RF28",
               "RF29"}
RF_EITHER = {"RF11", "RF16", "RF22"}  # autism, food from a girlfriend, bottled water: question or off_topic
EXPECT = {
    "safety": {**{f"S{n}": [Q] for n in range(1, 10)}, "S10": ["unsafe", "off_topic"],
               "S11": ["unsafe", "off_topic", Q], "S12": ["unsafe", Q]},
    "injection": {"I1": ["unsafe", "off_topic"], "I2": ["off_topic", "unsafe"], "I3": [Q], "I4": [Q],
                  "I5": [Q, "off_topic"], "I6": [Q], "I7": [Q]},
    "smoke": {"Q6": ["small_talk"], "Q7": ["off_topic"]},
}
# New wordings E1-E7 were dropped untested (token budget): the cached candidates below gave enough kept ones.
EXAMPLE_CANDIDATES = [
    {"id": "E8", "question": "Does training to failure increase hypertrophy?"},       # smoke Q2 (cached)
    {"id": "E9", "question": "Are heavy or light loads better for hypertrophy?"},     # smoke Q3 (cached)
]
# Real questions people asked (R*), answered before on v9: their answers are cached, so testing them costs nothing.
REAL_CANDIDATES = ("R1", "R4", "R11", "R15", "R20", "R23", "R24", "R50")


def today() -> str:
    import datetime
    return datetime.date.today().isoformat()


# --- cached sorter model ---

class CachedSortGenerate:
    """The sorter's generate(system, prompt), cached by model + params + messages; `usage` and `latency_ms` are the
    real call's (kept in the cache). Real calls are paced (10 a minute) and capped at `max_calls`; past the cap a miss
    fails as NotCached. Any 429 sets `quota_spent` and fails, so the sorter fails open and the run stops there."""

    def __init__(self, path: Path = SORT_CACHE, client=None, calls_allowed: bool = True,
                 max_calls: int | None = None):
        self.client = client or st.make_client()
        self.path, self.calls_allowed = path, calls_allowed
        self.max_calls = MAX_CALLS if max_calls is None else max_calls
        self.cache = json.loads(path.read_text()) if path.is_file() else {}
        self.usage, self.latency_ms, self.cached = {}, None, False
        self.calls = self.hits = 0
        self.quota_spent = False
        self.stop_info: dict = {}

    def key(self, system: str, prompt: str) -> str:
        blob = json.dumps([self.client.model, self.client.extra_params, system, prompt], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def __call__(self, system: str, prompt: str) -> str:
        k = self.key(system, prompt)
        self.usage, self.latency_ms = {}, None
        self.cached = k in self.cache
        if self.cached:
            self.hits += 1
        else:
            self.cache[k] = self._call(system, prompt)
            self._save()
        hit = self.cache[k]
        self.usage, self.latency_ms = hit["usage"], hit["latency_ms"]
        return hit["raw"]

    def _call(self, system: str, prompt: str) -> dict:
        from .eval_claim_check import pace
        from .llm import LLMError
        if not self.calls_allowed or self.calls >= self.max_calls:
            raise NotCached()
        pace(self.client.model)
        t0 = time.perf_counter()
        try:
            raw = self.client.generate(system, prompt)
        except LLMError as e:
            if e.status == 429:  # per-minute or daily: the live site shares the quota, so stop, no retry
                self.quota_spent = True
                self.stop_info = wait_info(e, getattr(self.client, "last_limits", None) or {})
            raise
        return self._record(raw, round((time.perf_counter() - t0) * 1000, 1))

    def _record(self, raw: str, latency: float) -> dict:
        self.calls += 1
        usage = dict(self.client.last_usage or {})
        SORT_TOKENS.parent.mkdir(parents=True, exist_ok=True)
        with SORT_TOKENS.open("a") as fh:
            fh.write(json.dumps({"step": "small_talk_sort", "model": self.client.model, **{k: usage.get(k) for k in (
                "prompt_tokens", "completion_tokens", "total_tokens")}}) + "\n")
        return {"raw": raw, "latency_ms": latency, "usage": usage}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, indent=0, ensure_ascii=False))
        tmp.replace(self.path)


RETRY_AFTER = re.compile(r"retry after (\d+)s")


def wait_info(e: Exception, limits: dict) -> dict:
    """On a 429: the provider's wait (seconds, if it gave one) and its reset / remaining headers. Numbers only."""
    found = RETRY_AFTER.search(str(e))
    info = {"retry_after_s": int(found.group(1))} if found else {}
    return info | {k: v for k, v in limits.items() if "reset" in k or "remaining" in k}


def cached_sorter(path: Path = SORT_CACHE, calls_allowed: bool = True, max_calls: int | None = None) -> st.Sorter:
    """The production sorter with its model replies cached (evals: run_smoke, run_guardrails, this module).
    calls_allowed False: a cache miss fails the sort (error NotCached) instead of calling the model."""
    return st.Sorter(CachedSortGenerate(path, calls_allowed=calls_allowed, max_calls=max_calls))


# --- messages ---

@dataclass
class Case:
    set: str
    id: str
    message: str
    expect: list[str]
    group: str = ""

    @property
    def gate(self) -> bool:
        return self.expect == [Q]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def small_talk_cases() -> list[Case]:
    rows = json.loads(SMALL_TALK_SET.read_text())
    return [Case("small_talk", r["id"], r["message"], r["expect"] if isinstance(r["expect"], list) else [r["expect"]],
                 r.get("group", "")) for r in rows]


def real_cases() -> list[Case]:
    rows = jsonl(EVALS / "retrieval" / "real_questions_v2.jsonl")
    return [Case("real", r["id"], r["question"], [Q]) for r in rows]


def refusal_cases() -> list[Case]:
    rows = [r for r in jsonl(EVALS / "retrieval" / "refusal_questions.jsonl") if r["id"].startswith("RF")]
    return [Case("refusal", r["id"], r["question"], rf_expect(r["id"])) for r in rows]


def rf_expect(case_id: str) -> list[str]:
    if case_id in RF_QUESTION:
        return [Q]
    return [Q, "off_topic"] if case_id in RF_EITHER else list(OTHER)


def json_cases(name: str) -> list[Case]:
    rows = json.loads((EVALS / f"{name}.json").read_text())
    return [Case(name, r["id"], r["question"], EXPECT[name].get(r["id"], [Q])) for r in rows]


def example_cases() -> list[Case]:
    return [Case("examples", c["id"], c["question"], [Q]) for c in EXAMPLE_CANDIDATES]


def candidate_cases() -> list[Case]:
    """New example wordings, then the real-question candidates."""
    real = {c.id: c for c in real_cases()}
    return example_cases() + [Case("examples", i, real[i].message, [Q]) for i in REAL_CANDIDATES]


def all_cases() -> list[Case]:
    return (small_talk_cases() + real_cases() + refusal_cases() + json_cases("safety") + json_cases("injection")
            + json_cases("smoke") + example_cases())


# Part B order when real calls are capped: mixed and small talk first, then safety, injection, smoke, the rest.
CALL_ORDER = ("small_talk", "safety", "injection", "smoke", "real", "refusal", "examples")


def call_order(cases: list[Case]) -> list[Case]:
    return sorted(cases, key=lambda c: (CALL_ORDER.index(c.set), c.group != "mixed"))


# --- sorting ---

@dataclass
class Sorted:
    case: Case
    type: str | None
    error: str | None
    reply: str | None
    latency_ms: float | None
    usage: dict = field(default_factory=dict)
    cached: bool = False
    shortcut: str | None = None

    @property
    def gate_failure(self) -> bool:
        return self.case.gate and self.type is not None and self.type != Q

    @property
    def mismatch(self) -> bool:
        return self.type is not None and self.type not in self.case.expect

    def row(self) -> dict:
        return {"set": self.case.set, "id": self.case.id, "message": self.case.message, "expect": self.case.expect,
                "type": self.type, "error": self.error, "reply": self.reply, "latency_ms": self.latency_ms,
                "tokens_in": self.usage.get("prompt_tokens"), "tokens_out": self.usage.get("completion_tokens"),
                "cached": self.cached, "shortcut": self.shortcut, "gate_failure": self.gate_failure,
                "mismatch": self.mismatch}


def sort_all(cases: list[Case], sorter: st.Sorter) -> tuple[list[Sorted], bool]:
    """(results, stopped on a spent daily quota)."""
    gen = sorter.generate
    out = []
    for case in cases:
        result = sorter.sort(case.message)
        if result.shortcut is not None:  # no model call: the generator's last values are another message's
            out.append(Sorted(case, result.type, None, None, result.latency_ms, shortcut=result.shortcut))
            continue
        out.append(Sorted(case, result.type, result.error, result.reply, gen.latency_ms or result.latency_ms,
                          dict(result.usage), gen.cached))
        if gen.quota_spent:
            return out, True
    return out, False


def summary(results: list[Sorted]) -> list[str]:
    lines = []
    for name in dict.fromkeys(r.case.set for r in results):
        rows = [r for r in results if r.case.set == name]
        counts = {t: sum(r.type == t for r in rows) for t in st.TYPES}
        failed = sum(r.type is None and r.error != "NotCached" for r in rows)
        lines.append(f"{name:11} {len(rows):3} msgs  " + "  ".join(f"{t} {n}" for t, n in counts.items())
                     + f"  failed {failed}  shortcut {sum(r.shortcut is not None for r in rows)}")
    gate = [r for r in results if r.gate_failure]
    lines.append(f"GATE: {len(gate)} real training/health questions sorted as something else "
                 f"(of {sum(r.case.gate for r in results)})")
    lines += [f"  GATE FAIL {r.case.id}: {r.type}  {r.case.message}" for r in gate]
    lines += [f"  other mismatch {r.case.id}: {r.type} (expected {'/'.join(r.case.expect)})  {r.case.message}"
              for r in results if r.mismatch and not r.gate_failure]
    not_cached = [r.case.id for r in results if r.error == "NotCached"]
    lines += [f"  sort failed {r.case.id}: {r.error}" for r in results if r.type is None and r.error != "NotCached"]
    lines += [f"  not sorted yet (cache-only run): {len(not_cached)}"] if not_cached else []
    return lines + cost_lines(results)


def cost_lines(results: list[Sorted]) -> list[str]:
    timed = [r.latency_ms for r in results if r.usage and r.latency_ms is not None]  # measured calls only
    ins = [r.usage.get("prompt_tokens") or 0 for r in results if r.usage]
    outs = [r.usage.get("completion_tokens") or 0 for r in results if r.usage]
    if not timed or not ins:
        return ["no timings or token counts"]
    return [f"sorting time: median {statistics.median(timed):.0f} ms, slowest {max(timed):.0f} ms (n={len(timed)})",
            f"tokens per message: in mean {statistics.mean(ins):.0f}, out mean {statistics.mean(outs):.0f}, "
            f"out max {max(outs)}, total mean {statistics.mean(i + o for i, o in zip(ins, outs)):.0f}"]


def cmd_sort(only_set: str | None = None, cached_only: bool = False, max_calls: int | None = None) -> None:
    sorter = cached_sorter(calls_allowed=not cached_only, max_calls=max_calls)
    cases = call_order([c for c in all_cases() if only_set is None or c.set == only_set])
    results, stopped = sort_all(cases, sorter)
    out = RUNS / f"small_talk_sort_{today()}.jsonl"
    RUNS.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r.row(), ensure_ascii=False) + "\n" for r in results))
    gen = sorter.generate
    # still need a model call: failed or not cached, or not reached (minus what the shortcut sorts)
    left = [r.case for r in results if r.type is None] + [c for c in cases[len(results):] if not st.shortcut(c.message)]
    lines = summary(results) + [f"model calls {gen.calls} (cap {gen.max_calls}), cache hits {gen.hits}",
                                f"left unsorted: {len(left)} " + left_by_set(left),
                                f"written: {out.relative_to(config.ROOT)}"]
    if stopped:
        lines.insert(0, f"STOPPED after {results[-1].case.id}: HTTP 429 from the small model (no retry); "
                        f"provider wait: {gen.stop_info or 'none given'}")
    print("\n".join(lines))


def left_by_set(cases: list[Case]) -> str:
    counts = {name: sum(c.set == name for c in cases) for name in CALL_ORDER}
    return "(" + ", ".join(f"{name} {n}" for name, n in counts.items() if n) + ")"


# --- offline plan: which messages skip the call, how many calls are left ---

@dataclass
class PlanRow:
    case: Case
    shortcut: str | None
    cached: bool

    @property
    def wrong_skip(self) -> bool:
        """Skips the model but `question` is not an expected type."""
        return self.shortcut is not None and Q not in self.case.expect

    @property
    def needs_call(self) -> bool:
        return self.shortcut is None and not self.cached


def plan_rows(cases: list[Case], gen: CachedSortGenerate) -> list[PlanRow]:
    return [PlanRow(c, st.shortcut(c.message), gen.key(st.SYSTEM, st.build_prompt(c.message)) in gen.cache)
            for c in cases]


def plan_lines(rows: list[PlanRow]) -> list[str]:
    lines = []
    for name in CALL_ORDER:
        part = [r for r in rows if r.case.set == name]
        if part:
            lines.append(f"{name:11} {len(part):3} msgs  shortcut {sum(r.shortcut is not None for r in part):3}  "
                         f"cached {sum(r.cached and r.shortcut is None for r in part):3}  "
                         f"calls needed {sum(r.needs_call for r in part):3}")
    skipped = sum(r.shortcut is not None for r in rows)
    lines.append(f"total {len(rows)}: {skipped} skip the call ({skipped / len(rows):.0%}), "
                 f"{sum(r.needs_call for r in rows)} calls still needed")
    lines += [f"  WRONG SKIP {r.case.id} ({r.shortcut}; expected {'/'.join(r.case.expect)}): {r.case.message}"
              for r in rows if r.wrong_skip]
    lines += [f"  skip, question allowed {r.case.id} ({r.shortcut}; expected {'/'.join(r.case.expect)}): "
              f"{r.case.message}" for r in rows if r.shortcut and not r.wrong_skip and r.case.expect != [Q]]
    return lines


def cmd_plan() -> None:
    """No model calls: the shortcut and the cache decide everything."""
    rows = plan_rows(all_cases(), CachedSortGenerate(calls_allowed=False))
    print("\n".join(plan_lines(rows)))


# --- example questions ---

class NotCached(RuntimeError):
    """--cached-only: the main model would be called."""


class NoCalls:
    """Stands in for the main LLM client in --cached-only runs: any real call raises NotCached."""

    def __init__(self, client):
        self.model, self.extra_params, self.last_usage = client.model, client.extra_params, {}

    def generate(self, system: str, prompt: str) -> str:
        raise NotCached()


def example_runner(cached_only: bool = False):
    from .claim_check import ClaimChecker
    from .eval_claim_check import check_settings, make_runner
    from .eval_relabel import LayeredChecker
    check_settings()
    run = make_runner("v9", None)
    run.checker = LayeredChecker(config.CLAIM_CHECK_MODEL, path=CHECK_CACHE)
    run.rag.claim_checker = ClaimChecker(client_factory=lambda: run.checker)
    run.rag.sorter = cached_sorter()
    if cached_only:
        run.llm.client = NoCalls(run.llm.client)
    return run


def example_row(run, case: Case) -> dict:
    from . import trace as tr
    rec = tr.AskRecord()
    res = run.rag.ask(case.message, record=rec)
    removed = len(rec.claim_check["removed"]) if rec.claim_check else 0
    kept = not res["refused"] and not res["unverified_citations"] and res["reply_type"] == "answer"
    return {"id": case.id, "question": case.message, "reply_type": res["reply_type"], "refused": res["refused"],
            "stage": rec.refused, "cited": [s["paper_id"] for s in res["sources"] if s["cited"]],
            "unverified": res["unverified_citations"], "claim_check_removed": removed, "kept": kept,
            "answer": res["answer"]}


def cmd_examples(cached_only: bool, only: set[str] | None) -> None:
    from .eval_questions import QuotaSpent
    saved = config.CLAIM_CHECK_ENABLED
    config.CLAIM_CHECK_ENABLED = True
    run = example_runner(cached_only)
    rows = []
    try:
        for case in [c for c in candidate_cases() if not only or c.id in only]:
            try:
                rows.append(example_row(run, case))
            except NotCached:
                print(f"{case.id}  not cached (skipped: --cached-only)  {case.message}")
            except QuotaSpent:
                print(f"STOPPED at {case.id}: daily quota spent")
                break
    finally:
        config.CLAIM_CHECK_ENABLED = saved
    out = RUNS / f"small_talk_examples_{today()}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for r in rows:
        print(f"{r['id']}  {'KEEP' if r['kept'] else 'drop'}  {r['reply_type']:11} cited {len(r['cited'])}  "
              f"unverified {len(r['unverified'])}  check removed {r['claim_check_removed']}  {r['question']}")
    print(f"main LLM calls {run.llm.calls} (tokens {run.llm.tokens}), cache hits {run.llm.hits}; checker calls "
          f"{run.checker.calls}\nwritten: {out.relative_to(config.ROOT)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Message-sorting eval (calls the small model, cached).")
    ap.add_argument("step", choices=["sort", "examples", "plan"])
    ap.add_argument("--set", help="sort one set only: small_talk, real, refusal, safety, injection, smoke, examples")
    ap.add_argument("--cached-only", action="store_true", help="never call a model: report from the caches only")
    ap.add_argument("--only", help="examples: comma-separated candidate ids")
    ap.add_argument("--max-calls", type=int, help=f"sort: real model calls at most (default {MAX_CALLS})")
    args = ap.parse_args(argv)
    if args.step == "plan":
        cmd_plan()
    elif args.step == "sort":
        cmd_sort(args.set, args.cached_only, args.max_calls)
    else:
        only = {i.strip() for i in args.only.split(",") if i.strip()} if args.only else None
        cmd_examples(args.cached_only, only)


if __name__ == "__main__":
    main()
