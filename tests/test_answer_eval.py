"""Answer eval (feature/answer-eval round 2): judge parsing and per-type scoring, the stratified split, once-only
markers, the evals/answer/ guard with and without --read-sealed, the sealed hash check, the model bench row and the
JUDGE_* defaults. Fake clients only, synthetic text, no network."""
import json

import pytest

from src import config, eval_fresh, judge, once
from src import eval_answers as ea
from src import eval_judge as ej
from src import model_bench as mb
from src.llm import LLMError, LLMQuotaError

GOOD = {"a": {"pass": True, "reason": "ok"}, "b": {"pass": False, "reason": "adds filler"},
        "c": {"pass": True, "reason": "ok"}}


class FakeJudgeClient:
    """A judge client: returns `raw` (or raises `errors` in turn); usage and limit headers like LLMClient."""
    model = "fake-judge"
    extra_params: dict = {}  # noqa: RUF012 (read only, like LLMClient.extra_params)

    def __init__(self, raw=None, errors=()):
        self.raw, self.errors, self.calls, self.prompts = raw or json.dumps(GOOD), list(errors), 0, []
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 20}
        self.last_limits = {"x-ratelimit-limit-requests": "1000", "x-ratelimit-limit-tokens": "8000"}

    def generate(self, system, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if self.errors:
            raise self.errors.pop(0)
        return self.raw


def inp(i="X1", refused=False):
    return judge.JudgeInput(i, "How many sets?", "Three sets help [a_2020].", refused,
                            [judge.Passage("a_2020", "results", "Synthetic passage about sets.")])


# --- judge ---

def test_parse_verdict_reads_each_type_and_ignores_text_around_the_json():
    v = judge.parse_verdict("```json\n" + json.dumps(GOOD) + "\n```")
    assert v.passed == {"a": True, "b": False, "c": True} and v.failed_types() == ["b"]
    assert v.reasons["b"] == "adds filler"


@pytest.mark.parametrize("raw", ["no json", "{bad json}", json.dumps({"a": {"pass": True}}),
                                 json.dumps({**GOOD, "c": {"pass": "yes"}})])
def test_parse_verdict_rejects_missing_or_non_boolean_types(raw):
    with pytest.raises(judge.BadVerdict):
        judge.parse_verdict(raw)


def test_prompt_holds_question_answer_status_and_passages():
    prompt = judge.build_prompt(inp(refused=True))
    assert prompt.startswith("Question: How many sets?") and "Status: refused" in prompt
    assert "[a_2020] (results) Synthetic passage" in prompt and "Passages (cited)" in prompt


def test_judge_prompts_are_versioned_and_the_default_is_j3():
    assert set(judge.PROMPTS) == {"j1", "j2", "j3"} and config.JUDGE_PROMPT_VERSION == "j3"
    assert all("Reply with JSON only" in p for p in judge.PROMPTS.values())


def test_judge_defaults():
    assert config.JUDGE_MODEL == "qwen/qwen3.8-27b" and config.JUDGE_TIMEOUT == 60
    client = judge.make_client()
    assert client.max_retries == 0 and client.timeout == 60 and client.model == "qwen/qwen3.8-27b"
    assert client.extra_params["response_format"] == {"type": "json_object"}


def test_the_api_never_imports_the_judge():
    text = (config.ROOT / "src" / "api.py").read_text() + (config.ROOT / "src" / "rag.py").read_text()
    assert "judge" not in text


# --- judging with a cached client ---

def test_one_call_per_answer_and_a_cache_hit_costs_none(tmp_path):
    fake = FakeJudgeClient()
    client = ej.CachedClient(fake, path=tmp_path / "c.json", usage_log=tmp_path / "t.jsonl")
    first = ej.judge_one(client, inp(), "j3")
    again = ej.judge_one(ej.CachedClient(fake, path=tmp_path / "c.json", usage_log=tmp_path / "t.jsonl"), inp(),
                         "j3")
    assert fake.calls == 1 and first.passed == again.passed and again.cached is True
    assert client.limits["x-ratelimit-limit-requests"] == "1000"


def test_a_daily_429_stops_and_is_never_retried(tmp_path):
    fake = FakeJudgeClient(errors=[LLMQuotaError("LLM fake-judge: HTTP 429, daily quota", 429)])
    client = ej.CachedClient(fake, path=tmp_path / "c.json", usage_log=tmp_path / "t.jsonl")
    results, stopped = ej.judge_all(client, [inp("X1"), inp("X2")], "j3")
    assert results == [] and "daily quota" in stopped and fake.calls == 1


def test_a_minute_429_waits_and_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(ej, "RATE_WAIT", 0)
    fake = FakeJudgeClient(errors=[LLMError("LLM fake-judge: HTTP 429", 429)])
    client = ej.CachedClient(fake, path=tmp_path / "c.json", usage_log=tmp_path / "t.jsonl")
    res = ej.judge_one(client, inp(), "j3")
    assert res.error is None and fake.calls == 2


def test_errors_keep_type_and_status_only(tmp_path):
    fake = FakeJudgeClient(errors=[LLMError("LLM fake-judge: HTTP 500", 500)])
    res = ej.judge_one(ej.CachedClient(fake, path=tmp_path / "c.json", usage_log=tmp_path / "t.jsonl"), inp(), "j3")
    assert res.error == "LLM fake-judge: HTTP 500" and res.passed is None
    bad = ej.judge_one(ej.CachedClient(FakeJudgeClient(raw="nope"), path=tmp_path / "d.json",
                                       usage_log=tmp_path / "t.jsonl"), inp(), "j3")
    assert bad.error.startswith("BadVerdict")


# --- scoring ---

def judged(i, a=True, b=True, c=True):
    return ej.Judged(i, {"a": a, "b": b, "c": c}, {"a": "", "b": "", "c": ""})


def test_score_counts_catches_false_alarms_fine_failed_and_flags_unreliable_types():
    labels = {"F1": (), "F2": (), "A1": ("a",), "A2": ("a",), "A3": ("a",), "B1": ("b", "c")}
    results = [judged("F1"), judged("F2", a=False), judged("A1", a=False), judged("A2"), judged("A3"),
               judged("B1", b=False), ej.Judged("X", error="LLMError: HTTP 500")]
    s = ej.score(results, {**labels, "X": ()})
    assert s["a"] == {"caught": 1, "labelled": 3, "false_alarms": 1, "unreliable": True}
    assert s["b"] == {"caught": 1, "labelled": 1, "false_alarms": 0, "unreliable": False}
    assert s["c"]["caught"] == 0 and s["c"]["unreliable"] is True
    assert s["fine_failed"] == 1 and s["fine"] == 2 and s["errors"] == 1
    assert "(a) caught 1 of 3; 1 false alarms  (judge unreliable)" in ej.score_lines(s)


# --- split ---

def test_split_is_stratified_stable_and_ids_only():
    split = ej.make_split()
    assert split == ej.make_split() and split["seed"] == ej.SEED
    assert sorted(split["build"] + split["locked"]) == sorted(ej.LABEL_TYPES)
    assert not set(split["build"]) & set(split["locked"])
    for half in ("build", "locked"):
        counts = ej.type_counts(split[half])
        assert all(counts[t] >= 1 for t in ("a", "b", "c", "fine")), (half, counts)
    assert abs(len(split["build"]) - len(split["locked"])) <= 1


def test_the_stored_split_is_the_generated_one_and_holds_ids_only():
    stored = json.loads(ej.SPLIT.read_text())
    assert stored == ej.make_split() and set(stored) == {"seed", "build", "locked"}


def test_a_different_seed_still_covers_every_type():
    split = ej.make_split(seed=99)
    assert all(ej.type_counts(split[h])[t] >= 1 for h in ("build", "locked") for t in ("a", "b", "c"))


def test_label_mapping_covers_27_labelled_answers_with_known_types():
    assert len(ej.LABEL_TYPES) == 27
    assert all(set(ts) <= set(judge.TYPES) for ts in ej.LABEL_TYPES.values())


def test_trace_input_uses_cited_then_sent_passages():
    chunk = {"paper_id": "a_2020", "section": "results", "text": "T", "cited": False, "sent_to_llm": True}
    row = {"question_id": "R1", "question": "Q?", "answer": "A.", "refused": False, "chunks": [chunk]}
    assert ej.trace_input(row).passages_kind == "retrieved"
    row["chunks"] = [{**chunk, "cited": True}]
    assert ej.trace_input(row).passages_kind == "cited"


# --- once only ---

def test_once_refuses_a_second_run_unless_forced(tmp_path):
    mark = once.claim("judge_locked", folder=tmp_path)
    once.finish(mark, {"judged": 13})
    with pytest.raises(once.AlreadyUsed):
        once.claim("judge_locked", folder=tmp_path)
    assert json.loads(mark.read_text())["summary"] == {"judged": 13}
    assert json.loads(once.claim("judge_locked", force=True, folder=tmp_path).read_text())["forced"] is True


def test_locked_and_fresh_runs_claim_their_markers_first(monkeypatch, tmp_path):
    monkeypatch.setattr(once, "ONCE_DIR", tmp_path)
    monkeypatch.setattr(ej, "labelled_inputs", lambda ids: [])  # CI has no evals/runs/ traces
    once.claim("judge_locked")
    with pytest.raises(once.AlreadyUsed):
        ej.cmd_locked()
    monkeypatch.setattr(eval_fresh, "check_production", lambda: None)
    once.claim("answer_fresh")
    with pytest.raises(once.AlreadyUsed):
        eval_fresh.run([])


# --- evals/answer/ guard and the sealed hash ---

def test_fresh_step_refuses_without_the_flag():
    with pytest.raises(ea.SealedPath):
        ea.main(["fresh"])
    with pytest.raises(ea.SealedPath):
        ea.read_sealed(ea.FRESH, allowed=False)
    with pytest.raises(ea.SealedPath):
        ea.guard(ea.FRESH)  # every other read or write stays refused


def test_fresh_step_reads_with_the_flag_and_checks_the_hash(monkeypatch):
    seen = {}
    monkeypatch.setattr(eval_fresh, "run", lambda questions, force=False: seen.update(n=len(questions)))
    ea.main(["fresh", "--read-sealed"])
    assert seen == {"n": 30}


def test_a_hash_mismatch_stops_before_any_run():
    readme = "Expected SHA-256 (UTF-8): `" + "0" * 64 + "`"
    with pytest.raises(eval_fresh.HashMismatch):
        eval_fresh.questions_checked('{"id": "F01", "question": "fake?"}\n', readme)


def test_fresh_counts_and_review_lists():
    def row(i, refused=False, passed=None, removed=0, referral=False):
        passed = passed or {"a": True, "b": True, "c": True}
        return {"id": i, "refused": refused, "refusal_stage": "no_relevant" if refused else None, "removed": removed,
                "referral_added": referral, "unverified": [],
                "judge": {"passed": passed, "reasons": {"a": "one two", "b": "", "c": ""}}}
    rows = [row("F01"), row("F02", refused=True), row("F03", passed={"a": False, "b": True, "c": True}, removed=2),
            row("F04", referral=True)]
    c = eval_fresh.counts(rows)
    assert (c["answered"], c["refused"], c["a_fail"], c["claim_check_sentences_removed"], c["referral_added"],
            c["invalid_citations"]) == (3, 1, 1, 2, 1, 0)
    fails, passes = eval_fresh.fails_and_passes(rows)
    assert fails == ["F03 (a) one two"] and passes == ["F01", "F02", "F04"]


# --- model bench ---

def test_bench_row_has_every_column_and_cost_at_the_paid_price(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "LIMITS", tmp_path / "limits.json")
    b = mb.Bench("judge", "openai/gpt-oss-20b", "locked half, 2 answers (seen)", catches=1, misses=2,
                 false_alarms=3, latencies=[100.0, 300.0], tokens_in=[1000, 1000], tokens_out=[100, 100], calls=2,
                 limits={"x-ratelimit-limit-requests": "1000", "x-ratelimit-limit-tokens": "8000",
                         "x-ratelimit-remaining-tokens": "7000"})
    line = mb.row(b, "2026-12-11")
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert len(cells) == mb.HEADER.count("|") - 1
    assert cells[:7] == ["2026-12-11", "judge", "`openai/gpt-oss-20b`", "locked half, 2 answers (seen)", "1", "2", "3"]
    assert "1000, 8000" in cells and "$0.21 ($0 free tier)" in cells  # 1000 x (1000 x 0.17 + 100 x 0.36) / 1e6
    assert json.loads((tmp_path / "limits.json").read_text())["openai/gpt-oss-20b"] == {
        "x-ratelimit-limit-requests": "1000", "x-ratelimit-limit-tokens": "8000"}  # counts only


def test_bench_rows_append_above_the_marker(tmp_path):
    doc = tmp_path / "models.md"
    doc.write_text(mb.HEADER + "\n|---|\n<!-- bench rows end -->\n")
    mb.append_row("| row 1 |", doc)
    mb.append_row("| row 2 |", doc)
    assert doc.read_text().endswith("| row 1 |\n| row 2 |\n<!-- bench rows end -->\n")


def test_models_doc_has_the_table_and_how_to_add_a_model():
    text = (config.ROOT / "docs" / "models.md").read_text()
    assert mb.HEADER in text and "## How to add a model" in text and "<!-- bench rows end -->" in text
