"""Answer error analysis: the sealed fresh set, the evals/answer/ guard, the trace writer, the final-list rule, one
run with fakes, the review file and reading labels back. Fake store, reranker and LLM; synthetic text only."""
import hashlib
import json
import re

import pytest

from src import config
from src import eval_answers as ea
from src import trace as tr
from src.answer_review import apply_labels, parse_labels, render_review, sentences
from src.rag import RAG
from tests.test_pipeline import FakeReranker, FakeStore, hit

FRESH = config.ROOT / "evals" / "answer" / "fresh_questions.jsonl"
FRESH_SHA = "f0cd4186215357eb5126539b35a83c9e3de7698f0cfb9285882e114000cf160d"
IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")


# --- sealed fresh set (read as bytes here only; the eval never loads it) ---

def test_fresh_set_is_30_questions_with_the_recorded_hash():
    rows = [json.loads(line) for line in FRESH.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [f"F{i:02d}" for i in range(1, 31)]
    assert all(set(r) == {"id", "question", "written_at"} for r in rows)
    joined = "\n".join(r["question"] for r in rows)
    assert hashlib.sha256(joined.encode("utf-8")).hexdigest() == FRESH_SHA


@pytest.mark.parametrize("path", [
    config.ROOT / "evals" / "answer" / "fresh_questions.jsonl",
    config.ROOT / "evals" / "answer",
    config.ROOT / "evals" / "answer" / "sub" / "x.json",
    config.ROOT / "evals" / "runs" / ".." / "answer" / "fresh_questions.jsonl",
])
def test_guard_refuses_any_path_under_evals_answer(path):
    with pytest.raises(ea.SealedPath):
        ea.guard(path)


def test_guard_allows_runs_and_the_cli_refuses_sealed_paths(tmp_path):
    assert ea.guard(config.ROOT / "evals" / "runs" / "x.json")
    with pytest.raises(ea.SealedPath):
        ea.main(["labels", "--review", str(FRESH), "--traces", str(tmp_path / "t.jsonl")])
    with pytest.raises(ea.SealedPath):
        ea.main(["run", "--plan", str(config.ROOT / "evals" / "answer" / "plan.json")])


# --- trace writer ---

def sample_trace(**kw) -> tr.Trace:
    reranked = [{**hit("smith_2020", 0, section="results", search_score=0.8), "relevance": 0.9, "logit": 2.2},
                {**hit("Jones_2019", 3, section="abstract", search_score=0.7), "relevance": 0.4, "logit": -0.4},
                {**hit("lee_2018", 1, search_score=0.6), "relevance": 0.01, "logit": -4.6}]
    chunks = tr.chunk_traces(reranked, reranked[:2], {"jones_2019"}, **kw)
    return tr.Trace(question_id="R1", question="Synthetic question?", collection="c1", model="m", prompt_version="v2",
                    prompt_hash=tr.sha("system"), chunks=chunks, answer="Answer [jones_2019].",
                    eval=tr.EvalFields(bucket="scorable", gold_ids=["jones_2019"]))


def test_trace_has_the_schema_fields_and_chunk_flags(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_MODE", "dense")
    d = tr.to_dict(sample_trace())
    for key in ("schema_version", "timestamp", "commit", "knobs", "question_id", "collection", "prompt_hash",
                "refusal_stage", "validator", "tokens_in", "tokens_out", "latency_ms"):
        assert key in d
    assert set(d["knobs"]) == set(tr.KNOB_NAMES)
    assert set(d["eval"]) == {"bucket", "gold_ids", "human_label", "labeled_by", "labeled_at"}
    first, second, third = d["chunks"]
    assert (first["dense"], first["bm25"], first["fused"], first["rerank"]) == (0.8, None, None, 0.9)
    assert (first["sent_to_llm"], first["cited"]) == (True, False)
    assert (second["sent_to_llm"], second["cited"]) == (True, True)   # the validator's ids are lowercase
    assert (third["sent_to_llm"], third["cited"], third["section"]) == (False, False, "unknown")
    assert first["text"] is None and first["content_hash"] == tr.sha("excerpt from smith_2020")


def test_score_goes_to_the_field_of_the_search_mode(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")
    c = tr.chunk_traces([{**hit("a_2020", search_score=0.03), "relevance": 0.5}], [], set())[0]
    assert (c.dense, c.bm25, c.fused) == (None, None, 0.03)


def test_api_style_trace_has_no_eval_fields_and_text_only_on_request():
    t = sample_trace()
    t.eval = None
    assert "eval" not in tr.to_dict(t)
    assert sample_trace(keep_text=True).chunks[0].text == "excerpt from smith_2020"


def test_written_trace_holds_no_key_and_no_ip(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_API_KEY", "sk-test-FAKE-0000")
    monkeypatch.setattr(config, "LLM_BASE_URL", "http://10.1.2.3:8000/v1")
    monkeypatch.setattr(config, "QDRANT_URL", "http://192.168.0.9:6333")
    path = tmp_path / "t.jsonl"
    tr.write_traces(path, [sample_trace(keep_text=True)])
    text = path.read_text()
    assert "sk-test-FAKE" not in text and "10.1.2.3" not in text and "192.168" not in text
    assert not IP.search(text)
    assert tr.read_traces(path)[0]["question_id"] == "R1"


# --- final list ---

def row(qid, bucket, reached=True):
    return {"id": qid, "question": f"q {qid}", "bucket": bucket, "gold": [], "reached": reached,
            "refusal_stage": None if reached else "no_relevant", "top_rerank": 0.5}


def test_final_list_tops_up_with_real_then_seeded_tuning(monkeypatch):
    monkeypatch.setattr(ea, "TARGET", 6)
    rows = {"scorable": [row("R11", "scorable"), row("R12", "scorable", reached=False)],
            "uncovered": [row("R4", "uncovered")], "injection": [row("RF23", "injection")],
            "real_topup": [row("R1", "real_topup"), row("R2", "real_topup", reached=False), row("R3", "real_topup")],
            "tuning": [row(f"G{i:03d}", "tuning", reached=i % 2 == 0) for i in range(1, 21)]}
    final = ea.pick_final(rows)
    ids = [r["id"] for r in final]
    assert ids[:6] == ["R11", "R12", "R4", "RF23", "R1", "R3"]   # refused scorable stays; injection not counted
    tuning = [r for r in final if r["bucket"] == "tuning"]
    assert len(tuning) == 2 and all(r["reached"] for r in tuning)
    assert tuning == ea.pick_final(rows)[-2:]                     # seeded: same pick every time


def test_tuning_top_up_is_capped(monkeypatch):
    monkeypatch.setattr(ea, "TARGET", 100)
    rows = {"scorable": [], "uncovered": [], "injection": [], "real_topup": [],
            "tuning": [row(f"G{i:03d}", "tuning") for i in range(1, 30)]}
    assert len(ea.pick_final(rows)) == ea.MAX_TUNING


# --- run with fakes ---

class FakeLLM:
    def __init__(self, text):
        self.text, self.calls, self.hits = text, 0, 0
        self.prompt_tokens = self.completion_tokens = self.tokens = 0

    def generate(self, system, prompt):
        self.calls += 1
        self.prompt_tokens += 100
        self.completion_tokens += 20
        return self.text


def context(hits, logits, text):
    store = ea.TimedStore(FakeStore(hits))
    rag = RAG(store, ea.TimedReranker(FakeReranker(logits)), generate=None, prompt_version="v2")
    return ea.Context(rag, store, FakeLLM(text), "coll_x")


def test_answer_trace_records_validator_tokens_and_latencies():
    hits = [hit("smith_2020", 0, section="results", search_score=0.8), hit("lee_2018", 2, search_score=0.7)]
    ctx = context(hits, [3.0, 1.0], "Do more sets [smith_2020]. Also [Brown 2019].")
    t = ea.answer(ctx, {"id": "R11", "question": "How many sets per week?", "bucket": "scorable",
                        "gold": ["smith_2020"]})
    assert not t.refused and t.validator == {"cited": ["smith_2020"], "unverified": ["Brown 2019"],
                                             "no_citations": False}
    assert (t.tokens_in, t.tokens_out, t.cached) == (100, 20, False)
    assert set(t.latency_ms) == {"search", "rerank", "retrieve", "generate", "validate", "total"}
    assert [c.cited for c in t.chunks] == [True, False] and t.chunks[0].text == "excerpt from smith_2020"
    assert t.collection == "coll_x" and t.prompt_version == "v2" and t.prompt_hash == tr.sha(ctx.rag.prompt.system)


def test_refused_question_makes_no_llm_call():
    ctx = context([hit("smith_2020", search_score=0.8)], [-8.0], "never used")
    t = ea.answer(ctx, {"id": "R12", "question": "How many sets per week?", "bucket": "scorable", "gold": ["x"]})
    assert t.refused and t.refusal_stage == "no_relevant" and ctx.llm.calls == 0 and t.answer is None
    assert [c.sent_to_llm for c in t.chunks] == [False]


def test_keep_labels_carries_old_labels_into_a_rerun():
    new = [{"question_id": "R1", "eval": {"human_label": None, "labeled_by": None, "labeled_at": None}}]
    old = [{"question_id": "R1", "eval": {"human_label": "ok", "labeled_by": "Bhaskar", "labeled_at": "t"}}]
    assert ea.keep_labels(new, old)[0]["eval"]["human_label"] == "ok"


# --- review file and labels ---

def traces_for_review():
    hits = [hit("smith_2020", 0, section="results", search_score=0.8), hit("lee_2018", 2, search_score=0.7)]
    answered = ea.answer(context(hits, [3.0, 1.0], "Yes. Do more sets [smith_2020]."),
                         {"id": "R11", "question": "Sets?", "bucket": "scorable", "gold": ["smith_2020"]})
    refused = ea.answer(context(hits, [-8.0, -9.0], "x"),
                        {"id": "R12", "question": "Reps?", "bucket": "scorable", "gold": ["lee_2018"]})
    return [tr.to_dict(answered), tr.to_dict(refused)]


def test_review_shows_evidence_and_an_empty_label_line():
    text = render_review(traces_for_review(), "settings")
    assert "### R11 · scorable" in text and "### R12 · scorable" in text
    assert "**S1.** Do more sets [smith_2020]." in text and "> excerpt from smith_2020" in text
    assert "**Gold cited:** yes (smith_2020)" in text and "**Gold cited:** no" in text
    assert "lee_2018 · unknown · excerpt from lee_2018" in text      # uncited chunk, collapsed
    assert "lee_2018 (gold)" in text and "**Refused:** yes (no_relevant)" in text
    assert text.count("\nLabel:\n") == 2 and parse_labels(text) == {}


def test_labels_are_read_back_from_a_fake_review(tmp_path):
    traces = traces_for_review()
    review = render_review(traces, "s").replace("Label:\n", "Label: wrong number\n", 1)
    assert parse_labels(review) == {"R11": "wrong number"}
    r_path, t_path = tmp_path / "review.md", tmp_path / "traces.jsonl"
    r_path.write_text(review)
    tr.write_traces(t_path, traces)
    ea.main(["labels", "--review", str(r_path), "--traces", str(t_path)])
    back = {t["question_id"]: t["eval"] for t in tr.read_traces(t_path)}
    assert back["R11"]["human_label"] == "wrong number" and back["R11"]["labeled_by"] == "Bhaskar"
    assert back["R11"]["labeled_at"] and back["R12"]["human_label"] is None


def test_apply_labels_keeps_the_first_timestamp_for_an_unchanged_label():
    traces = [{"question_id": "R1", "eval": {"human_label": "a", "labeled_by": "Bhaskar", "labeled_at": "t0"}}]
    traces, n = apply_labels(traces, {"R1": "a"}, "Bhaskar", "t1")
    assert n == 1 and traces[0]["eval"]["labeled_at"] == "t0"


def test_sentences_split_lines_and_sentence_ends():
    assert sentences("One [a_2020]. Two [b_2019].\n- Three") == ["One [a_2020].", "Two [b_2019].", "- Three"]
