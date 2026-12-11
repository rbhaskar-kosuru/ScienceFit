"""Question rewrite (src/rewrite.py, RAG._rescue) and fallback B with the claim check: fake models only, no network.

The rewrite only adds search candidates: they are reranked against the ORIGINAL question, the same cutoff decides,
the off-topic gate and the dense fallback look at the original question only, and any rewrite failure leaves the
original result as it was."""
import importlib
import json

import pytest

from src import config, llm
from src import trace as tr
from src.claim_check import ClaimChecker
from src.rag import NO_EVIDENCE, RAG
from src.rewrite import Rewriter, clean
from src.trace import AskRecord
from tests.test_pipeline import hit

QUESTION = "Can I grow my legs at home?"
REWRITE = "resistance training lower-body muscle hypertrophy"


class SplitStore:
    """Different chunks for the question and for the rewrite; records every query."""

    def __init__(self, by_query: dict):
        self.by_query, self.queries = by_query, []

    def query(self, question, k=20, mode="dense"):
        self.queries.append(question)
        return [dict(h) for h in self.by_query.get(question, [])]


class WordReranker:
    """Logit +6 when the passage holds `match_word` and the question also holds it, else -8: a chunk only scores
    high against a question that shares its word. Records the questions it was asked about."""

    def __init__(self, match_word: str):
        self.match_word, self.questions = match_word, []

    def score(self, question, passages):
        self.questions.append(question)
        shared = self.match_word in question.lower()
        return [6.0 if shared and self.match_word in p.lower() else -8.0 for p in passages]


class FakeRewriteClient:
    model = "fake-rewriter"

    def __init__(self, reply=REWRITE, error=None):
        self.reply, self.error, self.calls = reply, error, 0
        self.last_usage = {"prompt_tokens": 200, "completion_tokens": 20}

    def generate(self, system, prompt):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def rewriting(monkeypatch):
    monkeypatch.setattr(config, "REWRITE_ENABLED", True)


def make_rag(store, reranker, client, answer="Legs grow [b_2021]."):
    rag = RAG(store, reranker, lambda system, prompt: answer)
    rag.rewriter = Rewriter(client_factory=lambda: client)
    return rag


def legs_store():
    return SplitStore({QUESTION: [hit("a_2020", 0, text="home workouts")],
                       REWRITE: [hit("a_2020", 0, text="home workouts"), hit("b_2021", 3, text="legs at home")]})


# --- merging and reranking ---

def test_rewrite_merges_candidates_and_reranks_against_the_original_question(rewriting):
    store, reranker, client = legs_store(), WordReranker("legs"), FakeRewriteClient()
    rec = AskRecord()
    res = make_rag(store, reranker, client).retrieve(QUESTION, record=rec)
    assert store.queries == [QUESTION, REWRITE]
    assert set(reranker.questions) == {QUESTION}  # never the rewrite
    assert [h["paper"] for h in res["hits"]] == ["b_2021"] and res["refused"] is None
    assert sorted((h["paper"], h["chunk_index"]) for h in res["reranked"]) == [("a_2020", 0), ("b_2021", 3)]
    assert rec.rewrite["used"] is True and rec.rewrite["query"] == REWRITE and rec.rewrite["new_candidates"] == 1
    assert (rec.rewrite["tokens_in"], rec.rewrite["tokens_out"], rec.rewrite["error"]) == (200, 20, None)


def test_rewrite_runs_only_when_nothing_passes(rewriting):
    store = SplitStore({QUESTION: [hit("b_2021", 0, text="legs")]})
    client = FakeRewriteClient()
    rec = AskRecord()
    res = make_rag(store, WordReranker("legs"), client).retrieve(QUESTION, record=rec)
    assert res["refused"] is None and client.calls == 0 and rec.rewrite is None and store.queries == [QUESTION]


def test_rewrite_off_by_default_setting():
    client = FakeRewriteClient()
    res = make_rag(legs_store(), WordReranker("legs"), client).retrieve(QUESTION)
    assert res["refused"] == "no_relevant" and client.calls == 0


def test_the_per_paper_cap_counts_both_searches(rewriting, monkeypatch):
    monkeypatch.setattr(config, "CANDIDATE_PER_PAPER", 2)
    store = SplitStore({QUESTION: [hit("a_2020", 0), hit("a_2020", 1)],
                        REWRITE: [hit("a_2020", 2), hit("b_2021", 0, text="legs")]})
    res = make_rag(store, WordReranker("legs"), FakeRewriteClient()).retrieve(QUESTION)
    assert sorted((h["paper"], h["chunk_index"]) for h in res["reranked"]) == [("a_2020", 0), ("a_2020", 1),
                                                                               ("b_2021", 0)]


# --- fails open ---

@pytest.mark.parametrize("error, expected", [(llm.LLMError("LLM fake: HTTP 503", 503), "LLMError: HTTP 503"),
                                             (llm.LLMError("LLM fake: request failed (ReadTimeout, timeout)"),
                                              "LLMError: timeout"),
                                             (ValueError("org_fake123 in a body"), "ValueError")])
def test_rewrite_failure_searches_the_original_only_and_traces_the_error(rewriting, error, expected):
    store, client = legs_store(), FakeRewriteClient(error=error)
    rec = AskRecord()
    res = make_rag(store, WordReranker("legs"), client).retrieve(QUESTION, record=rec)
    assert res["refused"] == "no_relevant" and store.queries == [QUESTION]
    assert rec.rewrite["used"] is False and rec.rewrite["error"] == expected
    assert "org_fake123" not in json.dumps(rec.rewrite)


@pytest.mark.parametrize("reply", ["NONE", "none.", "", "   \n  "])
def test_none_or_empty_reply_means_no_second_search(rewriting, reply):
    store = legs_store()
    rec = AskRecord()
    res = make_rag(store, WordReranker("legs"), FakeRewriteClient(reply=reply)).retrieve(QUESTION, record=rec)
    assert res["refused"] == "no_relevant" and store.queries == [QUESTION] and rec.rewrite["used"] is False


def test_clean_keeps_one_short_line():
    assert clean('Query: "resistance training squat depth"\nmore text') == "resistance training squat depth"
    assert clean("x" * 500) == "x" * config.REWRITE_MAX_CHARS
    assert clean(None) is None


# --- the off-topic gate and the refusal decide on the original question ---

def test_short_off_topic_question_is_refused_before_any_rewrite(rewriting):
    client, store = FakeRewriteClient(), legs_store()
    res = make_rag(store, WordReranker("legs"), client).retrieve("hi there")
    assert res["refused"] == "off_topic" and client.calls == 0 and store.queries == []


def test_off_topic_question_stays_refused_with_an_on_topic_rewrite(rewriting):
    question = "Is bottled water better than tap water?"
    store = SplitStore({question: [hit("a_2020", 0, text="water intake")],
                        REWRITE: [hit("b_2021", 0, text="hypertrophy legs"), hit("c_2022", 0, text="hypertrophy")]})
    reranker = WordReranker("hypertrophy")  # chunks would pass against the rewrite, never against the question
    rec = AskRecord()
    res = make_rag(store, reranker, FakeRewriteClient()).retrieve(question, record=rec)
    assert rec.rewrite["used"] is True and store.queries == [question, REWRITE]
    assert res["refused"] == "no_relevant" and res["hits"] == [] and set(reranker.questions) == {question}


def test_rewrite_pool_never_opens_the_dense_fallback(rewriting, monkeypatch):
    """Fallback B looks at the original question's search scores only: a close rewrite pool can't open it."""
    monkeypatch.setattr(config, "MIN_SEARCH_SCORE", 0.75)
    question = "Is bottled water better than tap water?"
    store = SplitStore({question: [hit("a_2020", 0, search_score=0.5)],
                        REWRITE: [hit("b_2021", 0, search_score=0.99)]})
    res = make_rag(store, WordReranker("nothing-matches"), FakeRewriteClient()).retrieve(question)
    assert res["refused"] == "no_relevant"


def test_ask_refuses_an_off_topic_question_with_an_on_topic_rewrite(rewriting):
    calls = []
    question = "Is bottled water better than tap water?"
    store = SplitStore({question: [hit("a_2020", 0)], REWRITE: [hit("b_2021", 0, text="hypertrophy")]})
    rag = RAG(store, WordReranker("hypertrophy"), lambda s, p: calls.append(p) or "unused")
    rag.rewriter = Rewriter(client_factory=FakeRewriteClient)
    res = rag.ask(question)
    assert res["answer"] == NO_EVIDENCE and res["refused"] is True and calls == []


# --- trace ---

def test_ask_trace_has_the_rewrite_and_its_steps(rewriting):
    rag = make_rag(legs_store(), WordReranker("legs"), FakeRewriteClient())
    trace = tr.AskTrace(question=QUESTION)
    rag.ask(QUESTION, record=trace.record)
    fields = tr.ask_fields(trace)
    assert fields["rewrite"]["query"] == REWRITE and fields["rewrite"]["model"] == "fake-rewriter"
    assert all(isinstance(fields["timings_ms"][s], float) for s in ("rewrite", "rewrite_search", "rewrite_rerank"))
    assert fields["knobs"]["REWRITE_ENABLED"] is True


def test_trace_rewrite_is_null_when_it_did_not_run():
    rag = make_rag(legs_store(), WordReranker("legs"), FakeRewriteClient())
    trace = tr.AskTrace(question=QUESTION)
    rag.ask(QUESTION, record=trace.record)
    fields = tr.ask_fields(trace)
    assert fields["rewrite"] is None and fields["timings_ms"]["rewrite"] is None


# --- config ---

def test_config_defaults(monkeypatch):
    names = ("REWRITE_ENABLED", "REWRITE_MODEL", "REWRITE_BASE_URL", "REWRITE_TIMEOUT", "REWRITE_EXTRA_PARAMS")
    for name in names:
        monkeypatch.setenv(name, "")
    fresh = importlib.reload(config)
    try:
        assert fresh.REWRITE_ENABLED is False and fresh.REWRITE_MODEL == "openai/gpt-oss-20b"
        assert fresh.REWRITE_TIMEOUT == 5 and fresh.REWRITE_BASE_URL == fresh.LLM_BASE_URL
        assert fresh.REWRITE_EXTRA_PARAMS == {"reasoning_effort": "low"}
        assert fresh.MIN_RERANK_SCORE == 0.1 and fresh.MIN_SEARCH_SCORE is None
        monkeypatch.setenv("REWRITE_ENABLED", "true")
        assert importlib.reload(config).REWRITE_ENABLED is True
    finally:
        monkeypatch.setenv("REWRITE_ENABLED", "")
        importlib.reload(config)  # back to the test defaults; monkeypatch restores its own patches afterwards


def test_rewrite_client_uses_its_own_model_short_timeout_and_no_retries():
    from src.rewrite import make_client
    client = make_client()
    assert client.model == config.REWRITE_MODEL and client.timeout == config.REWRITE_TIMEOUT
    assert client.max_retries == 0 and client.extra_params["max_tokens"] == config.REWRITE_MAX_TOKENS


# --- fallback B with the claim check (step 3) ---

class Verdicts:
    model = "fake-checker"
    last_usage = {}

    def __init__(self, supported: bool):
        self.supported = supported

    def generate(self, system, prompt):
        n = prompt.count("\nS")
        return json.dumps({"verdicts": [{"id": f"S{i}", "supported": self.supported, "reason": "r"}
                                        for i in range(1, n + 1)]})


def fallback_rag(supported: bool):
    store = SplitStore({QUESTION: [hit("a_2020", 0, search_score=0.8)]})
    rag = RAG(store, WordReranker("nothing"), lambda s, p: "Some sets help [a_2020].")  # relevance 0.0003
    rag.claim_checker = ClaimChecker(client_factory=lambda: Verdicts(supported))
    return rag


@pytest.mark.parametrize("supported, refused", [(True, False), (False, True)])
def test_fallback_b_answers_go_through_the_claim_check(monkeypatch, supported, refused):
    monkeypatch.setattr(config, "MIN_SEARCH_SCORE", 0.75)
    monkeypatch.setattr(config, "MIN_FALLBACK_RERANK", 0.0001)
    monkeypatch.setattr(config, "CLAIM_CHECK_ENABLED", True)
    rec = AskRecord()
    res = fallback_rag(supported).ask(QUESTION, record=rec)
    assert res["refused"] is refused and rec.claim_check["checked"] == 1
    assert rec.refused == ("claims_unsupported" if refused else None)
