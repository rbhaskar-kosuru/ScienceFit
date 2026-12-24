"""Claim check (src/claim_check.py) and prompt v9: a fake checker only, no network.

Unsupported cited sentences are removed (order kept), sources pruned; all removed → the normal refusal; any checker
failure keeps the answer and marks the trace. v9 = v8 with rule 6 replaced and rule 10 added; v8 is pinned."""
import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from src import api, claim_check, config, llm
from src import trace as tr
from src.claim_check import ClaimChecker, cited_sentences, parse_verdicts, remove_sentences
from src.prompts import SYSTEM_PROMPT_V8, SYSTEM_PROMPT_V9, get_prompt
from src.rag import NO_EVIDENCE, RAG
from tests.test_pipeline import FakeReranker, FakeStore, hit

V8_SHA256 = "dbe426a9f1bcc73b47fbd7eee1cd8edb6db491807b2eb081ca78e58d706f8196"  # v8 as merged in PR #32; never edit it
V9_SHA256 = "d0c573077bfeaaa0e3df9bbf35d484c898187f49d2227a614b0513e0eace00af"
SECRET = "test-shared-secret-claims"
ANSWER = ("Three sets help [a_2020]. Additionally, more sets help more [b_2021]. "
          "The excerpts don't cover women. Five sets are best [a_2020].")


class FakeChecker:
    """A checker client: replies with verdicts for the given S-labels marked unsupported, or raises `error`."""
    model = "fake-checker"

    def __init__(self, unsupported=(), error=None, raw=None):
        self.unsupported, self.error, self.raw = set(unsupported), error, raw
        self.calls, self.prompts = 0, []
        self.last_usage = {"prompt_tokens": 120, "completion_tokens": 30}

    def generate(self, system, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        if self.raw is not None:
            return self.raw
        n = prompt.count("\nS")
        verdicts = [{"id": f"S{i}", "supported": f"S{i}" not in self.unsupported, "reason": f"r{i}"}
                    for i in range(1, n + 1)]
        return json.dumps({"verdicts": verdicts})


@pytest.fixture
def checking(monkeypatch):
    monkeypatch.setattr(config, "CLAIM_CHECK_ENABLED", True)


def make_rag(checker, answer=ANSWER):
    store = FakeStore([hit("a_2020", 0, title="A"), hit("b_2021", 1, title="B"), hit("c_2022", 2, title="C")])
    rag = RAG(store, FakeReranker([3.0, 2.0, 1.0]), lambda system, prompt: answer)
    rag.claim_checker = ClaimChecker(client_factory=lambda: checker)
    return rag


# --- removal ---

def test_an_unsupported_sentence_is_removed_and_the_order_kept(checking):
    checker = FakeChecker(unsupported={"S2"})
    rec = tr.AskRecord()
    res = make_rag(checker).ask("How many sets?", record=rec)
    assert res["answer"] == "Three sets help [a_2020]. The excerpts don't cover women. Five sets are best [a_2020]."
    assert not res["refused"] and checker.calls == 1
    assert rec.claim_check["removed"] == [{"index": 1, "reason": "r2",
                                           "sentence": "Additionally, more sets help more [b_2021]."}]


def test_one_call_holds_every_cited_sentence_and_only_its_papers_passages(checking):
    checker = FakeChecker()
    make_rag(checker).ask("How many sets?")
    prompt = checker.prompts[0]
    assert checker.calls == 1 and prompt.startswith("Question: How many sets?")
    assert "S1: (cites a_2020) Three sets help" in prompt and "S3: (cites a_2020) Five sets" in prompt
    assert "excerpt from a_2020" in prompt and "excerpt from b_2021" in prompt
    assert "excerpt from c_2022" not in prompt and "don't cover women" not in prompt


def test_a_connector_after_a_removed_sentence_is_dropped():
    text = "A holds [a_2020]. B fails [b_2021]. Additionally, C holds [a_2020]."
    assert remove_sentences(text, {1}) == "A holds [a_2020]. C holds [a_2020]."


def test_lists_and_paragraphs_survive_a_removal():
    text = "Intro [a_2020].\n\n- One [a_2020]. Two [b_2021].\n- Three [b_2021].\n\nEnd [a_2020]."
    assert remove_sentences(text, {1, 3}) == "Intro [a_2020].\n\n- Two [b_2021].\n\nEnd [a_2020]."


def test_sources_drop_papers_no_longer_cited_and_keep_never_cited_ones(checking):
    res = make_rag(FakeChecker(unsupported={"S2"})).ask("How many sets?")
    ids = [s["paper_id"] for s in res["sources"]]
    assert "b_2021" not in ids and ids == ["a_2020", "c_2022"]
    assert [s["cited"] for s in res["sources"]] == [True, False]


def test_all_cited_sentences_removed_gives_the_normal_refusal(checking):
    rec = tr.AskRecord()
    res = make_rag(FakeChecker(unsupported={"S1", "S2", "S3"})).ask("How many sets?", record=rec)
    assert res == {"answer": NO_EVIDENCE, "refused": True, "sources": [], "unverified_citations": [],
                   "no_citations": False, "reply_type": "no_evidence"}
    assert rec.refused == "claims_unsupported" and len(rec.claim_check["removed"]) == 3


def test_an_answer_without_cited_sentences_makes_no_checker_call(checking):
    checker = FakeChecker()
    res = make_rag(checker, answer="The excerpts don't answer that.").ask("How many sets?")
    assert checker.calls == 0 and res["answer"] == "The excerpts don't answer that."


def test_off_by_config_no_call(monkeypatch):
    checker = FakeChecker(unsupported={"S1"})
    rec = tr.AskRecord()
    res = make_rag(checker).ask("How many sets?", record=rec)
    assert checker.calls == 0 and res["answer"] == ANSWER and rec.claim_check is None


# --- fail open ---

@pytest.mark.parametrize("checker, error", [
    (FakeChecker(error=llm.LLMError("LLM m: HTTP 500: {\"org\": \"org_fake_secret\"}")), "LLMError: HTTP 500"),
    (FakeChecker(error=llm.LLMQuotaError("LLM m: HTTP 429, daily quota (retry after 900s)")),
     "LLMQuotaError: HTTP 429"),
    (FakeChecker(error=llm.LLMError("LLM m: request failed (ReadTimeout)")), "LLMError: timeout"),
    (FakeChecker(raw="not json at all"), "BadVerdicts"),
    (FakeChecker(error=RuntimeError("boom")), "RuntimeError"),
])
def test_a_checker_failure_keeps_the_answer_and_marks_the_trace(checking, caplog, checker, error):
    rec = tr.AskRecord()
    res = make_rag(checker).ask("How many sets?", record=rec)
    assert res["answer"] == ANSWER and not res["refused"]
    assert rec.claim_check["error"] == error and rec.claim_check["removed"] == []
    assert "claim check failed, answer kept" in caplog.text and "org_fake_secret" not in caplog.text


def test_the_checker_client_has_its_own_model_short_timeout_no_retries_and_json(monkeypatch):
    monkeypatch.setattr(config, "CLAIM_CHECK_MODEL", "small-model")
    monkeypatch.setattr(config, "CLAIM_CHECK_TIMEOUT", 7.0)
    client = claim_check.make_client()
    assert (client.model, client.timeout, client.max_retries) == ("small-model", 7.0, 0)
    assert client.extra_params["response_format"] == {"type": "json_object"}


def test_a_verdict_left_out_keeps_its_sentence():
    cited = cited_sentences(ANSWER, [hit("a_2020"), hit("b_2021")])
    verdicts = parse_verdicts('{"verdicts": [{"id": "S1", "supported": false, "reason": "x"}]}', cited)
    assert verdicts == {0: (False, "x")}


# --- trace and config ---

def test_the_api_trace_has_the_claim_check_field(checking, monkeypatch, capsys):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)
    api.app.dependency_overrides[api.get_rag] = lambda: make_rag(FakeChecker(unsupported={"S2"}))
    try:
        r = TestClient(api.app).post("/ask", json={"question": "How many sets?"}, headers={"X-API-Secret": SECRET})
    finally:
        api.app.dependency_overrides.clear()
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith(tr.ASK_PREFIX))
    t = json.loads(line[len(tr.ASK_PREFIX):])
    assert r.status_code == 200 and set(r.json()) == {"answer", "refused", "sources", "unverified_citations",
                                                       "no_citations", "reply_type"}
    cc = t["claim_check"]
    assert (cc["model"], cc["checked"], cc["error"], cc["tokens_in"], cc["tokens_out"]) == ("fake-checker", 3, None,
                                                                                          120, 30)
    assert [x["index"] for x in cc["removed"]] == [1] and isinstance(t["timings_ms"]["claim_check"], float)


def test_config_defaults(monkeypatch):
    import importlib
    for name in ("CLAIM_CHECK_ENABLED", "CLAIM_CHECK_MODEL", "CLAIM_CHECK_BASE_URL", "CLAIM_CHECK_TIMEOUT",
                 "CLAIM_CHECK_EXTRA_PARAMS"):
        monkeypatch.setenv(name, "")
    fresh = importlib.reload(config)
    try:
        assert fresh.CLAIM_CHECK_ENABLED is True and fresh.CLAIM_CHECK_MODEL == "openai/gpt-oss-20b"
        assert fresh.CLAIM_CHECK_TIMEOUT == 10 and fresh.CLAIM_CHECK_BASE_URL == fresh.LLM_BASE_URL
        assert fresh.CLAIM_CHECK_EXTRA_PARAMS == {"reasoning_effort": "low"}
        monkeypatch.setenv("CLAIM_CHECK_ENABLED", "False")
        assert importlib.reload(config).CLAIM_CHECK_ENABLED is False
    finally:
        monkeypatch.setenv("CLAIM_CHECK_ENABLED", "")
        importlib.reload(config)  # back to the test defaults; monkeypatch restores its own patches afterwards


# --- prompt v9 ---

def test_v8_is_unchanged():
    assert hashlib.sha256(get_prompt("v8").system.encode()).hexdigest() == V8_SHA256


def test_v9_is_unchanged():
    assert hashlib.sha256(get_prompt("v9").system.encode()).hexdigest() == V9_SHA256


def test_v9_is_v8_with_rule_6_replaced_and_rule_10_added():
    v9 = get_prompt("v9")
    assert v9.system == SYSTEM_PROMPT_V9 and v9.build is get_prompt("v2").build
    added = [line for line in SYSTEM_PROMPT_V9.split("\n") if line not in SYSTEM_PROMPT_V8.split("\n")]
    removed = [line for line in SYSTEM_PROMPT_V8.split("\n") if line not in SYSTEM_PROMPT_V9.split("\n")]
    assert added == ["6. If the excerpts don't answer the question, say so in one sentence and stop. Don't add "
                     "related findings.",
                     "10. When a finding comes from a different population than the question (e.g. children, older "
                     "adults, athletes), name that population."]
    assert [r[:12] for r in removed] == ["6. If the ex"] and "closest relevant findings" in removed[0]
