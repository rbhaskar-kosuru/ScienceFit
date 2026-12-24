"""chore/api-logging: one ask_trace line per /ask outcome (schema v2), X-Request-ID, step timings, the 60K cut, the
startup_trace line, and no IP / header / secret in any line. Fakes only: no model, no network, synthetic text."""
import json
import logging

import pytest
from fastapi.testclient import TestClient

from src import api, config, logs
from src import trace as tr
from src.budget import BudgetedGenerate, DailyLimitReached
from src.llm import LLMError
from src.rag import RAG
from tests.test_deploy import FakeLLM
from tests.test_pipeline import FakeReranker, FakeStore, hit
from tests.test_rate_limit import limiter

SECRET = "test-shared-secret-logging"
VISITOR_IP, FORWARDED_IP = "198.51.100.23", "203.0.113.77"
SENSITIVE = {"X-API-Secret": SECRET, "X-ScienceFit-Client-IP": VISITOR_IP, "X-Forwarded-For": FORWARDED_IP,
             "User-Agent": "UA-test-agent/9.9", "Cookie": "session=cookie-test-value"}
V2_FIELDS = {"schema_version", "timestamp", "request_id", "commit", "model", "prompt_version", "prompt_hash",
             "search_mode", "knobs", "question", "top_k", "collection", "outcome", "reason", "status", "answer",
             "validator", "claim_check", "rewrite", "sort",
             "referral_added", "chunks", "timings_ms", "tokens_in", "tokens_out",
             "memory_mb", "truncated"}
CHUNK_FIELDS = {"paper_id", "collection", "text", "dense", "bm25", "fused", "rerank"}


class NamedStore(FakeStore):
    name = "coll_test"


def make_rag(scores=(3.0, 2.0), llm=None, generate=None) -> RAG:
    store = NamedStore([hit("a_2020", 0, search_score=0.81), hit("b_2021", 1, search_score=0.72)])
    generate = generate or BudgetedGenerate(None, client_factory=lambda: llm or FakeLLM())
    return RAG(store, FakeReranker(list(scores)), generate)


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)


def post(rag, question="How many sets for hypertrophy?", headers=None):
    api.app.dependency_overrides[api.get_rag] = lambda: rag
    try:
        return TestClient(api.app).post("/ask", json={"question": question}, headers=headers or {"X-API-Secret": SECRET})
    finally:
        api.app.dependency_overrides.clear()


def traces(capsys) -> tuple[list[dict], str]:
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith(tr.ASK_PREFIX)]
    return [json.loads(line[len(tr.ASK_PREFIX):]) for line in lines], out


def one_trace(capsys) -> tuple[dict, str]:
    found, out = traces(capsys)
    assert len(found) == 1, out
    assert set(found[0]) == V2_FIELDS and found[0]["schema_version"] == 2
    return found[0], out


def test_answered_trace_has_scores_texts_timings_tokens_and_the_request_id(secret, capsys):
    r = post(make_rag())
    t, _ = one_trace(capsys)
    assert r.status_code == 200 and r.headers[api.REQUEST_ID_HEADER] == t["request_id"]
    assert (t["outcome"], t["status"], t["answer"]) == ("answered", 200, "Yes [a_2020].")
    assert t["question"] == "How many sets for hypertrophy?" and t["collection"] == "coll_test"
    assert t["validator"] == {"valid": ["a_2020"], "invalid": [], "unverified": [], "no_citations": False}
    first = t["chunks"][0]
    assert CHUNK_FIELDS <= set(first) and first["text"] == "excerpt from a_2020"
    assert (first["dense"], first["bm25"], first["fused"], first["collection"]) == (0.81, None, None, "coll_test")
    assert first["rerank"] == pytest.approx(0.9526, abs=1e-4)
    assert all(isinstance(t["timings_ms"][s], float) for s in ("search", "rerank", "llm", "citation_check", "total"))
    assert (t["tokens_in"], t["tokens_out"]) == (40, 10)
    assert set(t["memory_mb"]) == {"rss", "peak"} and t["memory_mb"]["peak"] > 0
    assert t["prompt_hash"] == tr.sha(make_rag().prompt.system) and t["search_mode"] == config.SEARCH_MODE


def test_refused_trace_has_no_llm_step(secret, capsys):
    post(make_rag(scores=(-9.0, -9.0)))
    t, _ = one_trace(capsys)
    assert t["outcome"] == "refused:no_evidence" and t["timings_ms"]["llm"] is None
    assert t["timings_ms"]["rerank"] is not None and len(t["chunks"]) == 2 and t["tokens_in"] is None


def test_off_topic_refusal_is_named(secret, capsys):
    post(make_rag(), question="hello there")
    assert one_trace(capsys)[0]["outcome"] == "refused:off_topic"


def test_busy_trace(secret, monkeypatch, capsys):
    monkeypatch.setattr(api, "slots", api.AnswerSlots(1))
    assert api.slots.take()
    r = post(make_rag())
    t, _ = one_trace(capsys)
    assert r.status_code == 503 and (t["outcome"], t["status"]) == ("busy", 503)
    assert t["question"] == "How many sets for hypertrophy?" and r.headers[api.REQUEST_ID_HEADER] == t["request_id"]


def test_rate_limited_trace_names_the_limit(secret, monkeypatch, capsys):
    monkeypatch.setattr(api, "limiter", limiter(per_minute=1, per_day=0))
    post(make_rag())
    capsys.readouterr()
    r = post(make_rag())
    t, _ = one_trace(capsys)
    assert r.status_code == 429 and (t["outcome"], t["reason"]) == ("rate_limited", "minute")


def test_daily_limit_trace(secret, capsys):
    def spent(system, prompt):
        raise DailyLimitReached()
    post(make_rag(generate=spent))
    t, _ = one_trace(capsys)
    assert (t["outcome"], t["reason"], t["status"]) == ("daily_limit", "DailyLimitReached", 429)


def test_llm_error_trace_has_the_type_never_the_message(secret, capsys):
    llm = FakeLLM(error=LLMError("provider said secret-provider-text"), error_usage={"prompt_tokens": 7})
    post(make_rag(llm=llm))
    t, out = one_trace(capsys)
    assert (t["outcome"], t["reason"], t["status"]) == ("llm_error", "LLMError", 502)
    assert t["tokens_in"] == 7 and t["timings_ms"]["llm"] is not None
    assert "secret-provider-text" not in out


def test_unauthorized_and_too_long_still_write_one_trace(secret, capsys):
    post(make_rag(), headers={"X-API-Secret": "wrong"})
    t, _ = one_trace(capsys)
    assert (t["outcome"], t["question"]) == ("unauthorized", None)
    post(make_rag(), question="x" * 1500)
    t, _ = one_trace(capsys)
    assert t["outcome"] == "question_too_long" and len(t["question"]) == config.MAX_QUESTION_CHARS


def test_no_ip_header_rate_limit_key_or_secret_in_any_line(secret, monkeypatch, capsys, caplog):
    monkeypatch.setattr(config, "TRUST_FORWARDED_FOR", True)
    monkeypatch.setattr(api, "limiter", limiter(per_minute=1, per_day=0))
    logs.setup("DEBUG")  # every log line, not only the traces
    try:
        with caplog.at_level(logging.DEBUG):
            post(make_rag(), headers=SENSITIVE)
            post(make_rag(), headers=SENSITIVE)  # rate limited
    finally:
        logs.setup("INFO")
    found, out = traces(capsys)
    assert "rate limited: per minute" in caplog.text
    out += caplog.text
    assert [t["outcome"] for t in found] == ["answered", "rate_limited"]
    for value in (VISITOR_IP, FORWARDED_IP, SECRET, "UA-test-agent", "cookie-test-value",
                  api.limiter.client_key(VISITOR_IP), api.limiter.client_key(FORWARDED_IP)):
        assert value not in out, value


def test_a_line_over_the_limit_cuts_chunk_texts_first_and_keeps_scores(secret, monkeypatch, capsys):
    monkeypatch.setattr(config, "TRACE_MAX_CHARS", 5_000)
    rag = make_rag()
    rag.store.hits = [{**h, "text": "w" * 9_000} for h in rag.store.hits]
    post(rag)
    found, out = traces(capsys)
    line = next(l for l in out.splitlines() if l.startswith(tr.ASK_PREFIX))
    t = found[0]
    assert len(line) - len(tr.ASK_PREFIX) <= 5_000 and t["truncated"] is True
    assert t["answer"] == "Yes [a_2020]." and t["chunks"][0]["dense"] == 0.81 and t["chunks"][0]["paper_id"] == "a_2020"
    assert len(t["chunks"][0]["text"]) < 9_000


def test_fit_line_cuts_the_answer_last():
    fields = {"answer": "a" * 3_000, "chunks": [{"text": "t" * 3_000, "rerank": 0.5}], "truncated": False}
    line = tr.fit_line(fields, 1_000)
    d = json.loads(line)
    assert len(line) <= 1_000 and d["truncated"] and d["chunks"][0] == {"text": "", "rerank": 0.5}


def test_a_short_line_is_not_cut():
    fields = {"answer": "ok", "chunks": [{"text": "t"}], "truncated": False}
    assert json.loads(tr.fit_line(fields, config.TRACE_MAX_CHARS)) == fields


def test_startup_line_after_the_models_load(monkeypatch, capsys):
    class Store:
        def count(self):
            return 6160
    rag = make_rag()
    rag.store = Store()
    monkeypatch.setattr(api, "warm_up", lambda r: None)
    state = api.Models(exit=lambda code: None)
    state.load(lambda: rag)
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith(tr.STARTUP_PREFIX)]
    assert state.status == "ready" and len(lines) == 1
    d = json.loads(lines[0][len(tr.STARTUP_PREFIX):])
    assert {"model_load_s", "rss_after_load_mb", "peak_rss_mb", "commit", "prompt_version", "chunks"} <= set(d)
    assert d["chunks"] == 6160 and d["model_load_s"] >= 0


def test_commit_comes_from_railway_first(monkeypatch):
    tr.deploy_commit.cache_clear()
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", "abc123")
    try:
        assert tr.deploy_commit() == "abc123"
    finally:
        tr.deploy_commit.cache_clear()


def test_log_level_setting():
    assert logs.level_from("debug") == logging.DEBUG and logs.level_from("nonsense") == logging.INFO
    assert logs.setup("WARNING").level == logging.WARNING
    logs.setup("INFO")
    assert sum(getattr(h, "_sciencefit", False) for h in logging.getLogger("sciencefit").handlers) == 1
