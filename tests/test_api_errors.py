"""/ask's typed response keeps today's JSON shape; LLM, store and unexpected failures get fixed, safe bodies
(502 / 503 / 500) and a redacted log line; the startup warning for a hosted LLM with no LLM_PROMPT_VERSION."""
import logging

import pytest
from fastapi.testclient import TestClient
from src import api, config
from src.llm import LLMError
from src.store import StoreError

FAKE_KEY = "test-llm-key-abc123xyz"
FAKE_URL = "https://cluster.example.cloud:6333/collections/x?api_key=" + FAKE_KEY

# What rag.ask returns today for one cited and one uncited paper (a fake paper; the uncited one has no optional
# metadata, so the reply must leave those fields out, not send them as null).
GOLDEN = {
    "answer": "Yes [fake_2020].",
    "refused": False,
    "sources": [
        {"paper_id": "fake_2020", "title": "A fake trial", "first_author": "Doe", "year": 2020, "journal": "J",
         "doi": "https://doi.org/10.0/fake", "design": "meta_analysis", "curated": True, "text_source": "xml",
         "cited": True, "relevance": 0.94, "chunks": [{"index": 3, "section": "results", "secondhand": False}],
         "evidence": "primary", "secondhand_passage": False},
        {"paper_id": "bare_2021", "cited": False, "relevance": 0.5,
         "chunks": [{"index": 0, "section": "unknown", "secondhand": True}],
         "evidence": "primary", "secondhand_passage": True},
    ],
    "unverified_citations": ["[Smith et al.]"],
    "no_citations": False,
}


class StubRAG:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def ask(self, question, top_k, record=None, small_talk_turns=0):
        if self.error:
            raise self.error
        return self.reply


def post(rag):
    api.app.dependency_overrides[api.get_rag] = lambda: rag
    try:
        return TestClient(api.app).post("/ask", json={"question": "How many sets?"})
    finally:
        api.app.dependency_overrides.clear()


def test_the_response_model_keeps_todays_json_shape_exactly():
    r = post(StubRAG(reply=GOLDEN))
    assert r.status_code == 200 and r.json() == GOLDEN


def test_a_refusal_keeps_its_shape():
    refused = {"answer": "No evidence.", "refused": True, "sources": [], "unverified_citations": [],
               "no_citations": False}
    assert post(StubRAG(reply=refused)).json() == refused


def assert_safe(r, status, code, caplog_text):
    body = r.json()
    assert r.status_code == status and set(body) == {"detail", "code"} and body["code"] == code
    for leak in (FAKE_KEY, "cluster.example", "Traceback", "secret provider text"):
        assert leak not in r.text, leak
        assert leak not in caplog_text or leak == "secret provider text", leak


@pytest.mark.parametrize("error,status,code", [
    (LLMError(f"LLM m: HTTP 500 secret provider text {FAKE_URL}"), 502, "llm_error"),
    (StoreError(f"Qdrant: query failed {FAKE_URL}"), 503, "store_error"),
    (RuntimeError(f"boom {FAKE_URL}"), 500, "internal_error"),
    (KeyError("relevance"), 500, "internal_error"),
])
def test_failures_get_a_fixed_safe_body_and_a_redacted_log_line(error, status, code, caplog):
    with caplog.at_level(logging.ERROR, logger="sciencefit"):
        r = post(StubRAG(error=error))
    assert_safe(r, status, code, caplog.text)
    lines = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
    assert len(lines) == 1 and type(error).__name__ in lines[0].getMessage()


def test_the_daily_limit_reply_is_unchanged():
    from src.budget import DailyLimitReached
    r = post(StubRAG(error=DailyLimitReached()))
    assert r.status_code == 429
    assert r.json() == {"detail": "Daily limit reached. Try again tomorrow.", "code": "daily_limit"}


def test_401_and_422_are_unchanged(monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", "test-secret")
    api.app.dependency_overrides[api.get_rag] = lambda: StubRAG(reply=GOLDEN)
    try:
        client = TestClient(api.app)
        assert client.post("/ask", json={"question": "x"}).json() == {"detail": "unauthorized"}
        r = client.post("/ask", json={"question": ""}, headers={"X-API-Secret": "test-secret"})
        assert r.status_code == 422
    finally:
        api.app.dependency_overrides.clear()


# --- startup warning: hosted LLM without LLM_PROMPT_VERSION ---


@pytest.mark.parametrize("base_url,version,warns", [
    ("https://api.groq.com/openai/v1", "", True),
    ("https://api.groq.com/openai/v1", "v2", False),
    ("http://localhost:11434/v1", "", False),
    ("http://127.0.0.1:11434/v1", "", False),
    ("http://host.docker.internal:11434/v1", "", False),
])
def test_prompt_version_warning(monkeypatch, caplog, base_url, version, warns):
    monkeypatch.setattr(config, "LLM_BASE_URL", base_url)
    monkeypatch.setenv("LLM_PROMPT_VERSION", version)
    with caplog.at_level(logging.WARNING, logger="sciencefit"):
        assert api.warn_prompt_version() is warns
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == (1 if warns else 0)
    if warns:
        assert "LLM_PROMPT_VERSION" in warnings[0] and "groq" not in warnings[0] and "://" not in warnings[0]


def test_the_lifespan_warns_once(monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(api, "warn_prompt_version", lambda: calls.append(1))
    monkeypatch.setattr(api, "start_loading", lambda state: None)
    with TestClient(api.app):
        pass
    assert calls == [1]
