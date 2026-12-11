"""ID1: a provider's error body never reaches an error message, attribute, log line or ask_trace line. Error = type +
HTTP status (+ "timeout"). Fake values only, named fake."""
import logging

import pytest
import requests

from src import budget, config, store
from src.budget import BudgetedGenerate
from src.llm import LLMClient, LLMError
from tests.test_api_logging import SECRET, make_rag, one_trace, post

FAKE_BODY = '{"error": {"message": "Rate limit for org_fake123 exceeded", "request_id": "req_fake456"}}'
FAKE_IDS = ("org_fake123", "req_fake456")


class FakeReply:
    def __init__(self, status: int, text: str = FAKE_BODY, headers: dict | None = None):
        self.status_code, self.text, self.headers = status, text, headers or {}
        self.content = text.encode()

    def json(self):
        raise ValueError("not used")


def reply_with(monkeypatch, status: int, headers: dict | None = None) -> None:
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeReply(status, headers=headers))


def client() -> LLMClient:
    c = LLMClient(base_url="https://llm.fake.example/v1", model="fake-model", api_key="fake-key", sleep=lambda s: None)
    c.max_retries = 0
    return c


def all_text(e: Exception) -> str:
    return " ".join([str(e), repr(e), *(repr(v) for v in vars(e).values())])


@pytest.mark.parametrize("status", [400, 404, 413, 422, 500, 503])
def test_llm_error_keeps_the_status_and_never_the_body(monkeypatch, status):
    reply_with(monkeypatch, status)
    with pytest.raises(LLMError) as err:
        client().generate("system", "prompt")
    assert f"HTTP {status}" in str(err.value) and err.value.status == status
    assert not any(i in all_text(err.value) for i in FAKE_IDS)


def test_daily_quota_error_has_no_body(monkeypatch):
    reply_with(monkeypatch, 429, {"Retry-After": "3600"})
    with pytest.raises(LLMError) as err:
        client().generate("system", "prompt")
    assert "HTTP 429" in str(err.value) and not any(i in all_text(err.value) for i in FAKE_IDS)


def test_timeout_says_timeout_and_nothing_else(monkeypatch):
    def slow(*a, **k):
        raise requests.ReadTimeout("HTTPSConnectionPool(host='llm.fake.example') org_fake123")
    monkeypatch.setattr(requests, "post", slow)
    with pytest.raises(LLMError) as err:
        client().generate("system", "prompt")
    assert "timeout" in str(err.value) and "llm.fake.example" not in all_text(err.value)
    assert not any(i in all_text(err.value) for i in FAKE_IDS)


def test_api_log_line_and_ask_trace_carry_no_provider_ids(monkeypatch, capsys, caplog):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)
    reply_with(monkeypatch, 500)
    rag = make_rag(generate=BudgetedGenerate(None, client_factory=client))
    with caplog.at_level(logging.INFO):
        r = post(rag)
    trace, out = one_trace(capsys)
    assert r.status_code == 502 and trace["reason"] == "LLMError"
    logged = out + caplog.text + r.text
    assert "HTTP 500" in caplog.text
    assert not any(i in logged for i in FAKE_IDS)


class FakeQdrantReply(Exception):
    def __init__(self, status: int):
        super().__init__(f"Unexpected Response: {status}\nRaw response content:\n{FAKE_BODY}")
        self.status_code = status


def test_qdrant_server_error_keeps_type_and_status_only(monkeypatch):
    monkeypatch.setattr(config, "QDRANT_URL", "https://cluster-fake.example")
    err = store._fail("search", FakeQdrantReply(503))
    assert str(err) == "Qdrant: search failed (FakeQdrantReply: HTTP 503)"
    assert budget._safe_detail(FakeQdrantReply(500)) == "FakeQdrantReply: HTTP 500"


def test_qdrant_local_mode_keeps_its_redacted_message(monkeypatch):
    monkeypatch.setattr(config, "QDRANT_URL", "")
    err = store._fail("search", ValueError("Collection fake not found"))
    assert "Collection fake not found" in str(err)
