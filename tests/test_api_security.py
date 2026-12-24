"""API hardening: /docs, /redoc and /openapi.json are off unless API_DOCS=true; a question over MAX_QUESTION_CHARS
gets a friendly 422 before the models, search or the LLM are touched."""
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient
from src import api, config

DOC_PATHS = ("/docs", "/redoc", "/openapi.json")


@pytest.mark.parametrize("path", DOC_PATHS)
def test_docs_are_off_by_default(path):
    assert config.API_DOCS is False
    assert TestClient(api.app).get(path).status_code == 404
    assert TestClient(api.build_app()).get(path).status_code == 404


@pytest.mark.parametrize("path", DOC_PATHS)
def test_docs_are_on_when_asked(path):
    assert TestClient(api.build_app(docs=True)).get(path).status_code == 200


@pytest.mark.parametrize("value,expected", [("true", True), ("TRUE", True), ("", False), ("false", False),
                                            ("1", False), ("yes", False)])
def test_api_docs_setting_is_on_only_for_true(value, expected):
    code = "from src import config; print(config.API_DOCS)"
    env = {"API_DOCS": value, "PATH": ""}
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, env=env, capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == str(expected)


class CountingRAG:
    def __init__(self):
        self.questions = []

    def ask(self, question, top_k, record=None, small_talk_turns=0):
        self.questions.append(question)
        return {"answer": "ok", "refused": False, "sources": [], "unverified_citations": [], "no_citations": False}


def post(question, rag, state=None):
    overrides = {api.get_rag: lambda: rag} if state is None else {api.get_models: lambda: state}
    api.app.dependency_overrides.update(overrides)
    try:
        return TestClient(api.app).post("/ask", json={"question": question})
    finally:
        api.app.dependency_overrides.clear()


def test_a_question_at_the_cap_is_answered():
    rag = CountingRAG()
    r = post("x" * config.MAX_QUESTION_CHARS, rag)
    assert config.MAX_QUESTION_CHARS == 1000
    assert r.status_code == 200 and len(rag.questions) == 1


def test_one_character_over_the_cap_is_422_with_no_search_or_llm_call():
    rag = CountingRAG()
    r = post("x" * (config.MAX_QUESTION_CHARS + 1), rag)
    assert r.status_code == 422
    assert r.json() == {"detail": "Questions are limited to 1,000 characters.", "code": "question_too_long"}
    assert rag.questions == []


def test_the_cap_is_checked_before_waiting_for_the_models(monkeypatch):
    monkeypatch.setattr(config, "MODEL_READY_WAIT", 30)
    state = api.Models()  # still loading: get_rag would wait 30 s
    waited = threading.Event()
    state.done.wait = lambda timeout=None: waited.set()
    r = post("x" * (config.MAX_QUESTION_CHARS + 1), None, state)
    assert r.status_code == 422 and not waited.is_set()


def test_the_secret_is_still_checked_before_the_cap(monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", "test-secret")
    r = post("x" * (config.MAX_QUESTION_CHARS + 1), CountingRAG())
    assert r.status_code == 401 and r.json() == {"detail": "unauthorized"}
