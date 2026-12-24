"""src.api loads no models at import; the lifespan loads them in a thread (fakes here: no real model) and /health
says "loading" (503) until they are ready, "degraded" (503) after a failed load; /health reports the store and model
names (503 when it can't answer); /ask needs the shared secret when one is set; CORS only for listed origins."""
import logging
import os
import subprocess
import sys
import threading

import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from src import api, config
from src.store import StoreError


def test_importing_the_api_builds_no_rag_and_loads_no_model_runtime_or_dev_package():
    code = ("import sys, src.rag as r; built = []; r.RAG.__init__ = lambda *a, **k: built.append(1)\n"
            "import src.api; print([m for m in ('fastembed', 'onnxruntime', 'torch', 'pypdf', 'streamlit', 'yaml',"
            " 'httpx', 'pytest') if m in sys.modules], built)")
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[] []"


class FakeStore:
    name = "corpus_v1__nomic-v1.5"

    def __init__(self, count=7, error=None):
        self._count, self._error = count, error

    def count(self):
        if self._error:
            raise self._error
        return self._count


def ready():
    state = api.Models(status="ready", rag=FakeRAG())
    state.done.set()
    return state


HEALTH_SECRET = "test-health-secret-321"


def health(store, state=None, secret=HEALTH_SECRET, configured=HEALTH_SECRET):
    """GET /health with API_SHARED_SECRET set to `configured`, sending `secret` (None: no header). The default sends
    the valid secret, so the full body comes back."""
    def no_rag():
        raise AssertionError("/health must not build the RAG")
    state = state or ready()
    api.app.dependency_overrides.update({api.get_store: lambda: store, api.get_rag: no_rag,
                                         api.get_models: lambda: state})
    headers = {"X-API-Secret": secret} if secret is not None else {}
    old = config.API_SHARED_SECRET
    config.API_SHARED_SECRET = configured
    try:
        return TestClient(api.app).get("/health", headers=headers)
    finally:
        config.API_SHARED_SECRET = old
        api.app.dependency_overrides.clear()


def test_health_is_200_with_store_count_model_names_and_prompt_version():
    r = health(FakeStore())
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "store": "qdrant (local)", "collection": "corpus_v1__nomic-v1.5", "chunks": 7,
                        "embedder": config.EMBED_MODEL, "reranker": config.RERANK_MODEL, "llm": config.LLM_MODEL,
                        "prompt_version": config.LLM_PROMPT_VERSION}
    assert "ollama" not in r.json()


def test_health_is_503_on_an_empty_store():
    r = health(FakeStore(count=0))
    assert r.status_code == 503 and (r.json()["status"], r.json()["chunks"]) == ("degraded", 0)
    assert "error" not in r.json()


def test_health_is_503_on_a_store_error_with_no_url_or_key(monkeypatch):
    monkeypatch.setattr(config, "QDRANT_URL", "https://qdrant.example:6333")
    monkeypatch.setattr(config, "QDRANT_API_KEY", "test-qdrant-key-123")
    r = health(FakeStore(error=StoreError("Qdrant: counting points failed (ConnectError: refused)")))
    body = r.json()
    assert r.status_code == 503 and (body["status"], body["chunks"]) == ("degraded", 0)
    assert body["error"].startswith("Qdrant: counting")
    assert "qdrant.example" not in r.text and "test-qdrant-key-123" not in r.text


# --- Shared secret on /ask ---

SECRET = "test-shared-secret-789"


class FakeRAG:
    def ask(self, question, top_k, record=None, small_talk_turns=0):
        return {"answer": f"echo {question}", "refused": False, "sources": [], "unverified_citations": [],
                "no_citations": False}


@pytest.fixture
def client():
    api.app.dependency_overrides.update({api.get_rag: FakeRAG, api.get_store: lambda: FakeStore(),
                                         api.get_models: ready})
    try:
        yield TestClient(api.app)
    finally:
        api.app.dependency_overrides.clear()


def post_ask(client, headers=None, body=None):
    return client.post("/ask", json=body or {"question": "How many sets?"}, headers=headers or {})


def test_ask_with_the_secret_set_and_the_right_header_answers(client, monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)
    r = post_ask(client, {"X-API-Secret": SECRET})
    assert r.status_code == 200 and r.json()["answer"] == "echo How many sets?"


@pytest.mark.parametrize("headers", [{}, {"X-API-Secret": ""}, {"X-API-Secret": "wrong"},
                                     {"X-API-Secret": SECRET + "x"}, {"X-API-Secret": SECRET[:-1]}])
def test_ask_without_the_right_secret_is_401_and_never_echoes_it(client, monkeypatch, headers):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)
    r = post_ask(client, headers)
    assert r.status_code == 401 and r.json() == {"detail": "unauthorized"}
    assert SECRET not in r.text and SECRET not in str(r.headers)


def test_the_secret_is_checked_before_the_body(client, monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)
    assert post_ask(client, body={"question": ""}).status_code == 401


def test_ask_is_open_when_the_secret_is_unset(client, monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", "")
    assert post_ask(client).status_code == 200
    assert post_ask(client, {"X-API-Secret": "anything"}).status_code == 200


@pytest.mark.parametrize("secret", ["", SECRET])
def test_health_is_open_with_or_without_the_secret(client, monkeypatch, secret):
    monkeypatch.setattr(config, "API_SHARED_SECRET", secret)
    assert client.get("/health").status_code == 200


# --- CORS ---

ORIGIN = "https://sciencefit.example"


def preflight(app, origin=ORIGIN, headers="X-API-Secret, Content-Type"):
    return TestClient(app).options("/ask", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                    "Access-Control-Request-Headers": headers})


def test_no_cors_origins_means_no_cors_middleware_and_no_cors_headers():
    app = api.build_app([])
    assert not any(m.cls is CORSMiddleware for m in app.user_middleware)
    assert "access-control-allow-origin" not in preflight(app).headers


def test_cors_origins_allow_exactly_those_origins_methods_and_headers():
    app = api.build_app([ORIGIN])
    cors = [m for m in app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors) == 1
    options = cors[0].kwargs
    assert options == {"allow_origins": [ORIGIN], "allow_methods": ["GET", "POST"],
                       "allow_headers": ["X-API-Secret", "Content-Type"], "allow_credentials": False}
    ok = preflight(app)
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == ORIGIN
    assert "access-control-allow-credentials" not in ok.headers
    assert "access-control-allow-origin" not in preflight(app, origin="https://evil.example").headers
    assert preflight(app, headers="Authorization").status_code == 400


def test_cors_origins_setting_is_parsed_from_a_comma_separated_list():
    code = "import src.config as c; print(c.CORS_ORIGINS)"
    env = {**os.environ, "CORS_ORIGINS": " https://a.example, ,https://b.example "}
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True, check=True,
                         env=env)
    assert out.stdout.strip() == "['https://a.example', 'https://b.example']"


def test_get_store_is_built_once(monkeypatch):
    built = []
    monkeypatch.setattr(api, "VectorStore", lambda: built.append(1) or object())
    api._store.cache_clear()
    try:
        assert api.get_store() is api.get_store() and built == [1]
    finally:
        api._store.cache_clear()


# --- Startup model loading (fake models only) ---


class FakeModel:
    def __init__(self):
        self.calls = []

    def embed_query(self, text):
        self.calls.append(("embed", text))

    def score(self, question, passages):
        self.calls.append(("score", question, tuple(passages)))
        return [0.0] * len(passages)


class LoadableRAG(FakeRAG):
    def __init__(self):
        self.reranker, self.store = FakeModel(), type("S", (), {})()
        self.store.embedder, self.store.sparse = FakeModel(), FakeModel()


def test_load_warms_the_embedder_and_reranker_and_becomes_ready(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_MODE", "dense")
    state, rag = api.Models(), LoadableRAG()
    state.load(lambda: rag)
    assert (state.status, state.error, state.rag, state.done.is_set()) == ("ready", None, rag, True)
    assert rag.store.embedder.calls == [("embed", api.WARM_UP_TEXT)]
    assert rag.reranker.calls == [("score", api.WARM_UP_TEXT, (api.WARM_UP_TEXT,))]
    assert rag.store.sparse.calls == []  # BM25 only warms when the search mode uses it


def test_load_warms_bm25_when_the_search_mode_uses_it(monkeypatch):
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")
    rag = LoadableRAG()
    api.Models().load(lambda: rag)
    assert rag.store.sparse.calls == [("embed", api.WARM_UP_TEXT)]


def test_a_failed_load_logs_one_redacted_error_line_and_exits_non_zero(monkeypatch, caplog):
    monkeypatch.setattr(config, "LLM_API_KEY", "gsk_test_fake_key_12345678")

    def broken():
        raise RuntimeError("model file missing; auth gsk_test_fake_key_12345678 at https://u:pw@host.example")
    exits = []
    state = api.Models(exit=exits.append)
    with caplog.at_level(logging.ERROR, logger="sciencefit"):
        state.load(broken)
    assert exits == [1]
    assert (state.status, state.rag, state.done.is_set()) == ("failed", None, True)
    assert state.error.startswith("RuntimeError: model file missing")
    assert "gsk_test" not in state.error and "pw@" not in state.error
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1 and "model loading failed, exiting: RuntimeError" in errors[0].getMessage()
    assert "gsk_test" not in caplog.text and "pw@" not in caplog.text


def test_the_default_exit_ends_the_process_with_code_1():
    assert api.Models().exit is os._exit


def test_a_real_process_exits_non_zero_when_the_startup_load_fails(tmp_path):
    """The loader thread's exit ends the whole process (uvicorn would otherwise keep serving 503)."""
    code = ("import time, src.api as a\n"
            "def broken(): raise RuntimeError('no model')\n"
            "a.build_rag = broken\n"
            "a.start_loading(a.Models())\n"
            "time.sleep(5)\n"
            "print('still running')")
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True, timeout=30,
                         env={**os.environ, "QDRANT_URL": "", "QDRANT_API_KEY": ""})
    assert out.returncode == 1 and "still running" not in out.stdout


def test_a_successful_load_never_exits():
    exits = []
    api.Models(exit=exits.append).load(LoadableRAG)
    assert exits == []


def test_health_is_503_loading_until_the_models_are_ready():
    r = health(FakeStore(), api.Models())
    assert r.status_code == 503 and r.json()["status"] == "loading" and r.json()["chunks"] == 7
    assert "error" not in r.json()


def test_health_is_503_degraded_with_the_load_error_after_a_failed_load():
    state = api.Models(status="failed", error="RuntimeError: model file missing")
    r = health(FakeStore(), state)
    assert r.status_code == 503 and r.json()["status"] == "degraded"
    assert r.json()["error"] == "model loading failed: RuntimeError: model file missing"


def test_health_keeps_a_store_error_next_to_the_load_error():
    state = api.Models(status="failed", error="RuntimeError: x")
    r = health(FakeStore(error=StoreError("Qdrant: counting points failed")), state)
    assert r.json()["error"] == "Qdrant: counting points failed; model loading failed: RuntimeError: x"


def test_health_on_an_empty_store_stays_degraded_once_ready():
    r = health(FakeStore(count=0), ready())
    assert r.status_code == 503 and r.json()["status"] == "degraded"


def ask_with(state, headers=None):
    api.app.dependency_overrides.update({api.get_models: lambda: state, api.get_store: lambda: FakeStore()})
    try:
        return post_ask(TestClient(api.app), headers)
    finally:
        api.app.dependency_overrides.clear()


def test_ask_waits_for_loading_then_answers_with_the_loaded_rag(monkeypatch):
    state = api.Models()
    timer = threading.Timer(0.1, lambda: state.load(LoadableRAG))
    timer.start()
    r = ask_with(state)
    assert r.status_code == 200 and r.json()["answer"] == "echo How many sets?"


@pytest.mark.parametrize("status", ["loading", "failed"])
def test_ask_is_503_when_the_models_are_not_ready_in_time(monkeypatch, status):
    monkeypatch.setattr(config, "MODEL_READY_WAIT", 0.01)
    r = ask_with(api.Models(status=status))
    assert r.status_code == 503 and r.json() == {"detail": "models not ready"}


def test_ask_checks_the_secret_before_waiting_for_models(monkeypatch):
    monkeypatch.setattr(config, "API_SHARED_SECRET", SECRET)
    monkeypatch.setattr(config, "MODEL_READY_WAIT", 30)
    assert ask_with(api.Models()).status_code == 401  # returns at once: no 30 s wait


def test_the_lifespan_loads_models_in_the_background_loading_then_ok(monkeypatch):
    gate, state = threading.Event(), api.Models()

    def slow_build():
        gate.wait(5)
        return LoadableRAG()
    monkeypatch.setattr(api, "models", state)
    monkeypatch.setattr(api, "build_rag", slow_build)
    api.app.dependency_overrides[api.get_store] = lambda: FakeStore()
    try:
        with TestClient(api.app) as client:  # runs the lifespan
            assert client.get("/health").json()["status"] == "loading"
            gate.set()
            assert state.done.wait(5)
            r = client.get("/health")
            assert r.status_code == 200 and r.json()["status"] == "ok"
    finally:
        api.app.dependency_overrides.clear()
