"""src.api loads no models at import; /health reports the store and model names (503 when it can't answer) without
loading a model; /ask needs the shared secret when one is set; CORS only for listed origins."""
import os
import subprocess
import sys

import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from src import api, config
from src.store import StoreError


def test_importing_the_api_builds_no_rag_and_loads_no_model_runtime():
    code = ("import sys, src.rag as r; built = []; r.RAG.__init__ = lambda *a, **k: built.append(1)\n"
            "import src.api; print([m in sys.modules for m in ('fastembed', 'onnxruntime', 'torch')], built)")
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[False, False, False] []"


class FakeStore:
    name = "corpus_v1__nomic-v1.5"

    def __init__(self, count=7, error=None):
        self._count, self._error = count, error

    def count(self):
        if self._error:
            raise self._error
        return self._count


def health(store):
    def no_rag():
        raise AssertionError("/health must not build the RAG")
    api.app.dependency_overrides.update({api.get_store: lambda: store, api.get_rag: no_rag})
    try:
        return TestClient(api.app).get("/health")
    finally:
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
    def ask(self, question, top_k):
        return {"answer": f"echo {question}", "refused": False, "sources": []}


@pytest.fixture
def client():
    api.app.dependency_overrides.update({api.get_rag: FakeRAG, api.get_store: lambda: FakeStore()})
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


def test_get_rag_is_built_once(monkeypatch):
    built = []
    monkeypatch.setattr(api, "RAG", lambda store=None: built.append(store) or object())
    monkeypatch.setattr(api, "get_store", lambda: "store")
    api.get_rag.cache_clear()
    try:
        assert api.get_rag() is api.get_rag() and built == ["store"]
    finally:
        api.get_rag.cache_clear()
