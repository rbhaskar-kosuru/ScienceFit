"""src.api loads no models at import, and /health reports the store and model names without loading a model."""
import subprocess
import sys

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
        return TestClient(api.app).get("/health").json()
    finally:
        api.app.dependency_overrides.clear()


def test_health_reports_store_count_and_model_names_without_ollama():
    body = health(FakeStore())
    assert body == {"status": "ok", "store": "qdrant (local)", "collection": "corpus_v1__nomic-v1.5", "chunks": 7,
                    "embedder": config.EMBED_MODEL, "reranker": config.RERANK_MODEL, "llm": config.LLM_MODEL}
    assert "ollama" not in body


def test_health_is_degraded_on_an_empty_or_unreachable_store():
    assert health(FakeStore(count=0))["status"] == "degraded"
    body = health(FakeStore(error=StoreError("Qdrant: counting points failed (ConnectError: refused)")))
    assert (body["status"], body["chunks"]) == ("degraded", 0) and body["error"].startswith("Qdrant: counting")


def test_get_rag_is_built_once(monkeypatch):
    built = []
    monkeypatch.setattr(api, "RAG", lambda store=None: built.append(store) or object())
    monkeypatch.setattr(api, "get_store", lambda: "store")
    api.get_rag.cache_clear()
    try:
        assert api.get_rag() is api.get_rag() and built == ["store"]
    finally:
        api.get_rag.cache_clear()
