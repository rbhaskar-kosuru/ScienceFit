"""src.api loads no models at import, and /health doesn't build the RAG (reranker, torch)."""
import subprocess
import sys

from fastapi.testclient import TestClient
from src import api, config


def test_importing_the_api_builds_no_rag_and_imports_no_torch():
    code = ("import sys, src.rag as r; built = []; r.RAG.__init__ = lambda *a, **k: built.append(1)\n"
            "import src.api; print('torch' in sys.modules, built)")
    out = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "[]"]


class FakeStore:
    def count(self):
        return 7


def test_health_uses_the_store_only(monkeypatch):
    def no_rag():
        raise AssertionError("/health must not build the RAG")
    monkeypatch.setattr(api.ollama, "list", lambda: {"models": []})
    api.app.dependency_overrides.update({api.get_store: FakeStore, api.get_rag: no_rag})
    try:
        body = TestClient(api.app).get("/health").json()
    finally:
        api.app.dependency_overrides.clear()
    assert (body["status"], body["ollama"], body["chunks"]) == ("ok", True, 7)


def test_get_rag_is_built_once(monkeypatch):
    built = []
    monkeypatch.setattr(api, "RAG", lambda store=None: built.append(store) or object())
    monkeypatch.setattr(api, "get_store", lambda: "store")
    api.get_rag.cache_clear()
    try:
        assert api.get_rag() is api.get_rag() and built == ["store"]
    finally:
        api.get_rag.cache_clear()
