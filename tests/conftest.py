"""Blank the .env settings before src.config loads them: tests use the code defaults and never hold a real key.
And no test can reach the network: only this machine answers."""
import os
import socket

import pytest

BLANKED = ("LLM_BASE_URL", "LLM_MODEL", "LLM_PROMPT_VERSION", "LLM_API_KEY", "LLM_EXTRA_PARAMS",
           "OPENALEX_API_KEY", "OPENALEX_MAILTO", "QDRANT_URL", "QDRANT_API_KEY")
for name in BLANKED:
    os.environ[name] = ""

LOCAL = {"localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    connect, lookup = socket.socket.connect, socket.getaddrinfo

    def guarded_connect(self, address):
        if isinstance(address, tuple) and address[0] not in LOCAL:
            raise OSError("network blocked in tests")
        return connect(self, address)

    def guarded_lookup(host, *args, **kwargs):
        if host not in LOCAL:
            raise OSError("network blocked in tests")
        return lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_lookup)


class WordTokens:
    """Stands in for src.chunking.MiniLMTokens: word count, no tokenizer files (the default chunker counts tokens)."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, text: str) -> int:
        return len(text.split())


@pytest.fixture(autouse=True)
def no_tokenizer_files(monkeypatch):
    from src import chunking
    monkeypatch.setattr(chunking, "MiniLMTokens", WordTokens)


@pytest.fixture(autouse=True)
def audit_to_tmp(monkeypatch, tmp_path):
    """Curate runs in tests write their gate audit to a temp folder, never evals/runs/."""
    from src import config
    monkeypatch.setattr(config, "GATE_AUDIT_DIR", tmp_path / "audit")


class FakeEmbedder:
    """Stands in for src.embed.Embedder: no model. Records what it was asked to embed (without prefixes, which the
    real Embedder adds)."""
    dim = 3
    model_name = "fake-embedder"

    def __init__(self):
        self.documents, self.queries = [], []

    def embed_documents(self, texts):
        self.documents += texts
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.5, 0.2]


@pytest.fixture
def mem_store():
    """Factory: a VectorStore on an in-memory Qdrant with the fake embedder; the collection exists unless
    create=False. Tests never open data/qdrant."""
    from qdrant_client import QdrantClient
    from src.store import VectorStore

    def make(name="test", create=True, client=None):
        store = VectorStore(name, client=client or QdrantClient(location=":memory:"), embedder=FakeEmbedder())
        if create:
            store.create(name)
        return store
    return make
