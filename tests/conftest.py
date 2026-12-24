"""Blank the .env settings before src.config loads them: tests use the code defaults and never hold a real key.
And no test can reach the network: only this machine answers."""
import os
import socket

import pytest

BLANKED = ("LLM_BASE_URL", "LLM_MODEL", "LLM_PROMPT_VERSION", "LLM_API_KEY", "LLM_EXTRA_PARAMS",
           "OPENALEX_API_KEY", "OPENALEX_MAILTO", "QDRANT_URL", "QDRANT_API_KEY",
           "API_SHARED_SECRET", "CORS_ORIGINS", "LLM_TIMEOUT", "LLM_MAX_RETRIES", "LLM_MAX_RETRY_WAIT",
           "LLM_MAX_TOKENS", "LLM_DAILY_TOKEN_BUDGET", "PORT", "DESIGN_LLM_TIEBREAK", "API_DOCS",
           "RATE_LIMIT_PER_MINUTE", "RATE_LIMIT_PER_DAY", "TRUST_FORWARDED_FOR", "RAILWAY_ENVIRONMENT_NAME",
           "RAILWAY_ENVIRONMENT", "LOG_LEVEL", "RAILWAY_GIT_COMMIT_SHA", "CLAIM_CHECK_ENABLED", "CLAIM_CHECK_MODEL",
           "CLAIM_CHECK_BASE_URL",
           "CLAIM_CHECK_TIMEOUT", "REWRITE_ENABLED", "REWRITE_MODEL", "REWRITE_BASE_URL", "REWRITE_TIMEOUT",
           "REWRITE_EXTRA_PARAMS")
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
def no_real_models_at_api_startup(monkeypatch):
    """A test that runs the API lifespan (`with TestClient(api.app)`) must swap api.build_rag for a fake: the real
    one would load the embedder and reranker."""
    from src import api

    def real_models():
        raise AssertionError("tests must not load real models: monkeypatch src.api.build_rag")
    monkeypatch.setattr(api, "build_rag", real_models)


@pytest.fixture(autouse=True)
def no_claim_check(monkeypatch):
    """The claim check is on by default and would call a real checker model: off here; tests/test_claim_check.py
    turns it on with a fake checker."""
    from src import config
    monkeypatch.setattr(config, "CLAIM_CHECK_ENABLED", False)


@pytest.fixture(autouse=True)
def no_rewrite(monkeypatch):
    """The question rewrite would call a real model: off here; tests/test_rewrite.py turns it on with a fake."""
    from src import config
    monkeypatch.setattr(config, "REWRITE_ENABLED", False)


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    """Tests post /ask many times from one client: the shared limiter is off; rate-limit tests set their own."""
    from src import api
    from src.ratelimit import RateLimiter
    monkeypatch.setattr(api, "limiter", RateLimiter(per_minute=0, per_day=0))


@pytest.fixture(autouse=True)
def no_committed_design_audit(monkeypatch, tmp_path):
    """curate writes evals/design/conflicts.csv (committed); a test run writes a temp copy instead."""
    from src import config
    monkeypatch.setattr(config, "DESIGN_CONFLICTS", tmp_path / "design_conflicts.csv")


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


class FakeSparse:
    """Stands in for src.embed.SparseEmbedder: one term per distinct lowercase word (crc32 index), weight = count.
    No model files."""
    model_name = "fake-bm25"

    def __init__(self):
        self.documents, self.queries = [], []

    @staticmethod
    def vector(text, weigh=True):
        import zlib
        from qdrant_client import models
        counts = {}
        for word in text.lower().split():
            i = zlib.crc32(word.strip(".,?!:()").encode())
            counts[i] = counts.get(i, 0) + 1
        return models.SparseVector(indices=list(counts), values=[float(c if weigh else 1) for c in counts.values()])

    def embed_documents(self, texts):
        self.documents += texts
        return [self.vector(t) for t in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return self.vector(text, weigh=False)


@pytest.fixture
def mem_store():
    """Factory: a VectorStore on an in-memory Qdrant with the fake embedder; the collection exists unless
    create=False. Tests never open data/qdrant."""
    from qdrant_client import QdrantClient
    from src.store import VectorStore

    def make(name="test", create=True, client=None):
        store = VectorStore(name, client=client or QdrantClient(location=":memory:"), embedder=FakeEmbedder(),
                            sparse=FakeSparse())
        if create:
            store.create(name)
        return store
    return make


@pytest.fixture(autouse=True)
def no_eval_pacing(monkeypatch):
    """Eval calls are paced 10 a minute per model (eval_claim_check.pace); fakes never need to wait."""
    from src import eval_claim_check
    monkeypatch.setattr(eval_claim_check, "CALL_GAP", 0.0)
