"""Qdrant store (in-memory), incremental ingest, --rebuild switch-over, embedder prefixes, reranker scores.
No network, no model downloads: FakeEmbedder (conftest) and fake FastEmbed models."""
import math

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src import config, ingest, store as store_mod
from src.embed import Embedder
from src.ingest import PaperLoader
from src.rag import RAG
from src.rerank import Reranker
from src.store import StoreError, VectorStore, point_id
from tests.conftest import FakeEmbedder, FakeSparse

ALIAS = "corpus_test__fake"


# --- store ---


def test_store_add_search_and_delete(mem_store):
    store = mem_store()
    store.add("a_2020", ["one", "two"], {"title": "A"})
    store.add("b_2021", ["three"], {"title": "B"})
    assert store.count() == 3 and {h["paper"] for h in store.query("q", k=10)} == {"a_2020", "b_2021"}
    store.delete_paper("a_2020")
    assert store.count() == 1 and [h["paper"] for h in store.query("q")] == ["b_2021"]
    assert store.embedder.queries == ["q", "q"]  # the Embedder adds QUERY_PREFIX


def test_payload_round_trips_with_section_secondhand_and_text_source(mem_store):
    store = mem_store()
    meta = {"title": "Volume", "year": 2017, "design": "rct", "score": 0.8, "curated": True, "text_source": "xml"}
    store.add("a_2020", ["We found gains.", "Doe et al. [6] reported gains."], meta, ["results", "discussion"])
    hits = sorted(store.query("q"), key=lambda h: h["chunk_index"])
    assert hits[0] == {**meta, "paper": "a_2020", "chunk_index": 0, "section": "results", "secondhand": False,
                       "text": "We found gains.", "distance": pytest.approx(hits[0]["distance"]),
                       "search_score": pytest.approx(1 - hits[0]["distance"])}
    assert hits[1]["secondhand"] is True and "fingerprint" not in hits[1] and "meta_hash" not in hits[1]
    assert 0 <= hits[0]["distance"] <= 2  # cosine distance = 1 - similarity


def test_point_ids_are_deterministic_and_a_shorter_paper_loses_its_extra_chunks(mem_store):
    assert point_id("a_2020", 0) == point_id("a_2020", 0) != point_id("a_2020", 1)
    store = mem_store()
    store.add("a_2020", ["one", "two", "three"], {"title": "A"})
    store.add("a_2020", ["only"], {"title": "A"})
    assert [(h["chunk_index"], h["text"]) for h in store.query("q")] == [(0, "only")]


def test_query_on_an_empty_or_missing_collection_returns_nothing(mem_store):
    assert mem_store().query("q") == [] and mem_store(create=False).count() == 0


# --- incremental ingest ---


def library(tmp_path, papers):
    """Abstract-only papers on disk: {paper_id: (abstract text, title)} -> manifest records."""
    abstracts = tmp_path / "abstracts"
    abstracts.mkdir(exist_ok=True)
    for f in abstracts.iterdir():
        f.unlink()
    records = []
    for pid, (text, title) in papers.items():
        (abstracts / f"{pid}.txt").write_text(text)
        records.append({"paper_id": pid, "included": True, "title": title, "text_source": "abstract", "score": 0.9})
    return records


def run(tmp_path, store, records, rebuild=False):
    return ingest.ingest_all(papers_dir=tmp_path, records=records, store=store, rebuild=rebuild,
                             xml_dir=tmp_path / "xml", abstracts_dir=tmp_path / "abstracts", alias=ALIAS)


def test_first_ingest_builds_a_collection_behind_the_alias(tmp_path, mem_store):
    store = mem_store(ALIAS, create=False)
    counts = run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A"), "b_2021": ("Sets.", "B")}))
    assert counts == {"added": 2, "changed": 0, "metadata": 0, "deleted": 0, "unchanged": 0, "chunks": 2}
    assert store.target(ALIAS).startswith(ALIAS + "__") and store.name == ALIAS


def test_incremental_ingest_adds_changes_deletes_and_skips(tmp_path, mem_store):
    store = mem_store(ALIAS, create=False)
    run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A"), "b_2021": ("Sets.", "B"),
                                            "c_2022": ("Load.", "C")}))
    store.embedder.documents.clear()
    records = library(tmp_path, {"a_2020": ("Gains rose.", "A"), "b_2021": ("Sets went up.", "B"),
                                 "d_2023": ("Rest.", "D")})
    counts = run(tmp_path, store, records)
    assert counts == {"added": 1, "changed": 1, "metadata": 0, "deleted": 1, "unchanged": 1, "chunks": 3}
    assert store.embedder.documents == ["Paper: B. Section: abstract.\nSets went up.",
                                        "Paper: D. Section: abstract.\nRest."]  # a_2020 was not re-embedded
    assert {h["paper"]: h["text"] for h in store.query("q")} == {"a_2020": "Gains rose.", "b_2021": "Sets went up.",
                                                                 "d_2023": "Rest."}
    store.embedder.documents.clear()
    assert run(tmp_path, store, records)["unchanged"] == 3 and store.embedder.documents == []


def test_metadata_only_change_updates_payload_without_re_embedding(tmp_path, mem_store):
    store = mem_store(ALIAS, create=False)
    records = library(tmp_path, {"a_2020": ("Gains rose.", "A")})
    run(tmp_path, store, records)
    store.embedder.documents.clear()
    records[0]["score"] = 0.5
    assert run(tmp_path, store, records)["metadata"] == 1 and store.embedder.documents == []
    assert store.query("q")[0]["score"] == 0.5


def test_fingerprint_covers_source_text_title_chunking_and_embedder(monkeypatch):
    base = ("a", "xml", ["text"], ["results"], {"title": "T"})
    fp = ingest.fingerprint(*base)
    assert fp == ingest.fingerprint(*base)
    assert fp != ingest.fingerprint("a", "pdf", ["text"], ["results"], {"title": "T"})
    assert fp != ingest.fingerprint("a", "xml", ["text!"], ["results"], {"title": "T"})
    assert fp != ingest.fingerprint("a", "xml", ["text"], ["results"], {"title": "T2"})
    assert fp != ingest.fingerprint(*base, embed_model="other")
    assert fp == ingest.fingerprint("a", "xml", ["text"], ["results"], {"title": "T", "score": 0.1})  # payload only
    monkeypatch.setattr(config, "CHUNK_TOKENS", config.CHUNK_TOKENS + 1)
    assert fp != ingest.fingerprint(*base)


def test_fingerprint_covers_the_bm25_setup(monkeypatch):
    base = ("a", "xml", ["text"], ["results"], {"title": "T"})
    fp = ingest.fingerprint(*base)
    monkeypatch.setattr(config, "SPARSE_MODEL", "other/bm25")
    assert fp != ingest.fingerprint(*base)


def test_chars_chunker_fingerprint_covers_its_size(monkeypatch):
    base = ("a", "xml", ["text"], ["results"], {"title": "T"})
    monkeypatch.setattr(config, "CHUNKER", "chars")
    fp = ingest.fingerprint(*base)
    monkeypatch.setattr(config, "CHUNK_SIZE", config.CHUNK_SIZE + 1)
    assert fp != ingest.fingerprint(*base)


# --- --rebuild ---


def test_rebuild_with_keep_old_keeps_the_previous_collection(tmp_path, mem_store):
    store = mem_store(ALIAS, create=False)
    run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A")}))
    first = store.target(ALIAS)
    ingest.ingest_all(papers_dir=tmp_path, records=library(tmp_path, {"a_2020": ("Gains rose.", "A")}), store=store,
                      rebuild=True, xml_dir=tmp_path / "xml", abstracts_dir=tmp_path / "abstracts", alias=ALIAS,
                      keep_old=True)
    names = {c.name for c in store.client.get_collections().collections}
    assert store.target(ALIAS) != first and names == {first, store.target(ALIAS)}


def test_rebuild_switches_the_alias_only_when_complete_and_drops_the_old_collection(tmp_path, mem_store):
    store = mem_store(ALIAS, create=False)
    run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A")}))
    first = store.target(ALIAS)
    counts = run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A")}), rebuild=True)
    assert counts["added"] == 1 and store.target(ALIAS) != first
    assert [c.name for c in store.client.get_collections().collections] == [store.target(ALIAS)]


def test_failed_rebuild_keeps_the_working_index_and_leaves_no_partial_collection(tmp_path, mem_store, monkeypatch):
    store = mem_store(ALIAS, create=False)
    run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A")}))
    working = store.target(ALIAS)
    records = library(tmp_path, {"a_2020": ("Gains rose.", "A"), "b_2021": ("Sets.", "B")})

    def boom(*a, **k):
        if store.name != ALIAS and store.count() >= 1:
            raise RuntimeError("embedder crashed")
        return VectorStore.add(store, *a, **k)
    monkeypatch.setattr(store, "add", boom)
    with pytest.raises(RuntimeError):
        run(tmp_path, store, records, rebuild=True)
    assert store.target(ALIAS) == working and store.name == ALIAS
    assert [c.name for c in store.client.get_collections().collections] == [working]
    assert [h["paper"] for h in store.query("q")] == ["a_2020"]


def test_local_store_on_disk_survives_a_reopen(tmp_path):
    path = tmp_path / "qdrant"
    store = VectorStore(ALIAS, client=store_mod.connect(path), embedder=FakeEmbedder(), sparse=FakeSparse())
    run(tmp_path, store, library(tmp_path, {"a_2020": ("Gains rose.", "A")}))
    store.close()
    reopened = VectorStore(ALIAS, client=store_mod.connect(path), embedder=FakeEmbedder(), sparse=FakeSparse())
    assert reopened.count() == 1 and reopened.papers()["a_2020"]["chunks"] == 1
    reopened.close()


def test_a_second_process_on_the_local_store_gets_a_clear_error(tmp_path):
    path = tmp_path / "qdrant"
    holder = store_mod.connect(path)
    try:
        with pytest.raises(StoreError, match="stop the API"):
            store_mod.connect(path)
    finally:
        holder.close()


# --- key safety ---


FAKE_KEY = "qdrant-fake-key-1234567890abcdef"


def test_qdrant_key_never_appears_in_store_errors(monkeypatch):
    monkeypatch.setattr(config, "QDRANT_API_KEY", FAKE_KEY)
    client = store_mod.connect(url="http://localhost:9", api_key=FAKE_KEY)  # nothing listens on port 9
    store = VectorStore(ALIAS, client=client, embedder=FakeEmbedder(), sparse=FakeSparse())
    with pytest.raises(StoreError) as info:
        store.count()
    assert FAKE_KEY not in str(info.value) and FAKE_KEY not in repr(info.value)
    assert "localhost:9" not in str(info.value)  # no request URL in errors either
    assert info.value.__cause__ is None and info.value.__suppress_context__  # the client error isn't chained
    assert str(info.value).startswith("Qdrant: counting points failed")


def test_store_errors_redact_a_key_the_client_put_in_its_message(monkeypatch):
    monkeypatch.setattr(config, "QDRANT_API_KEY", FAKE_KEY)

    class LeakyClient:
        def collection_exists(self, name):
            raise ValueError(f"bad request to https://xyz.cloud.qdrant.io:6333/collections with api-key: {FAKE_KEY}")
    with pytest.raises(StoreError) as info:
        VectorStore(ALIAS, client=LeakyClient(), embedder=FakeEmbedder(), sparse=FakeSparse()).count()
    assert FAKE_KEY not in str(info.value) and "cloud.qdrant.io" not in str(info.value)


# --- embedder ---


class FakeTextEmbedding:
    def __init__(self, dim=768):
        self.seen, self.dim = [], dim

    def embed(self, texts, batch_size=32):
        self.seen += list(texts)
        return (np.ones(self.dim) for _ in texts)


def test_embedder_adds_nomic_prefixes_and_loads_nothing_until_used():
    emb = Embedder()
    assert emb._model is None
    emb._model = FakeTextEmbedding()
    assert len(emb.embed_documents(["chunk"])[0]) == 768 and len(emb.embed_query("question")) == 768
    assert emb._model.seen == [config.DOC_PREFIX + "chunk", config.QUERY_PREFIX + "question"]
    assert emb.embed_documents([]) == []


def test_embedder_refuses_vectors_of_the_wrong_size():
    emb = Embedder()
    emb._model = FakeTextEmbedding(dim=384)
    with pytest.raises(ValueError, match="wrong size"):
        emb.embed_query("q")


# --- reranker ---


class FakeCrossEncoder:
    def __init__(self, logits):
        self.logits, self.calls = logits, []

    def rerank(self, query, documents, batch_size=64):
        self.calls.append((query, list(documents)))
        return iter(self.logits)


def test_reranker_returns_fastembed_logits_unchanged_in_passage_order():
    model = FakeCrossEncoder([-9.5, 3.2])
    assert Reranker(model=model).score("q", ["p1", "p2"]) == [-9.5, 3.2]
    assert model.calls == [("q", ["p1", "p2"])] and Reranker(model=model).score("q", []) == []


def test_reranker_refuses_a_score_count_mismatch():
    with pytest.raises(ValueError, match="1 scores for 2"):
        Reranker(model=FakeCrossEncoder([1.0])).score("q", ["a", "b"])


def test_rag_ranks_by_logit_and_thresholds_on_the_sigmoid(mem_store, monkeypatch):
    monkeypatch.setattr(config, "MIN_SEARCH_SCORE", None)  # the rerank cutoff alone; the fallback has its own tests
    store = mem_store()
    for pid in ("on_2020", "off_2021", "edge_2022"):
        store.add(pid, [f"text of {pid}"], {"title": pid, "score": 0.5})
    logit_for = {"on_2020": 4.0, "off_2021": -6.0, "edge_2022": math.log(0.1 / 0.9) + 1e-6}

    class ByPaper:
        def score(self, question, passages):
            return [next(v for k, v in logit_for.items() if k in p.split("\n")[0]) for p in passages]
    rag = RAG(store, ByPaper(), generate=lambda system, prompt: "Answer [on_2020].")
    res = rag.ask("how many sets for hypertrophy")
    assert [s["paper_id"] for s in res["sources"]] == ["on_2020", "edge_2022"]  # off_2021: sigmoid < 0.1
    logit_for.update(on_2020=-5.0, edge_2022=-4.0)
    assert rag.ask("how many sets for hypertrophy")["refused"]


def test_a_server_client_keeps_no_idle_connection_open(monkeypatch):
    """A pooled idle connection to Qdrant Cloud kept Railway awake (handoff SLEEP): server clients get no
    keep-alive, so each request closes its connection."""
    from src import store
    client = store.connect(url="http://qdrant.test:6333", api_key="")
    assert client._client._rest_args["limits"].max_keepalive_connections == 0
    assert store.no_idle_connections().max_keepalive_connections == 0
