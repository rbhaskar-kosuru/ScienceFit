"""Search modes (dense / bm25 / hybrid), BM25 vectors next to the dense ones, dense-only collections from before,
and src.migrate with named + sparse vectors. In-memory Qdrant, fake embedders, synthetic text only."""
import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from src import config, ingest, migrate
from src.embed import SparseEmbedder
from src.eval_retrieval import CachedStore
from src.rag import RAG
from src.store import StoreError, VectorStore, point_id
from tests.conftest import FakeEmbedder, FakeSparse

ALIAS = "c_v1"


def filled(mem_store):
    store = mem_store()
    store.add("bfr_2020", ["Low-load BFR training raised strength."], {"title": "Cuffs"}, ["results"])
    store.add("vol_2021", ["More weekly sets gave more growth."], {"title": "Volume"}, ["results"])
    store.add("pro_2022", ["Protein intake and lean mass."], {"title": "Protein"}, ["results"])
    return store


def test_new_collections_store_named_dense_and_bm25_vectors(mem_store):
    store = filled(mem_store)
    assert store.has_sparse()
    point = store.client.retrieve("test", [point_id("bfr_2020", 0)], with_vectors=True)[0]
    assert set(point.vector) == {config.DENSE_VECTOR, config.SPARSE_VECTOR}
    assert store.sparse.documents[0] == "Paper: Cuffs. Section: results.\nLow-load BFR training raised strength."


def test_bm25_mode_finds_the_exact_term(mem_store):
    store = filled(mem_store)
    hits = store.query("does bfr work", k=3, mode="bm25")
    assert hits[0]["paper"] == "bfr_2020" and "distance" not in hits[0] and hits[0]["search_score"] > 0
    assert store.sparse.queries == ["does bfr work"] and store.embedder.queries == []


def test_dense_mode_keeps_distance_and_uses_only_the_dense_vector(mem_store):
    store = filled(mem_store)
    hits = store.query("q", k=3, mode="dense")
    assert len(hits) == 3 and all(h["distance"] == pytest.approx(1 - h["search_score"]) for h in hits)
    assert store.sparse.queries == []


def test_hybrid_fuses_both_searches_with_rrf(mem_store, monkeypatch):
    store = filled(mem_store)
    monkeypatch.setattr(config, "RRF_K", 60)
    hits = store.query("bfr", k=3, mode="hybrid")
    assert {h["paper"] for h in hits} == {"bfr_2020", "vol_2021", "pro_2022"}
    assert store.sparse.queries == ["bfr"] and store.embedder.queries == ["bfr"]
    assert hits[0]["paper"] == "bfr_2020"  # first in BM25, in the dense list too: highest fused score
    assert all(h["search_score"] <= 2 / 60 + 1e-9 for h in hits)  # Qdrant's RRF: at most 1/k per list


def test_hybrid_respects_the_prefetch_limit(mem_store, monkeypatch):
    store = filled(mem_store)
    monkeypatch.setattr(config, "HYBRID_PREFETCH", 1)
    hits = store.query("bfr", k=3, mode="hybrid")
    assert len(hits) <= 2  # one from each list at most


def test_unknown_mode_is_refused(mem_store):
    with pytest.raises(ValueError, match="unknown search mode"):
        filled(mem_store).query("q", mode="sparse")


def dense_only(client, name="old"):
    """A collection as built before BM25: one unnamed dense vector."""
    client.create_collection(name, vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
    client.upsert(name, points=[models.PointStruct(id=point_id("a_2020", 0), vector=[1.0, 0.5, 0.5],
                                                   payload={"paper": "a_2020", "chunk_index": 0, "text": "x"})])


def test_a_dense_only_collection_still_answers_dense_and_refuses_bm25():
    client = QdrantClient(location=":memory:")
    dense_only(client)
    store = VectorStore("old", client=client, embedder=FakeEmbedder(), sparse=FakeSparse())
    assert not store.has_sparse()
    assert [h["paper"] for h in store.query("q", mode="dense")] == ["a_2020"]
    for mode in ("bm25", "hybrid"):
        with pytest.raises(StoreError, match="no BM25 vectors; rebuild"):
            store.query("q", mode=mode)


def test_incremental_ingest_on_a_dense_only_index_rebuilds_it(tmp_path, mem_store):
    client = QdrantClient(location=":memory:")
    dense_only(client, "c_v1__old")
    client.update_collection_aliases(change_aliases_operations=[models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name="c_v1__old", alias_name=ALIAS))])
    store = mem_store(ALIAS, create=False, client=client)
    (tmp_path / "abstracts").mkdir()
    (tmp_path / "abstracts" / "a_2020.txt").write_text("Gains rose.")
    records = [{"paper_id": "a_2020", "included": True, "title": "A", "text_source": "abstract", "score": 0.9}]
    ingest.ingest_all(papers_dir=tmp_path, records=records, store=store, xml_dir=tmp_path / "xml",
                      abstracts_dir=tmp_path / "abstracts", alias=ALIAS)
    assert store.target(ALIAS) != "c_v1__old" and store.has_sparse(ALIAS)
    assert not client.collection_exists("c_v1__old")  # replaced like any rebuild without --keep-old


def test_rag_searches_with_the_configured_mode(monkeypatch):
    calls = []

    class Store:
        def query(self, question, k=20, mode="dense"):
            calls.append(mode)
            return []

    class Reranker:
        def score(self, question, passages):
            return []

    rag = RAG(Store(), reranker=Reranker(), generate=None)
    rag.retrieve("how many sets per week")
    monkeypatch.setattr(config, "SEARCH_MODE", "hybrid")
    rag.retrieve("how many sets per week")
    assert calls == ["dense", "hybrid"]


def test_default_search_mode_is_dense():
    assert config.SEARCH_MODE == "dense" and config.SEARCH_MODE in config.SEARCH_MODES


def test_eval_cache_keeps_modes_apart():
    class Store:
        def query(self, question, k, mode):
            return [{"paper": mode}]

    cached = CachedStore(Store())
    assert cached.query("q", 5, "dense") == [{"paper": "dense"}]
    assert cached.query("q", 5, "bm25") == [{"paper": "bm25"}]


class FakeBm25:
    def embed(self, texts):
        return (type("E", (), {"indices": np.array([7, 3]), "values": np.array([1.5, 0.5])})() for _ in texts)

    def query_embed(self, text):
        return iter([type("E", (), {"indices": np.array([7]), "values": np.array([1.0])})()])


def test_sparse_embedder_loads_nothing_until_used_and_returns_qdrant_vectors():
    emb = SparseEmbedder()
    assert emb._model is None and emb.model_name == config.SPARSE_MODEL == "Qdrant/bm25"
    emb._model = FakeBm25()
    docs = emb.embed_documents(["a", "b"])
    assert [(d.indices, d.values) for d in docs] == [([7, 3], [1.5, 0.5])] * 2
    assert isinstance(docs[0].indices[0], int) and isinstance(docs[0].values[0], float)
    q = emb.embed_query("a")
    assert (q.indices, q.values) == ([7], [1.0]) and emb.embed_documents([]) == []


# --- migration of named dense + sparse vectors ---


@pytest.fixture
def hybrid_source(mem_store):
    client = QdrantClient(location=":memory:")
    store = mem_store("c_v1__built", client=client)
    for i in range(5):
        store.add(f"p_{2020 + i}", [f"chunk {i} about bfr", f"chunk {i} about sets"], {"title": f"T{i}"},
                  ["results"] * 2)
    client.update_collection_aliases(change_aliases_operations=[models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name="c_v1__built", alias_name=ALIAS))])
    return client


def test_migration_copies_sparse_vectors_and_the_named_config(hybrid_source):
    target = QdrantClient(location=":memory:")
    report = migrate.migrate(hybrid_source, target, alias=ALIAS)
    assert report["ok"] and report["copied"] == 10 and report["max_vector_diff"] <= migrate.TOLERANCE
    params = target.get_collection("c_v1__built").config.params
    assert set(params.vectors) == {config.DENSE_VECTOR} and params.vectors[config.DENSE_VECTOR].size == 3
    assert params.sparse_vectors[config.SPARSE_VECTOR].modifier == models.Modifier.IDF
    pid = point_id("p_2021", 0)
    a = hybrid_source.retrieve("c_v1__built", [pid], with_vectors=True)[0].vector[config.SPARSE_VECTOR]
    b = target.retrieve(ALIAS, [pid], with_vectors=True)[0].vector[config.SPARSE_VECTOR]
    assert dict(zip(a.indices, a.values)) == dict(zip(b.indices, b.values))
    store = VectorStore(ALIAS, client=target, embedder=FakeEmbedder(), sparse=FakeSparse())
    assert store.query("bfr", k=3, mode="hybrid") and store.query("bfr", k=3, mode="bm25")


def test_verify_catches_a_changed_sparse_vector(hybrid_source):
    target = QdrantClient(location=":memory:")
    migrate.migrate(hybrid_source, target, alias=ALIAS)
    pid = point_id("p_2020", 0)
    old = target.retrieve("c_v1__built", [pid], with_vectors=True)[0].vector
    target.update_vectors("c_v1__built", points=[models.PointVectors(id=pid, vector={
        config.DENSE_VECTOR: old[config.DENSE_VECTOR],
        config.SPARSE_VECTOR: models.SparseVector(indices=[1], values=[1.0])})])
    report = migrate.verify(hybrid_source, target, "c_v1__built", ALIAS, sample=10)
    assert not report["ok"] and report["max_vector_diff"] == float("inf")


def test_migration_refuses_a_dense_only_target_for_a_hybrid_source(hybrid_source):
    target = QdrantClient(location=":memory:")
    target.create_collection("c_v1__built", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
    with pytest.raises(StoreError, match="different vector config"):
        migrate.migrate(hybrid_source, target, alias=ALIAS)


def test_vector_diff_compares_dense_after_normalising():
    assert migrate.vector_diff([1.0, 0.0], [2.0, 0.0]) == 0.0
    assert migrate.vector_diff({"d": [1.0, 0.0]}, {"d": [1.0, 0.0], "s": [1.0]}) == float("inf")


# --- the comparison eval ---

from src import eval_hybrid as eh  # noqa: E402


def mode_run(r20, mrr, rows=None):
    summary = {"n": 2, "refused": 0, "dense": {m: r20 for m in ("r@5", "r@10", "r@20", "mrr", "ndcg@10")},
               "reranked": {"r@5": 0.5, "r@10": 0.6, "r@20": 0.7, "mrr": mrr, "ndcg@10": 0.5}, "final": {"recall": 0.5}}
    return {"sets": {"tuning": {"rows": rows or [], "summary": summary, "ms_search": 5.0, "ms_total": 90.0}}}


@pytest.mark.parametrize("dense, bm25, hybrid, winner", [
    ((0.80, 0.65), (0.70, 0.60), (0.85, 0.65), "hybrid"),   # +0.05 r@20, MRR equal
    ((0.80, 0.65), (0.70, 0.60), (0.84, 0.70), "dense"),    # +0.04 only
    ((0.80, 0.65), (0.70, 0.60), (0.90, 0.64), "dense"),    # MRR lower
    ((0.80, 0.65), (0.91, 0.70), (0.90, 0.66), "bm25"),     # beats both on both
    ((0.80, 0.65), (0.91, 0.66), (0.90, 0.67), "hybrid"),   # BM25 MRR below hybrid's
])
def test_winner_follows_bhaskars_rule(dense, bm25, hybrid, winner):
    runs = {"dense": mode_run(*dense), "bm25": mode_run(*bm25), "hybrid": mode_run(*hybrid)}
    assert eh.pick_winner(runs)["winner"] == winner


def row(qid, ranked, gold):
    return {"id": qid, "gold": gold, "dense": ranked, "reranked": ranked[:5]}


def test_breakdown_lists_gained_and_lost_questions_with_ranks():
    base = [row("Q1", ["x"] * 25 + ["g"], ["g"]), row("Q2", ["g"], ["g"]), row("Q3", ["a", "g"], ["g"])]
    mode = [row("Q1", ["g"], ["g"]), row("Q2", ["x"] * 30, ["g"]), row("Q3", ["g"], ["g"])]
    moves = eh.changes(base, mode, "dense", 20)
    assert moves == {"gained": [{"id": "Q1", "gold": ["g"], "dense_rank": 26, "mode_rank": 1}],
                     "lost": [{"id": "Q2", "gold": ["g"], "dense_rank": 1, "mode_rank": None}]}


def test_search_mode_is_restored_after_a_run():
    with eh.search_mode("bm25"):
        assert config.SEARCH_MODE == "bm25"
    assert config.SEARCH_MODE == "dense"


def test_results_table_holds_numbers_and_latency_only():
    lines = eh.table({"dense": mode_run(0.8, 0.65)}, "tuning")
    assert lines[2].startswith("| dense | 0.800 | 0.700 | 0.500 |") and "90 (5 search)" in lines[2]


# --- payload-only sync (the post-merge design-label command) ---


def relabel(client, paper: str, design: str, score: float) -> None:
    pts = migrate.paper_points(client, "c_v1__built", paper)
    client.set_payload("c_v1__built", payload={"design": design, "score": score, "secondhand": False},
                       points=[p.id for p in pts])


def test_payload_sync_copies_only_the_named_papers_and_leaves_vectors_alone(hybrid_source):
    target = QdrantClient(location=":memory:")
    migrate.migrate(hybrid_source, target, alias=ALIAS)
    relabel(hybrid_source, "p_2021", "meta_analysis", 0.83)
    relabel(hybrid_source, "p_2022", "rct", 0.7)  # changed locally but not named: must not reach the target
    pid = point_id("p_2021", 0)
    before = target.retrieve("c_v1__built", [pid], with_vectors=True)[0].vector
    report = migrate.sync_payloads(hybrid_source, target, ["p_2021"], alias=ALIAS)
    assert report == [{"paper": "p_2021", "points": 2, "design": ["meta_analysis"], "score": [0.83], "secondhand": 0}]
    assert target.retrieve("c_v1__built", [pid], with_vectors=True)[0].vector == before
    assert all("design" not in p.payload for p in migrate.paper_points(target, "c_v1__built", "p_2022"))


def test_payload_sync_writes_nothing_when_points_differ(hybrid_source):
    target = QdrantClient(location=":memory:")
    migrate.migrate(hybrid_source, target, alias=ALIAS)
    relabel(hybrid_source, "p_2021", "meta_analysis", 0.83)
    target.delete("c_v1__built", points_selector=models.PointIdsList(points=[point_id("p_2020", 0)]))
    with pytest.raises(StoreError, match="point counts differ"):
        migrate.sync_payloads(hybrid_source, target, ["p_2021"], alias=ALIAS)
    with pytest.raises(StoreError, match="no_such_2020 has 0 local points"):
        migrate.sync_payloads(hybrid_source, hybrid_source, ["no_such_2020"], alias=ALIAS)
    assert all("design" not in p.payload for p in migrate.paper_points(target, "c_v1__built", "p_2021"))


def test_payload_command_uses_qdrant_url_and_its_key_and_prints_each_paper(hybrid_source, monkeypatch, capsys):
    target = QdrantClient(location=":memory:")
    migrate.migrate(hybrid_source, target, alias=ALIAS)
    relabel(hybrid_source, "p_2021", "meta_analysis", 0.83)
    calls = []

    def fake_connect(path=None, url=None, api_key=None):
        calls.append((url, api_key))
        return hybrid_source if url == "" else target
    monkeypatch.setattr(migrate, "connect", fake_connect)
    monkeypatch.setattr(hybrid_source, "close", lambda: None)
    monkeypatch.setattr(config, "QDRANT_URL", "https://cluster.example:6333")
    monkeypatch.setattr(config, "QDRANT_API_KEY", "fake-key")
    monkeypatch.setattr(config, "COLLECTION", ALIAS)
    monkeypatch.setattr("sys.argv", ["migrate", "--payloads", "p_2021"])
    migrate.main()
    assert calls == [("", None), ("https://cluster.example:6333", "fake-key")]
    out = capsys.readouterr().out
    assert "'paper': 'p_2021'" in out and "'design': ['meta_analysis']" in out and "fake-key" not in out
