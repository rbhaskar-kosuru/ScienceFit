"""Vector store: Qdrant, cosine. Local mode (on disk in config.QDRANT_DIR) unless config.QDRANT_URL is set (a Qdrant
server or Qdrant Cloud, with QDRANT_API_KEY sent in a header).

Each chunk is one point with two named vectors: config.DENSE_VECTOR (nomic, cosine) and config.SPARSE_VECTOR (BM25,
IDF applied by Qdrant). query() searches by config.SEARCH_MODE: dense, bm25, or hybrid (both, fused with RRF).
Collections built before BM25 have one unnamed dense vector: they still answer dense searches.
Point IDs are deterministic (paper_id + chunk index), so re-adding a paper overwrites its points in place. The payload is the chunk metadata (paper, chunk_index, section, secondhand, text_source, the
manifest fields), the raw chunk text, and two hashes ingest uses to skip unchanged papers: `fingerprint` (what the
vectors depend on) and `meta_hash` (the rest of the payload).

Local mode allows one process at a time: stop the API before ingesting, or run Qdrant in Docker.
Errors name the service and what failed; they never carry the API key (src/redact.py) or the request headers.
"""
import re
import uuid
from functools import wraps
from pathlib import Path
from urllib.parse import urlsplit

from . import config, logs
from .ingest import contextual_header, is_secondhand
from .redact import redact

log = logs.get("store")

POINT_NAMESPACE = uuid.UUID("5f0c6a52-3c1e-4a8e-9d0b-2a7e1c9b6f41")  # fixed: the same chunk always gets the same ID
INTERNAL = ("fingerprint", "meta_hash")  # payload fields for ingest only; not returned with hits
URL = re.compile(r"\b(?:https?|grpc)://\S+")
LOCKED_HINT = "stop the API (or any other process using the store) before ingesting, or run Qdrant in Docker"
PLAIN_HTTP_OK = {"localhost", "127.0.0.1"}  # a key may go over plain http only to this machine


class StoreError(RuntimeError):
    pass


def point_id(paper_id: str, index: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{paper_id}::{index}"))


def _fail(what: str, e: Exception) -> StoreError:
    """Service, operation and error type. A Qdrant server's reply: + HTTP status (or "timeout") only, never its
    body. Local mode: + the message without keys, URLs or local paths (no provider is involved)."""
    hint = f"; {LOCKED_HINT}" if "already accessed" in str(e) else ""
    detail = server_detail(e) if config.QDRANT_URL else local_detail(e)
    return StoreError(f"Qdrant: {what} failed ({type(e).__name__}{detail}){hint}")


def server_detail(e: Exception) -> str:
    status = getattr(e, "status_code", None)
    if status is not None:
        return f": HTTP {status}"
    return ": timeout" if "timeout" in type(e).__name__.lower() else ""


def local_detail(e: Exception) -> str:
    detail = URL.sub("<url>", redact(e, config.QDRANT_API_KEY))
    return ": " + detail.replace(str(config.QDRANT_DIR), "<QDRANT_DIR>")[:300]


def guarded(what: str):
    """Re-raise any client error as a StoreError with the key redacted and the original chain dropped (the chain
    could hold the request)."""
    def wrap(fn):
        @wraps(fn)
        def inner(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except StoreError:
                raise
            except Exception as e:
                raise _fail(what, e) from None
        return inner
    return wrap


def check_transport(url: str, api_key: str) -> None:
    """Refuse to send a key over plain http (anyone on the path could read it), except to localhost. The message
    names neither the URL nor the key."""
    parts = urlsplit(url)
    if api_key and parts.scheme.lower() != "https" and (parts.hostname or "") not in PLAIN_HTTP_OK:
        raise StoreError("Qdrant: refusing to send QDRANT_API_KEY over plain http; use an https:// URL "
                         "(http with a key is allowed only for localhost / 127.0.0.1)")


def no_idle_connections():
    """httpx pool limits with no keep-alive: each request closes its connection when done. A pooled idle
    connection to Qdrant Cloud stays open after an answer (httpx drops expired ones only on the next request), and
    its TCP traffic counts as outbound activity, which kept the Railway service awake for hours. Costs one TLS
    handshake per Qdrant call."""
    import httpx
    return httpx.Limits(max_keepalive_connections=0)


@guarded("opening the store")
def connect(path: Path | str = config.QDRANT_DIR, url: str | None = None, api_key: str | None = None):
    """A QdrantClient: `url` (default config.QDRANT_URL) for a server, else local mode at `path`
    (":memory:" for tests). REST only (prefer_grpc=False): gRPC keepalive pings would stop Railway sleeping."""
    from qdrant_client import QdrantClient
    url = config.QDRANT_URL if url is None else url
    api_key = config.QDRANT_API_KEY if api_key is None else api_key
    if url:
        check_transport(url, api_key)
        return QdrantClient(url=url, api_key=api_key or None, timeout=30, prefer_grpc=False,
                            limits=no_idle_connections())
    if str(path) == ":memory:":
        return QdrantClient(location=":memory:")
    Path(path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


class VectorStore:
    """`name` is the collection or alias searched and written (config.COLLECTION is an alias, see ingest)."""

    def __init__(self, name: str = config.COLLECTION, client=None, embedder=None, path: Path | str = config.QDRANT_DIR,
                 sparse=None):
        self.client = client if client is not None else connect(path)
        self.name = name
        if embedder is None:
            from .embed import Embedder  # the model loads on first use
            embedder = Embedder()
        if sparse is None:
            from .embed import SparseEmbedder
            sparse = SparseEmbedder()
        self.embedder, self.sparse = embedder, sparse

    # --- collections ---

    @guarded("checking the collection")
    def exists(self, name: str | None = None) -> bool:
        return self.client.collection_exists(name or self.name)

    @guarded("creating the collection")
    def create(self, name: str) -> None:
        from qdrant_client import models
        self.client.create_collection(
            name,
            vectors_config={config.DENSE_VECTOR: models.VectorParams(size=self.embedder.dim,
                                                                     distance=models.Distance.COSINE)},
            sparse_vectors_config={config.SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)})
        if config.QDRANT_URL:  # local mode has no payload indexes (it scans); a server uses them for filters
            for field, kind in (("paper", models.PayloadSchemaType.KEYWORD),
                                ("chunk_index", models.PayloadSchemaType.INTEGER)):
                self.client.create_payload_index(name, field, field_schema=kind)

    @guarded("reading the collection config")
    def has_sparse(self, name: str | None = None) -> bool:
        """True if the collection (or alias) stores named dense + BM25 vectors; False for an older dense-only one."""
        sparse = self.client.get_collection(name or self.name).config.params.sparse_vectors or {}
        return config.SPARSE_VECTOR in sparse

    @guarded("deleting a collection")
    def drop(self, name: str) -> None:
        if self.client.collection_exists(name):
            self.client.delete_collection(name)

    @guarded("reading the aliases")
    def target(self, alias: str | None = None) -> str | None:
        """The collection an alias points to, or None."""
        alias = alias or self.name
        return next((a.collection_name for a in self.client.get_aliases().aliases if a.alias_name == alias), None)

    @guarded("switching the alias")
    def point_alias(self, alias: str, collection: str) -> None:
        """Point `alias` at `collection` in one operation: searches see the old index or the new one, never none."""
        from qdrant_client import models
        ops = []
        if self.target(alias):
            ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
        ops.append(models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=collection,
                                                                               alias_name=alias)))
        self.client.update_collection_aliases(change_aliases_operations=ops)

    # --- points ---

    def add(self, paper_id: str, chunks: list[str], meta: dict, sections: list[str] | None = None,
            fingerprint: str = "", meta_hash: str = "") -> None:
        """Embed and write a paper's chunks. Re-adding a paper replaces its old chunks: points are overwritten in
        place, then any left over from a longer earlier version are deleted, so the paper is never missing."""
        if not chunks:
            self.delete_paper(paper_id)
            return
        sections = sections or ["unknown"] * len(chunks)
        texts = [contextual_header(meta.get("title"), sec) + c for c, sec in zip(chunks, sections)]
        vectors = [{config.DENSE_VECTOR: d, config.SPARSE_VECTOR: s}
                   for d, s in zip(self.embedder.embed_documents(texts), self.sparse.embed_documents(texts))]
        payloads = chunk_payloads(paper_id, chunks, meta, sections, fingerprint, meta_hash)
        self._upsert(paper_id, vectors, payloads)

    @guarded("writing points")
    def _upsert(self, paper_id: str, vectors: list[dict], payloads: list[dict]) -> None:
        from qdrant_client import models
        points = [models.PointStruct(id=point_id(paper_id, p["chunk_index"]), vector=v, payload=p)
                  for v, p in zip(vectors, payloads)]
        for i in range(0, len(points), 256):
            self.client.upsert(self.name, points=points[i:i + 256])
        self._delete(paper_id, from_index=len(points))

    @guarded("updating payloads")
    def set_payloads(self, paper_id: str, payloads: list[dict]) -> None:
        """Replace the payloads of a paper's points (vectors untouched): metadata changed, text didn't."""
        for p in payloads:
            self.client.overwrite_payload(self.name, payload=p, points=[point_id(paper_id, p["chunk_index"])])

    def delete_paper(self, paper_id: str) -> None:
        self._delete(paper_id)

    @guarded("deleting points")
    def _delete(self, paper_id: str, from_index: int = 0) -> None:
        from qdrant_client import models
        must = [models.FieldCondition(key="paper", match=models.MatchValue(value=paper_id))]
        if from_index:
            must.append(models.FieldCondition(key="chunk_index", range=models.Range(gte=from_index)))
        self.client.delete(self.name, points_selector=models.FilterSelector(filter=models.Filter(must=must)))

    @guarded("listing papers")
    def papers(self) -> dict[str, dict]:
        """paper_id -> {"fingerprint", "meta_hash", "chunks"} for every paper in the collection."""
        out, offset = {}, None
        while True:
            points, offset = self.client.scroll(self.name, limit=1024, offset=offset, with_vectors=False,
                                                with_payload=["paper", "fingerprint", "meta_hash"])
            for p in points:
                entry = out.setdefault(p.payload["paper"], {"fingerprint": p.payload.get("fingerprint", ""),
                                                            "meta_hash": p.payload.get("meta_hash", ""), "chunks": 0})
                entry["chunks"] += 1
                if (entry["fingerprint"], entry["meta_hash"]) != (p.payload.get("fingerprint", ""),
                                                                  p.payload.get("meta_hash", "")):
                    entry["fingerprint"] = entry["meta_hash"] = ""  # mixed versions: treat as changed
            if offset is None:
                return out

    def query(self, question: str, k: int = config.CANDIDATE_K, mode: str = "dense") -> list[dict]:
        """Top k chunks for `mode`: "dense", "bm25" or "hybrid". Every hit has "search_score" (cosine similarity,
        BM25 score or RRF score); dense hits also "distance" (1 - cosine)."""
        if mode not in config.SEARCH_MODES:
            raise ValueError(f"unknown search mode {mode!r}; use one of {config.SEARCH_MODES}")
        if self.count() == 0:
            log.warning("search on an empty index: %s", self.name)
            return []
        named = self.has_sparse()
        if mode != "dense" and not named:
            raise StoreError(f"Qdrant: {self.name} has no BM25 vectors; rebuild it (python -m src.ingest --rebuild)")
        hits = self._search(self._request(question, k, mode, named))
        if mode == "dense":
            hits = [{"distance": 1 - h["search_score"], **h} for h in hits]
        log.debug("search: mode %s, k %d, %d hits", mode, k, len(hits))
        return hits

    def _request(self, question: str, k: int, mode: str, named: bool) -> dict:
        """Keyword arguments for query_points. Hybrid: dense top HYBRID_PREFETCH + BM25 top HYBRID_PREFETCH, fused by
        reciprocal rank (RRF_K), top k kept."""
        from qdrant_client import models
        if mode == "dense":
            return {"query": self.embedder.embed_query(question), "using": config.DENSE_VECTOR if named else None,
                    "limit": k}
        if mode == "bm25":
            return {"query": self.sparse.embed_query(question), "using": config.SPARSE_VECTOR, "limit": k}
        prefetch = [models.Prefetch(query=self.embedder.embed_query(question), using=config.DENSE_VECTOR,
                                    limit=config.HYBRID_PREFETCH),
                    models.Prefetch(query=self.sparse.embed_query(question), using=config.SPARSE_VECTOR,
                                    limit=config.HYBRID_PREFETCH)]
        return {"prefetch": prefetch, "query": models.RrfQuery(rrf=models.Rrf(k=config.RRF_K)), "limit": k}

    @guarded("searching")
    def _search(self, request: dict) -> list[dict]:
        res = self.client.query_points(self.name, with_payload=True, **request).points
        return [{"search_score": p.score, **{f: v for f, v in p.payload.items() if f not in INTERNAL}} for p in res]

    @guarded("counting points")
    def count(self) -> int:
        if not self.client.collection_exists(self.name):
            return 0
        return self.client.count(self.name, exact=True).count

    def close(self) -> None:
        try:
            self.client.close()  # releases the local-mode lock
        except Exception:
            pass


SECONDHAND_DESIGNS = ("narrative_review", "scoping_review")  # no findings of their own: every chunk is second-hand


def chunk_payloads(paper_id: str, chunks: list[str], meta: dict, sections: list[str], fingerprint: str = "",
                   meta_hash: str = "") -> list[dict]:
    narrative = meta.get("design") in SECONDHAND_DESIGNS
    return [{**meta, "paper": paper_id, "chunk_index": i, "section": sec,
             "secondhand": narrative or is_secondhand(c, sec), "text": c,
             "fingerprint": fingerprint, "meta_hash": meta_hash}
            for i, (c, sec) in enumerate(zip(chunks, sections))]
