"""Copy the local Qdrant index (data/qdrant/) into a Qdrant server: every point with its vectors (named dense + BM25
sparse, or one unnamed dense vector in an older collection) and payload, the same collection config and the
COLLECTION alias. No re-embedding.

    python -m src.migrate --to http://localhost:6333      # the docker compose Qdrant
    python -m src.migrate --payloads a_2020,b_2021        # only those papers' payloads (labels, scores) to QDRANT_URL

Stop the API first: local mode is one process at a time. data/qdrant/ is only read. Safe to re-run: points are
upserted under their own IDs, points the source no longer has are deleted, and the alias is re-pointed.

The check afterwards: equal point counts, and for a sample of IDs equal payloads and equal vectors. A server
normalises cosine vectors on insert, while local mode keeps them as written, so vectors are compared after
normalising both (max abs difference). Sparse (BM25) vectors are stored as written: they must match exactly.
"""
import argparse
import random

import numpy as np

from . import config
from .store import StoreError, connect, guarded

BATCH = 256
SAMPLE = 50
TOLERANCE = 1e-5


@guarded("resolving the alias")
def resolve(client, name: str) -> str:
    """The collection behind `name` if it's an alias, else `name` itself."""
    target = next((a.collection_name for a in client.get_aliases().aliases if a.alias_name == name), None)
    if target is None and not client.collection_exists(name):
        raise StoreError(f"Qdrant: no collection or alias named {name} in the source")
    return target or name


class VectorConfig:
    """A collection's vector setup: dense (one unnamed VectorParams, or name -> VectorParams) and sparse
    (name -> SparseVectorParams, or none)."""

    def __init__(self, params):
        self.dense, self.sparse = params.vectors, params.sparse_vectors or {}

    def describe(self) -> str:
        dense = self.dense if isinstance(self.dense, dict) else {"": self.dense}
        parts = [f"{name or 'unnamed'} {v.size}/{v.distance}" for name, v in sorted(dense.items())]
        parts += [f"{name} sparse/{v.modifier}" for name, v in sorted(self.sparse.items())]
        return ", ".join(parts)

    def create_args(self) -> dict:
        from qdrant_client import models
        if isinstance(self.dense, dict):
            dense = {n: models.VectorParams(size=v.size, distance=v.distance) for n, v in self.dense.items()}
        else:
            dense = models.VectorParams(size=self.dense.size, distance=self.dense.distance)
        sparse = {n: models.SparseVectorParams(modifier=v.modifier) for n, v in self.sparse.items()}
        return {"vectors_config": dense, **({"sparse_vectors_config": sparse} if sparse else {})}


def ensure_collection(src, dst, collection: str) -> None:
    """Create `collection` in `dst` with the source's vector config, or check an existing one matches."""
    from qdrant_client import models
    want = VectorConfig(src.get_collection(collection).config.params)
    if dst.collection_exists(collection):
        have = VectorConfig(dst.get_collection(collection).config.params)
        if have.describe() != want.describe():
            raise StoreError(f"Qdrant: {collection} exists in the target with a different vector config "
                             f"({have.describe()} vs {want.describe()}); delete it first")
        return
    dst.create_collection(collection, **want.create_args())
    for field, kind in (("paper", models.PayloadSchemaType.KEYWORD),
                        ("chunk_index", models.PayloadSchemaType.INTEGER)):  # as VectorStore.create on a server
        dst.create_payload_index(collection, field, field_schema=kind)


@guarded("copying the collection")
def copy_collection(src, dst, collection: str, batch: int = BATCH) -> dict:
    """Create `collection` in `dst` with the source's vector config (if missing), upsert every point, delete points
    the source doesn't have. Returns counts."""
    from qdrant_client import models
    ensure_collection(src, dst, collection)
    ids, offset = set(), None
    while True:
        points, offset = src.scroll(collection, limit=batch, offset=offset, with_vectors=True, with_payload=True)
        if points:
            dst.upsert(collection, wait=True, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                                                      for p in points])
            ids.update(str(p.id) for p in points)
        if offset is None:
            break

    stale, offset = [], None
    while True:
        points, offset = dst.scroll(collection, limit=1024, offset=offset, with_vectors=False, with_payload=False)
        stale += [p.id for p in points if str(p.id) not in ids]
        if offset is None:
            break
    if stale:
        dst.delete(collection, points_selector=models.PointIdsList(points=stale), wait=True)
    return {"copied": len(ids), "deleted_stale": len(stale)}


@guarded("setting the alias")
def set_alias(client, alias: str, collection: str) -> None:
    from qdrant_client import models
    ops = []
    if any(a.alias_name == alias for a in client.get_aliases().aliases):
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    ops.append(models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=collection,
                                                                           alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=ops)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n else v


def _named(vector) -> dict:
    """A point's vectors as name -> vector ("" for an unnamed dense vector)."""
    return vector if isinstance(vector, dict) else {"": vector}


def _sparse_items(v) -> dict:
    return dict(zip(v.indices, v.values))


def vector_diff(a, b) -> float:
    """Largest difference between two points' vectors: dense compared after normalising, sparse term by term. A
    missing or extra vector name counts as infinite."""
    a, b = _named(a), _named(b)
    if set(a) != set(b):
        return float("inf")
    worst = 0.0
    for name, va in a.items():
        vb = b[name]
        if hasattr(va, "indices"):
            ta, tb = _sparse_items(va), _sparse_items(vb)
            if set(ta) != set(tb):
                return float("inf")
            worst = max([worst, *(abs(ta[i] - tb[i]) for i in ta)])
        else:
            worst = max(worst, float(np.max(np.abs(_unit(va) - _unit(vb)))))
    return worst


@guarded("verifying the copy")
def verify(src, dst, collection: str, alias: str, sample: int = SAMPLE, seed: int = 0) -> dict:
    """Counts, alias, and a random sample of points: payload equal, normalised vectors within TOLERANCE."""
    n_src, n_dst = src.count(collection, exact=True).count, dst.count(collection, exact=True).count
    alias_ok = any(a.alias_name == alias and a.collection_name == collection for a in dst.get_aliases().aliases)
    ids, offset = [], None
    while True:
        points, offset = src.scroll(collection, limit=1024, offset=offset, with_vectors=False, with_payload=False)
        ids += [p.id for p in points]
        if offset is None:
            break
    picked = random.Random(seed).sample(ids, min(sample, len(ids)))
    a = {str(p.id): p for p in src.retrieve(collection, picked, with_vectors=True, with_payload=True)}
    b = {str(p.id): p for p in dst.retrieve(collection, picked, with_vectors=True, with_payload=True)}
    payload_diff = [i for i in a if i not in b or a[i].payload != b[i].payload]
    max_diff = max((vector_diff(a[i].vector, b[i].vector) for i in a if i in b), default=0.0)
    ok = n_src == n_dst and alias_ok and not payload_diff and len(b) == len(a) and max_diff <= TOLERANCE
    return {"ok": ok, "source_points": n_src, "target_points": n_dst, "alias": alias_ok, "sampled": len(a),
            "payload_mismatches": len(payload_diff), "max_vector_diff": max_diff}


def migrate(src, dst, alias: str = config.COLLECTION, sample: int = SAMPLE) -> dict:
    collection = resolve(src, alias)
    counts = copy_collection(src, dst, collection)
    if collection != alias:
        set_alias(dst, alias, collection)
    return {"collection": collection, **counts, **verify(src, dst, collection, alias, sample)}


def paper_points(client, collection: str, paper_id: str) -> list:
    from qdrant_client import models
    only = models.Filter(must=[models.FieldCondition(key="paper", match=models.MatchValue(value=paper_id))])
    points, offset = [], None
    while True:
        batch, offset = client.scroll(collection, scroll_filter=only, limit=512, offset=offset, with_payload=True)
        points += batch
        if offset is None:
            return points


def check_same_points(src, dst, collections: tuple[str, str], papers: list[str]) -> dict[str, list]:
    """Each paper's local points, after checking the target holds exactly the same point ids (and the same total)."""
    n_src, n_dst = (c.count(name, exact=True).count for c, name in zip((src, dst), collections))
    if n_src != n_dst:
        raise StoreError(f"Qdrant: point counts differ ({n_src} local vs {n_dst} target); nothing written")
    found = {}
    for pid in papers:
        local = paper_points(src, collections[0], pid)
        target = {str(p.id) for p in paper_points(dst, collections[1], pid)}
        if not local or {str(p.id) for p in local} != target:
            raise StoreError(f"Qdrant: {pid} has {len(local)} local points and {len(target)} in the target, or "
                             "different ids; nothing written")
        found[pid] = local
    return found


@guarded("syncing payloads")
def sync_payloads(src, dst, papers: list[str], alias: str = config.COLLECTION) -> list[dict]:
    """Copy the payloads of `papers` from the local index to the target: vectors untouched, all-or-nothing checks
    first (same total, same point ids per paper), then a read-back that every payload matches. Returns per paper:
    points, design, score, secondhand count, as the target now holds them."""
    collections = (resolve(src, alias), resolve(dst, alias))
    found = check_same_points(src, dst, collections, papers)
    report = []
    for pid, local in found.items():
        for p in local:
            dst.overwrite_payload(collections[1], payload=p.payload, points=[p.id], wait=True)
        after = {str(p.id): p.payload for p in paper_points(dst, collections[1], pid)}
        if any(after.get(str(p.id)) != p.payload for p in local):
            raise StoreError(f"Qdrant: {pid} payloads differ after the write")
        report.append({"paper": pid, "points": len(after), "design": sorted({v["design"] for v in after.values()}),
                       "score": sorted({v["score"] for v in after.values()}),
                       "secondhand": sum(bool(v.get("secondhand")) for v in after.values())})
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Copy the local Qdrant index into a Qdrant server (no re-embedding).")
    ap.add_argument("--to", default=config.QDRANT_URL,
                    help="target Qdrant URL (default: QDRANT_URL from .env), e.g. http://localhost:6333")
    ap.add_argument("--sample", type=int, default=SAMPLE, help="points compared after the copy")
    ap.add_argument("--payloads", help="comma-separated paper ids: copy only their payloads (no vectors, no copy)")
    args = ap.parse_args()
    if not args.to:
        ap.error("give --to (e.g. http://localhost:6333) or set QDRANT_URL")
    key = config.QDRANT_API_KEY if args.to == config.QDRANT_URL else ""  # never send the .env key to another server
    src = connect(config.QDRANT_DIR, url="")
    try:
        dst = connect(url=args.to, api_key=key)
        if args.payloads:
            papers = [p.strip() for p in args.payloads.split(",") if p.strip()]
            for row in sync_payloads(src, dst, papers, config.COLLECTION):
                print(row)
            return
        report = migrate(src, dst, sample=args.sample)
    except StoreError as e:  # already redacted: no key, URL or local path
        raise SystemExit(str(e)) from None
    finally:
        src.close()
    for k, v in report.items():
        print(f"{k}: {v}")
    if not report["ok"]:
        raise SystemExit("migration check failed")


if __name__ == "__main__":
    main()
