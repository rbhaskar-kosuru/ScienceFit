"""Copy the local Qdrant index (data/qdrant/) into a Qdrant server: every point with its vector and payload, the
same collection config and the COLLECTION alias. No re-embedding.

    python -m src.migrate --to http://localhost:6333      # the docker compose Qdrant

Stop the API first: local mode is one process at a time. data/qdrant/ is only read. Safe to re-run: points are
upserted under their own IDs, points the source no longer has are deleted, and the alias is re-pointed.

The check afterwards: equal point counts, and for a sample of IDs equal payloads and equal vectors. A server
normalises cosine vectors on insert, while local mode keeps them as written, so vectors are compared after
normalising both (max abs difference).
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


@guarded("copying the collection")
def copy_collection(src, dst, collection: str, batch: int = BATCH) -> dict:
    """Create `collection` in `dst` with the source's vector config (if missing), upsert every point, delete points
    the source doesn't have. Returns counts."""
    from qdrant_client import models
    vectors = src.get_collection(collection).config.params.vectors
    if dst.collection_exists(collection):
        have = dst.get_collection(collection).config.params.vectors
        if (have.size, have.distance) != (vectors.size, vectors.distance):
            raise StoreError(f"Qdrant: {collection} exists in the target with a different vector config "
                             f"({have.size}/{have.distance} vs {vectors.size}/{vectors.distance}); delete it first")
    else:
        dst.create_collection(collection, vectors_config=models.VectorParams(size=vectors.size,
                                                                             distance=vectors.distance))
        for field, kind in (("paper", models.PayloadSchemaType.KEYWORD),
                            ("chunk_index", models.PayloadSchemaType.INTEGER)):  # as VectorStore.create on a server
            dst.create_payload_index(collection, field, field_schema=kind)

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
    max_diff = max((float(np.max(np.abs(_unit(a[i].vector) - _unit(b[i].vector)))) for i in a if i in b), default=0.0)
    ok = n_src == n_dst and alias_ok and not payload_diff and len(b) == len(a) and max_diff <= TOLERANCE
    return {"ok": ok, "source_points": n_src, "target_points": n_dst, "alias": alias_ok, "sampled": len(a),
            "payload_mismatches": len(payload_diff), "max_vector_diff": max_diff}


def migrate(src, dst, alias: str = config.COLLECTION, sample: int = SAMPLE) -> dict:
    collection = resolve(src, alias)
    counts = copy_collection(src, dst, collection)
    if collection != alias:
        set_alias(dst, alias, collection)
    return {"collection": collection, **counts, **verify(src, dst, collection, alias, sample)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Copy the local Qdrant index into a Qdrant server (no re-embedding).")
    ap.add_argument("--to", default=config.QDRANT_URL,
                    help="target Qdrant URL (default: QDRANT_URL from .env), e.g. http://localhost:6333")
    ap.add_argument("--sample", type=int, default=SAMPLE, help="points compared after the copy")
    args = ap.parse_args()
    if not args.to:
        ap.error("give --to (e.g. http://localhost:6333) or set QDRANT_URL")
    key = config.QDRANT_API_KEY if args.to == config.QDRANT_URL else ""  # never send the .env key to another server
    src = connect(config.QDRANT_DIR, url="")
    try:
        dst = connect(url=args.to, api_key=key)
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
