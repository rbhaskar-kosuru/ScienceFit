"""Embedder: FastEmbed (ONNX, CPU, in-process) running nomic-embed-text-v1.5. nomic expects task prefixes, which
FastEmbed doesn't add: documents get config.DOC_PREFIX, queries config.QUERY_PREFIX. Changing the model or the
prefixes changes every vector: rebuild the index (`python -m src.ingest --rebuild`).

The model loads on the first call, not at import or construction, so the API starts fast and /health loads nothing.
"""
from . import config


class Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL, dim: int = config.EMBED_DIM,
                 cache_dir=config.MODEL_CACHE_DIR, batch_size: int = config.EMBED_BATCH):
        self.model_name, self.dim, self.cache_dir, self.batch_size = model_name, dim, cache_dir, batch_size
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding  # imports onnxruntime: kept out of module import
            self._model = TextEmbedding(self.model_name, cache_dir=str(self.cache_dir))
        return self._model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = [v.tolist() for v in self.model.embed(texts, batch_size=self.batch_size)]
        if any(len(v) != self.dim for v in vectors):
            raise ValueError(f"{self.model_name} returned vectors of the wrong size (expected {self.dim})")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([config.DOC_PREFIX + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([config.QUERY_PREFIX + text])[0]


class SparseEmbedder:
    """BM25 keyword vectors: FastEmbed's Qdrant/bm25 (lowercase, drop English stopwords, Snowball stem, hash each
    term). Documents get BM25 term-frequency weights; query terms weigh 1 each; Qdrant multiplies in the IDF at search
    time (the collection's sparse vector has Modifier.IDF). No task prefixes. Loads on first use."""

    def __init__(self, model_name: str = config.SPARSE_MODEL, cache_dir=config.MODEL_CACHE_DIR):
        self.model_name, self.cache_dir = model_name, cache_dir
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding
            self._model = SparseTextEmbedding(self.model_name, cache_dir=str(self.cache_dir))
        return self._model

    def embed_documents(self, texts: list[str]) -> list:
        return [_sparse(e) for e in self.model.embed(texts)] if texts else []

    def embed_query(self, text: str):
        return _sparse(next(iter(self.model.query_embed(text))))


def _sparse(embedding):
    """FastEmbed's SparseEmbedding -> a Qdrant SparseVector (plain ints and floats)."""
    from qdrant_client import models
    return models.SparseVector(indices=[int(i) for i in embedding.indices],
                               values=[float(v) for v in embedding.values])
