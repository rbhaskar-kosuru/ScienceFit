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
