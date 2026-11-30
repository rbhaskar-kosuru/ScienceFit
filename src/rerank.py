"""Cross-encoder reranker: reads question and chunk together, so it ranks relevance more sharply than vector
similarity. FastEmbed's TextCrossEncoder (ONNX, CPU) running ms-marco-MiniLM-L-6-v2; it returns the raw logit, the
same number the torch model gave. The model loads on the first score() call."""
from . import config


class Reranker:
    def __init__(self, model_name: str = config.RERANK_MODEL, cache_dir=config.MODEL_CACHE_DIR, model=None):
        self.model_name, self.cache_dir = model_name, cache_dir
        self._model = model  # tests pass a fake with rerank(query, documents)

    @property
    def model(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # imports onnxruntime
            self._model = TextCrossEncoder(self.model_name, cache_dir=str(self.cache_dir))
        return self._model

    def score(self, question: str, passages: list[str]) -> list[float]:
        """Raw cross-encoder logit per passage (about -11 to +11), in passage order. Callers take the sigmoid for a
        0-1 relevance."""
        if not passages:
            return []
        scores = [float(s) for s in self.model.rerank(question, passages)]
        if len(scores) != len(passages):
            raise ValueError(f"{self.model_name} returned {len(scores)} scores for {len(passages)} passages")
        return scores
