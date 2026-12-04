# ScienceFit API. Native build (arm64 on Apple silicon); amd64 comes with the deploy PR.
# Python matches CI (.github/workflows/tests.yml: 3.13), pinned to a patch release.
FROM python:3.13.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_DIR=/opt/models

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app /opt/models && chown app:app /app /opt/models
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# The FastEmbed models (embedder, reranker, BM25 stopwords/stemmer files) are downloaded at build time, so a container never downloads at start. Only config.py is
# copied first: code changes don't invalidate this 610 MB layer, but a model change in config.py does.
USER app
COPY --chown=app:app src/__init__.py src/config.py src/
RUN python -c "from src import config; \
from fastembed import SparseTextEmbedding, TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.MODEL_CACHE_DIR)); \
TextCrossEncoder(config.RERANK_MODEL, cache_dir=str(config.MODEL_CACHE_DIR)); \
SparseTextEmbedding(config.SPARSE_MODEL, cache_dir=str(config.MODEL_CACHE_DIR))"
# From here on, Hugging Face is never contacted: a missing model fails instead of downloading.
ENV HF_HUB_OFFLINE=1

COPY --chown=app:app src/ src/

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
