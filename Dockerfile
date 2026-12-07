# ScienceFit API. Builds natively (arm64 on Apple silicon) and for the host:
#   docker buildx build --platform linux/amd64 -t sciencefit-api:amd64 .
# Runtime dependencies only (requirements.txt); dev tools are in requirements-dev.txt.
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

# The host sets PORT (Railway does); 8000 when it doesn't. `sh -c` expands it; exec keeps uvicorn as PID 1, so it
# gets the stop signal and its exit code reaches the host (a failed startup load exits 1: restart on failure).
EXPOSE 8000
# The API loads its models at startup: /health is 503 "loading" until then. Measured start → 200: 7 s native arm64,
# 31 s amd64 emulated on a Mac; 60 s leaves room on a slower host CPU.
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request as u; u.urlopen('http://127.0.0.1:' + (os.getenv('PORT') or '8000') + '/health', timeout=4)"]
CMD ["sh", "-c", "exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
