# syntax=docker/dockerfile:1
# Multi-stage build (uv's Docker guide): dependencies from uv.lock in a builder,
# the corpus and the index built at image-build time, a slim non-root runtime.
#   docker build -t findex .
#   docker run --rm -p 8000:8000 findex                       # http://localhost:8000
#   docker run --rm -p 8000:8000 -e INDEX_PATH=/data/my.bin -v "$PWD:/data" findex

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# 1. dependencies only: this layer is cached until uv.lock changes
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-install-project --no-dev

# 2. the project itself
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-editable

# 3. corpus + index (cached until the code above changes)
ARG INDEX_FLAGS=""
COPY scripts/fetch_corpus.py ./scripts/
RUN .venv/bin/python scripts/fetch_corpus.py --out /app/data \
 && .venv/bin/findex index /app/data --out /app/index.bin --workers 2 ${INDEX_FLAGS}

# 4. embeddings for semantic/hybrid search (downloads all-MiniLM-L6-v2 once, ~90 MB; SEMANTIC=0 to skip)
ARG SEMANTIC=1
RUN mkdir -p /app/models && if [ "$SEMANTIC" = "1" ]; then \
      .venv/bin/findex embed /app/index.bin --cache-dir /app/models; fi

FROM python:3.13-slim-bookworm AS runtime
RUN useradd --create-home --uid 10001 findex
WORKDIR /app
COPY --from=builder --chown=findex:findex /app/.venv /app/.venv
COPY --from=builder --chown=findex:findex /app/data /app/data
COPY --from=builder --chown=findex:findex /app/index.bin* /app/
COPY --from=builder --chown=findex:findex /app/models /app/models
ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_CACHE=/app/models \
    PYTHONUNBUFFERED=1 \
    INDEX_PATH=/app/index.bin \
    HOST=0.0.0.0 \
    PORT=8000 \
    LOG_LEVEL=info
USER findex
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
# shell form so $PORT (set by Render/Railway/Fly) is expanded; exec makes findex PID 1 for clean SIGTERM
CMD ["sh", "-c", "exec findex serve --host 0.0.0.0 --port ${PORT}"]
