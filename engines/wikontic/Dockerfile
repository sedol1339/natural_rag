# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.12.9 AS uv
FROM python:3.12.14-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_DOWNLOADS=never \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DOWNLOAD_TIMEOUT=60
WORKDIR /app
COPY engines/wikontic/pyproject.toml engines/wikontic/uv.lock ./
RUN uv sync --locked --no-dev --no-cache
RUN .venv/bin/hf download facebook/contriever \
    --revision 2bd46a25019aeea091fd42d1f0fd4801675cf699 --local-dir /opt/contriever \
    --include '*.json' '*.txt' '*.bin' && rm -rf /opt/contriever/.cache

FROM python:3.12.14-slim
ENV HF_MODEL_PATH=/opt/contriever \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --from=build /opt/contriever /opt/contriever
COPY natural_rag/__init__.py natural_rag/data.py natural_rag/dataset.py natural_rag/
COPY natural_rag_evals/__init__.py natural_rag_evals/endpoint_guard.py \
     natural_rag_evals/engine_timing.py natural_rag_evals/rag_pipeline.py natural_rag_evals/
COPY engines/wikontic/serve.py engines/wikontic/answers.py engines/wikontic/graph_health.py \
     engines/wikontic/wikontic_prefix.py engines/wikontic/wikontic_pipeline.py ./
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--host", "0.0.0.0", "--index-dir", "/index"]
