# syntax=docker/dockerfile:1
FROM python:3.12.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash ripgrep grep gawk jq findutils sed \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.9,source=/uv,target=/usr/local/bin/uv \
    uv sync --locked --no-dev --no-cache \
    && .venv/bin/python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
COPY serve.py ./
COPY components/ ./components/
COPY --from=rest_api_rag /__init__.py /arguments.py /dense.py /index_manifest.py /passages.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
COPY --from=rest_api_rag /corpus_agent/ ./natural_rag_evals/rest_api_rag/corpus_agent/
RUN command -v cat && command -v sed && command -v tee && command -v python3
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--index-dir", "/index"]
