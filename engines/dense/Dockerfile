# syntax=docker/dockerfile:1
FROM python:3.12.14-slim
ENV UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.9,source=/uv,target=/usr/local/bin/uv \
    uv sync --locked --no-dev --no-cache \
    && .venv/bin/python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
COPY serve.py ./
COPY components/ ./components/
COPY --from=agent_components /guide.py ./agent/components/
COPY --from=bm25_components /corpus.py ./bm25/components/
COPY --from=agent_sandbox /__init__.py /agent.py /tools.py ./natural_rag_evals/agent_sandbox/
COPY --from=rest_api_rag /__init__.py /arguments.py /bm25.py /dense.py /client.py /index_manifest.py /passages.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--host", "0.0.0.0", "--index-dir", "/index"]
