# syntax=docker/dockerfile:1
FROM python:3.12.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.9,source=/uv,target=/usr/local/bin/uv \
    uv sync --locked --no-dev --no-cache \
    && .venv/bin/python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
COPY serve.py ./
COPY components/ ./components/
COPY --from=rest_api_rag /__init__.py /arguments.py /index_manifest.py /protocol.py /routing.py /server.py ./natural_rag/rest_api_rag/
COPY --from=agent_sandbox /__init__.py /agent.py /arguments.py /tools.py ./natural_rag/agent_sandbox/
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--index-dir", "/index"]
