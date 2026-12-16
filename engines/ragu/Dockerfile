FROM ghcr.io/astral-sh/uv:0.12.9 AS uv
FROM python:3.12.14-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_DOWNLOADS=never \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache \
    && .venv/bin/python -c 'import tiktoken; tiktoken.encoding_for_model("gpt-4o"); tiktoken.get_encoding("cl100k_base")'

FROM python:3.12.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --from=build /opt/tiktoken-cache /opt/tiktoken-cache
COPY serve.py ./
COPY components/ ./components/
COPY --from=rest_api_rag /__init__.py /arguments.py /client.py /index_manifest.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--host", "0.0.0.0", "--index-dir", "/index"]
