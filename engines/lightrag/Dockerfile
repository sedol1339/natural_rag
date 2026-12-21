FROM ghcr.io/astral-sh/uv:0.12.9 AS uv
FROM python:3.13.15-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache \
    && .venv/bin/python -c 'import tiktoken; tiktoken.encoding_for_model("gpt-4o-mini")'
COPY serve.py ./
COPY components/ ./components/
COPY --from=rest_api_rag /__init__.py /arguments.py /client.py /corpus.py /bm25.py /dense.py /hybrid.py /sources.py /passages.py /index_manifest.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--host", "0.0.0.0", "--index-dir", "/index"]
