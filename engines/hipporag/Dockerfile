FROM ghcr.io/astral-sh/uv:0.12.9 AS uv
FROM python:3.12.14-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY components/prepare_online.py ./components/
RUN uv sync --locked --no-dev --no-cache \
    && .venv/bin/python components/prepare_online.py \
    && .venv/bin/python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'

FROM python:3.12.14-slim
ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache \
    HF_HOME=/tmp/huggingface
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --from=build /opt/tiktoken-cache /opt/tiktoken-cache
COPY serve.py ./
COPY components/hipporag_pipelines.py ./components/
COPY --from=rest_api_rag /__init__.py /arguments.py /client.py /index_manifest.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--host", "0.0.0.0", "--index-dir", "/index"]
