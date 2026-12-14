# syntax=docker/dockerfile:1
FROM python:3.12.14-slim
ENV UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/huggingface \
    HF_HUB_DISABLE_XET=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.9,source=/uv,target=/usr/local/bin/uv \
    uv sync --locked --no-dev --no-cache
COPY vector_index.py ./
RUN .venv/bin/python -c 'from vector_index import VectorIndex; VectorIndex()'
ENV HF_HUB_OFFLINE=1
COPY answer.py build.py entry_models.py model_client.py prompts.py routines.py serve.py tree.py utils.py ./
COPY --from=rest_api_rag /__init__.py /client.py /server.py ./natural_rag_evals/rest_api_rag/
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--host", "0.0.0.0", "--index-dir", "/index"]
