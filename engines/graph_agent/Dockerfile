FROM ghcr.io/astral-sh/uv:0.12.9 AS uv
FROM python:3.13.15-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY serve.py ./
COPY --from=rest_api_rag /__init__.py /arguments.py /index_manifest.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
COPY --from=agent_sandbox /__init__.py /agent.py /tools.py ./natural_rag_evals/agent_sandbox/
COPY --from=graph_agent_tools /__init__.py ./natural_rag_evals/graph_agent_tools/__init__.py
ENTRYPOINT ["/app/.venv/bin/python", "/app/serve.py", "--index-dir", "/index"]
