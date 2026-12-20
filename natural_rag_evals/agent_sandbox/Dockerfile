FROM python:3.12.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash ripgrep grep gawk jq findutils sed sqlite3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY worker.py tools.py ./natural_rag_evals/agent_sandbox/
ENTRYPOINT ["python", "-B", "-m", "natural_rag_evals.agent_sandbox.worker"]
