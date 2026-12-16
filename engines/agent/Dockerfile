FROM python:3.12.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends bash ripgrep grep gawk jq findutils sed \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY serve.py ./
COPY components/ ./components/
COPY --from=rest_api_rag /__init__.py /arguments.py /index_manifest.py /protocol.py /server.py ./natural_rag_evals/rest_api_rag/
ENTRYPOINT ["python", "/app/serve.py", "--index-dir", "/index"]
