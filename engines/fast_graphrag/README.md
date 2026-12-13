# FastGraphRAG

FastGraphRAG требует отдельного окружения: его пины openai/tiktoken конфликтуют
с RAGU и HippoRAG. Не объединяйте `.[fast-graphrag]` с `.[all]`.

```bash
uv venv .venv-fast-graphrag
uv pip install --python .venv-fast-graphrag/bin/python -e ".[fast-graphrag]"

.venv-fast-graphrag/bin/python engines/fast_graphrag/fast_graphrag_run.py \
  --dataset-path datasets/bl_tiny \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model Qwen2.5-14B-Instruct \
  --embed-model gte-multilingual-base \
  --embedding-dim 768
```

Для сборки `hnswlib` на Ubuntu/Debian могут понадобиться
`python3-dev build-essential`.

Кластерный запуск через общий оркестратор:

```bash
sbatch --export=ALL,RAG_ENGINE=fast_graphrag,DATASET_NAME=bl_tiny \
  natural_rag_evals/cluster/run_universal.sh
```

Перед длинным GPU-прогоном оцените стоимость и выполните smoke. См.
[общую кластерную инструкцию](../../natural_rag_evals/cluster/README.md).
