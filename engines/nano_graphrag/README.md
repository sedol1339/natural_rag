# NanoGraphRAG

```bash
uv pip install -e ".[nano-graphrag]"

python engines/nano_graphrag/nano_graphrag_run.py \
  --dataset-path datasets/bl_medium \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model openai/gpt-4o-mini \
  --embed-model emb-openai/text-embedding-3-small \
  --embedding-dim 1536
```

Адаптер `nano_graphrag_pipelines.py` и канонический раннер находятся в этом
каталоге. Датасеты, модели и smoke-limits задаются флагами, отдельные копии
раннера не нужны.

Общие аргументы и оценка: [natural_rag_evals/README.md](../../natural_rag_evals/README.md).
