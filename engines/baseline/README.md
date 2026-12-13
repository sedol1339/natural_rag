# Baseline

Безграфовый tree-structured RAG. Канонический раннер:

```bash
python engines/baseline/baseline_run.py \
  --dataset-path datasets/bl_medium \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model mistralai/mistral-medium-3
```

Установка:

```bash
uv pip install -e ".[baseline]"
```

Baseline зависит от внешнего пакета `ragu.models.llm.LLM` и `diskcache`, но не
импортирует адаптер RAGU из соседнего каталога движков. Построение дерева,
vector index, routines и prompts находятся рядом с раннером.

Общие флаги, раскладка ответов и оценка описаны в
[natural_rag_evals/README.md](../../natural_rag_evals/README.md).
