# LightRAG

```bash
uv pip install -e ".[lightrag]"

python engines/lightrag/lightrag_run.py \
  --dataset-path datasets/bl_tiny \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --llm-model openai/gpt-4o-mini \
  --embed-model emb-openai/text-embedding-3-small \
  --embedding-dim 1536 \
  --query-mode naive
```

`--query-mode`: `naive`, `local`, `global`, `hybrid`, `mix`.
`--index-model` отделяет графы разных builder models. `--short-answers`
заменяет `rag_response`/`naive_rag_response` терсными шаблонами без секции
`### References`. `--no-llm-cache` заставляет заново генерировать ответы, если
в перенесённом индексе оказался старый response cache.

## Проверка перенесённого индекса

```bash
python engines/lightrag/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/lightrag_bl_tiny \
  --make-dirs

# Полный probe требует живой embedder и LLM
python engines/lightrag/check_index_ready.py \
  --dataset-path datasets/bl_tiny \
  --output-dir generated/lightrag_bl_tiny \
  --probe
```

Offline-проверка ищет `graph_chunk_entity_relation.graphml`, `vdb_*.json`,
`kv_store_*.json` и показывает сохранённую размерность эмбеддинга.

## Кластер

- `cluster/graphbench_lightrag.sh` — пресет GraphRAG-Bench.
- Общий `natural_rag_evals/cluster/run_universal.sh` поддерживает LightRAG:

```bash
sbatch --export=ALL,RAG_ENGINE=lightrag,DATASET_NAME=bl_tiny \
  natural_rag_evals/cluster/run_universal.sh
```

Перед длинным GPU-прогоном оцените стоимость и выполните smoke. Общие
кластерные правила — в [natural_rag_evals/cluster/README.md](../../natural_rag_evals/cluster/README.md).
