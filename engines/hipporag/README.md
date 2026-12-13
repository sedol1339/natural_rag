# HippoRAG

HippoRAG требует отдельного окружения: его пины openai/tiktoken несовместимы с
RAGU и FastGraphRAG. Установка включает большой torch/transformers/vLLM stack и
требует значительного места на диске.

```bash
uv pip install -e ".[hipporag]"

python engines/hipporag/run_hippo.py \
  --dataset-path datasets/bl_tiny \
  --openai-base-url "$OPENAI_BASE_URL" \
  --openai-api-key "$OPENAI_API_KEY" \
  --builder-model-name gpt-4o-mini \
  --embedding-model-name text-embedding-3-small \
  --retrieval-top-k 200 \
  --qa-top-k 5
```

`--reason-first` в коротких ответах других движков повторяет формат HippoRAG 2:
короткий Thought перед финальным Answer.

Кластерный пресет GraphRAG-Bench:

```bash
sbatch engines/hipporag/cluster/graphbench_hipporag.sh
```

Перед длинным GPU-прогоном оцените стоимость и риск и выполните smoke на малом
срезе. Общие требования кластера — в
[Wikontic cluster guide](../wikontic/cluster/README.md#настройка-кластера).
