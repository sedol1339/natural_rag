# Диагностика сохранённого индекса HippoRAG

## Визуализация графа эксперимента

`render_graph.py` читает `graph.pickle` из подкаталога `index/storage/`
и строит SVG с силовой укладкой Graphviz (`sfdp`). Размер узла зависит от
числа соседей, `--labels` управляет числом подписей. В граф входят сущности
и узлы документов с префиксом `[chunk]` и заголовком или началом текста.
Подписи узлов и веса рёбер доступны при наведении. Параллельные рёбра
объединяются, веса перечисляются в подсказке. Граф HippoRAG неориентированный.
Оформление SVG общее с RAGU и FastGraphRAG.

Для запуска нужны igraph и Graphviz. Используйте доверенный индекс,
поскольку граф хранится в pickle. Команды выполняются из корня репозитория.

```bash
sudo apt-get install graphviz
uv run --no-project --with igraph==0.11.9 python engines/hipporag/analysis/render_graph.py \
  --index-dir generated/bl_medium/hipporag/index
```

Результат по умолчанию сохраняется в `graph.svg` рядом с `index/`.
Другой путь можно задать через `--output`.
