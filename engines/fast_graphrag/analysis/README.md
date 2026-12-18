# Диагностика сохранённого индекса FastGraphRAG

## Визуализация графа эксперимента

`render_graph.py` читает `index/storage/graph_igraph_data.pklz` и строит SVG
с силовой укладкой Graphviz (`sfdp`). Размер узла зависит от числа соседей.
Подписи видны у самых связных узлов. Названия всех сущностей и описания
отношений доступны при наведении. Параллельные отношения между одной парой
узлов объединяются в одно ребро. Граф FastGraphRAG неориентированный.
`--labels` управляет числом подписей.

Для запуска нужны igraph (версия 0.11.9 из lock-файла FastGraphRAG) и
Graphviz. Используйте доверенный индекс, поскольку граф хранится в pickle.
Команды выполняются из корня репозитория. uv подготавливает окружение
с igraph для скрипта.

```bash
sudo apt-get install graphviz
uv run --no-project --with igraph==0.11.9 python engines/fast_graphrag/analysis/render_graph.py \
  --index-dir generated/bl_medium/fast_graphrag/index
```

Результат по умолчанию сохраняется в `graph.svg` рядом с `index/`.
Другой путь можно задать через `--output`.
