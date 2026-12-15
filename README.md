# Natural RAG

- [`natural_rag/`](natural_rag/) — код для работы с датасетами с рубриками.
- [`datasets/`](datasets/) — датасеты с документами, вопросами и рубриками для оценки ответов.
- [`engines/`](engines/) — RAG-движки с единым REST API.
- [`natural_rag_evals/`](natural_rag_evals/) — вспомогательный код для запуска движков и оценки их ответов по рубрикам.
- [`examples/`](examples/) — примеры прогонов.
- [`runs/`](runs/README.md) — запуск экспериментов с локальными моделями и Docker.
- [`tests/`](tests/) — тесты проекта.

Natural RAG сравнивает качество ответов RAG-движков на датасетах из общего
[реестра](natural_rag/benchmarks.py). Обёртки для GraphRAG-движков и
[древовидный](engines/baseline/README.md) и [векторный](engines/dense/README.md)
безграфовые бейзлайны предоставляют
один REST API для индексации документов и ответов на вопросы. LLM-судья
оценивает ответы по рубрикам датасета.
