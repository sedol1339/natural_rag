# Changelog

## 2026-12-11

### Удалено

- Из `datasets/` удалены `2wikimultihopqa`, `bioasq`, `financebench`, `hotpotqa`, `hotpotqa_500` и `musique`.
- Из `RAGDataset` удалены загрузчики JSONL и 2WikiMultihopQA JSON: `load_jsonl_from_dir` и `load_2wikimultihopqa_json`.
- Удалён метод `RAGDataset.load_auto`.

### Изменено

- Загрузка датасетов выполняется через `RAGDataset.load_from_dir` в YAML-формате BL: `corpus_info.yaml`, `questions.yaml` и `docs/`.
- Все вызовы `load_auto` в раннерах, скриптах оценки и утилитах заменены на `load_from_dir`.
- README, справка по бенчмаркам и docstring приведены в соответствие с YAML-only загрузкой.
