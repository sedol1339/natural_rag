# Hierarchical

Безграфовый tree-structured RAG.

## Запуск эксперимента

Конфиг [`hierarchical`](configs/hierarchical.sh) запускает локальную
`Qwen3.6-35B-A3B` через vLLM для построения дерева и генерации ответов.
Эмбеддинги рассчитывает `gte-multilingual-base` через vLLM (как в dense). Команды эксперимента находятся
в [`runs/all_experiments.sh`](../../runs/all_experiments.sh) (`RUN_HIERARCHICAL=1`).

## HTTP-сервер

Образ фиксирует Python 3.12 и CPU-окружение Linux x86_64. Модели доступны через OpenAI-совместимые API.
Задайте `OPENAI_BASE_URL` и `OPENAI_API_KEY` в `.env.hierarchical` для API
модели и выполните команды из корня
репозитория.

```bash
docker build --build-context rest_api_rag=./natural_rag_evals/rest_api_rag -t natural-rag-hierarchical engines/hierarchical
index="$PWD/generated/hierarchical-http/bl_tiny/index"
mkdir -p "$index"
docker run --rm --env-file .env.hierarchical -p 127.0.0.1:8080:8080 \
  -v "$index:/index" natural-rag-hierarchical
```

Сервер принимает `OPENAI_BASE_URL` и `OPENAI_API_KEY`, `LLM_MODEL` для
сборки дерева (по умолчанию `Qwen3.6-35B-A3B`),
`ANSWER_MODEL` для ответов (по умолчанию `Qwen3.6-35B-A3B`) и
`MAX_COMPLETION_TOKENS` для обоих вызовов (по умолчанию 16384).
Модель сборки должна поддерживать структурированные ответы по JSON Schema.
Для эмбеддингов задайте `EMBED_MODEL` (по умолчанию `gte-multilingual-base`),
`EMBED_BASE_URL` (по умолчанию `OPENAI_BASE_URL`) и `EMBED_API_KEY`
(при общем URL используется `OPENAI_API_KEY`).

Во втором терминале проверьте состояние индекса. После сборки ожидается
`state=ready`.

```bash
curl -fsS http://127.0.0.1:8080/v1/health
```

Затем запустите клиент.

```bash
data=(--dataset-path datasets/bl_tiny)
answers=generated/hierarchical-http/bl_tiny/answers
api=(--url http://127.0.0.1:8080)
python -m natural_rag_evals index "${data[@]}" "${api[@]}"
python -m natural_rag_evals infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --params '{"top_k":15}'
python -m natural_rag_evals evaluate "${data[@]}" --base-url https://api.openai.com/v1 \
  --answers-dir "$answers" --out generated/hierarchical-http/bl_tiny/evals
```

Для `POST /v1/index` передаётся пустой объект параметров. Необязательное
поле `agent_description` из запроса сохраняется в индексе и добавляется
в системный промпт при генерации ответа. `POST /v1/answer`
принимает целый положительный `top_k` (по умолчанию 15) и необязательный
`debug`. Клиент сохраняет контекст с записями дерева и скорами совпадений;
при `debug=true` те же записи, скоры и длительность также попадают в
поле `extra.debug` файла `answers/<i>.json`. При перезапуске с тем же каталогом
сервер читает `index.json`, сохраняет ID и заново вычисляет эмбеддинги
записей. Если у вас сохранился только `entries.pkl`, пересоберите индекс
из датасета через `natural_rag_evals index`. При индексации сервер сохраняет
снимки дерева после каждого обработанного документа в `index/dump_stages/step_NNNN.txt`,
а журналы — в соседних `step_NNNN.log`. Нумерация начинается с нуля.
При повторной индексации сервер очистит каталог перед сборкой.
Серверный адаптер находится в [`engines/hierarchical/serve.py`](serve.py).

## Отбор контекста при инференсе

1. Для каждой записи индексируются отдельные эмбеддинги названия (`name`),
   краткого описания (`summary`), полного текста (`text`) и каждого ключевого
   слова из `keywords`. Поле `parent` задаёт связь в дереве.
2. Эмбеддинг вопроса сравнивается со всеми векторами по косинусному сходству.
   Скор записи равен максимальному сходству по её полям. По этому скору
   выбираются до `top_k` уникальных записей без порога сходства.
3. К первым 15 записям добавляются все предки до корня. Каждый узел
   учитывается один раз. Служебный `<root>` в число записей не входит.
4. Оставшиеся места до 30 заполняются по тому же рейтингу. Кандидаты —
   ещё не выбранные прямые дети узлов из шага 3, включая детей предков
   и все записи верхнего уровня (детей `<root>`). Дети добавленных на этом
   шаге узлов в отборе не участвуют.

При явном `top_k` вместо 15 и 30 используются `top_k` и `2 × top_k`.
Например, если к 15 совпадениям добавились 6 предков, остаётся место для
9 детей. Если кандидатов меньше, берутся все. Если после шага 3 записей
уже 30 или больше, все пути сохраняются целиком и шаг 4 пропускается.

Модель получает вопрос и дерево. Как в `dump_stages/step_NNNN.txt`,
заголовок узла содержит `name` и `summary`. При инференсе под заголовком
также выводится полный `text`. Пример фрагмента дерева

```text
<root>
└── Музеи: Музеи города
    В городе работают два музея.
    ├── (1 more child entries not shown)
    └── Планетарий: Часы работы
        Планетарий открыт с 10 до 18 часов ежедневно.
```

В `extra.matches` сохраняются совпадения обоих этапов со скорами
без записей, добавленных только как предки. В `extra.context` сохраняются
полные записи всех узлов в порядке обхода дерева.
