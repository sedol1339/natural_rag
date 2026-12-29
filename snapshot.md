# Снимок исследования Natural RAG на A100

29 декабря 2026 года, 13:41 UTC · ветка `a100` · исследование **на паузе по просьбе пользователя**.

**Цель** — найти на одной NVIDIA A100 лучшие сочетания модели и конфигурации для датасета `bl` по качеству ответов и времени до первого токена (TTFT). Графовые методы исключены из-за долгой индексации. [Полный исходный промпт](#original-prompt) и [последующие сообщения](#follow-ups) приведены ниже.

**Итог на момент паузы.** Завершены 7 проверок на `bl_tiny` и один новый прогон на полном `bl`. У Qwen 4 35B с BM25 качество **56,92%** при медиане **0,331 с**. Исторический `dense 128` на той же модели дал 57,87% за 0,158 с. Новый прогон не изменил Pareto-фронт. Самые перспективные варианты с сокращённым корпусом ещё предстоит проверить на полном датасете.

| Что проверено | Состояние |
|---|---|
| Бюджет | Только судья Haiku. Из $5 потрачено **$0,0493695**, осталось **$4,9506305**. Учтены 159 оплаченных запросов по `usage.cost`, без попаданий в кэш прокси. |
| Целевая машина | `153.51.163.49`, NVIDIA A100-SXM4-80GB. Задание № 343 основной очереди работало на другой машине. Его не прерывали. |
| Отдельная очередь | Задания 1–8 завершены, 9–13 отменены по просьбе пользователя. Запущенных и ожидающих заданий нет. Сервис `natural-rag-a100-campaign` остановлен. |
| Git на VPS | Восемь коммитов от `d9ea7a63` до `95cc28b5`. На момент проверки `HEAD` и `origin/a100` совпадают на `95cc28b5`. |
| Источники статуса | На VPS проверены `local/campaign/state/jobs.sqlite3`, логи, ответы и вердикты в `generated/`. Таблица в [A100_JOURNAL.md](A100_JOURNAL.md) отстаёт и отражает 08:32 UTC. |

## Что реализовано

| Коммит | Изменение |
|---|---|
| `a69f8a37` | [Runner](runs/runner/README.md) фиксирует ветку и SHA, поддерживает `a100` и `oleg`, обновляет целевую ветку только через fast-forward. Можно разделить очереди, адреса, файлы состояния и порты судьи. |
| `36e148c8` | Создан [журнал](A100_JOURNAL.md) с исходным фронтом, методикой, гипотезами и инструкциями по восстановлению. |
| `451748d7` | [Гибридный поиск](engines/shared/dense.md) объединяет по 100 кандидатов BM25 и dense через Reciprocal Rank Fusion (RRF) и передаёт 10 или 20 фрагментов без reranker. Глубина поиска и число фрагментов для ответа настраиваются отдельно. |
| `2654cb1b` | [Анализатор](runs/analysis/README.md) пересчитывает локальный фронт по архивам, проверяет полноту замеров, считает расходы и парные bootstrap-интервалы. |
| `3d553286` | [LongContext](engines/shared/README.md) умеет использовать исходный корпус без сгенерированного `llms.txt`, извлекать абзацы прозы, ограничивать объём каждого документа и добавлять исходные фрагменты BM25. |
| `baa61d62` | Добавлены [локальные пресеты](engines/model_presets.yaml) Qwen 3.5 0.8B, Qwen 3.5 4B и Nemotron 3.5 Lightning 30B BF16. Маршрутизация проверена локально. На GPU в этой серии их пока не запускали. |
| `efd28497` | Добавлены конфигурации с thinking для BM25, dense и RRF с фрагментами по 128 или 512 токенов. |
| `95cc28b5` | [Агенты](engines/shared/agent.md) получили общий префикс из полного корпуса или прозы. При достаточном контексте агент может ответить сразу, при пробелах — проверить оригиналы через `grep`, `read_file` и `list_files`. |

Всего добавлено 12 конфигураций. Субагенты `gpt-6.2-sol` независимо проверяли исходные метрики, исследовали модели и retrieval, реализовали часть изменений и тестов. Управление запусками на GPU оставалось централизованным. На разных этапах прошли 51 тест runner, тесты его интерфейса, 137 общих smoke-тестов и 50 тестов shared-движка после добавления префиксов агентов.

На A100 загрузили `Qwen/Qwen4-35B-A3B-FP8`, ревизия `96ea0a8503cae69ab63ba4710bce595e50d2998e`. Размеры всех 55 файлов совпали с опубликованными. Для Qwen 4 использовали имеющуюся сборку vLLM `0.36.0rc1.dev679+gaeb679f1c`, для Qwen 3 — базовое окружение vLLM 0.34.

## Результаты кампании

Номера относятся только к отдельной очереди. Во всех завершённых запусках получены ответы и вердикты для всех предусмотренных вопросов. В каждом smoke-тесте всего пять вопросов, поэтому их качество не использовалось для ранжирования моделей.

| № | Датасет | Пресет | Конфигурация | TTFT p50, с | Haiku, $ |
|---:|---|---|---|---:|---:|
| 1 | bl_tiny | Qwen 3 30B 2507 Instruct BF16 | `bm25` | 1,0997 | 0,0012492 |
| 2 | bl_tiny | Qwen 4 35B | `bm25` | 0,3420 | 0,0012422 |
| 3 | bl_tiny | Qwen 4 35B | `dense` | 0,3247 | 0,0012084 |
| 4 | bl_tiny | Qwen 4 35B | `longcontext plain thinking` | 0,1063 | 0,0012317 |
| 5 | bl_tiny | Qwen 4 35B | `longcontext prose thinking` | 0,0989 | 0,0012607 |
| 6 | bl_tiny | Qwen 4 35B | `longcontext prose 128 thinking` | 0,0954 | 0,0012268 |
| 7 | **bl** | Qwen 4 35B | `bm25` | **0,3307** | **0,0407028** |
| 8 | bl_tiny | Qwen 4 35B | `longcontext prose bm25 thinking` | 0,2025 | 0,0012477 |

В [полном прогоне № 7](generated/bl/Qwen%204%2035B/bm25/) сохранены 138 ответов, 124 оценки и 124 валидных замера TTFT по вопросам с рубриками. TTFT p90 составил 0,3495 с, медиана полного времени ответа — 1,451 с.

| № | Датасет | Конфигурация Qwen 4 35B | На момент паузы |
|---:|---|---|---|
| 9 | bl | `longcontext prose thinking` | Остановлен на стадии inference. На VPS остались `.runner-id` и `use_index.txt`, готовых ответов и оценок нет. |
| 10 | bl | `longcontext plain thinking` | Отменён до запуска. |
| 11 | bl | `longcontext prose 128 thinking` | Отменён до запуска. |
| 12 | bl_tiny | `agentG prose thinking` | Отменён до запуска. Проверены только локальные тесты. |
| 13 | bl_tiny | `agentG full thinking` | Отменён до запуска. Проверены только локальные тесты. |

## Pareto-фронт на полном BL

При повторном расчёте исходные 52 пригодных прогона и расширенная выборка из 53 прогонов дали одинаковые 10 точек. В таблице приведены исторические результаты локального инференса без графов. Некоторые конфигурации используют ранее созданный с помощью Kimi K3 файл `llms.txt`.

| Пресет | Конфигурация | Качество, % | TTFT p50, с |
|---|---|---:|---:|
| Qwen 3.6 35B | `nocorpus` | 14,89 | 0,0973 |
| Qwen 4 35B | `nocorpus` | 18,92 | 0,0979 |
| Qwen 4 35B | `dense 128` | 57,87 | 0,1582 |
| Qwen 4 35B | `dense` | 61,03 | 0,3370 |
| Qwen 4 35B | `longcontext post` | 74,59 | 0,4237 |
| Qwen 4 35B | `longcontext post thinking` | 80,45 | 0,4290 |
| Qwen 4 35B | `agentB dense+ thinking bm25` | 82,82 | 2,2700 |
| Qwen 4 35B | `agentB dense+ thinking plus2 bm25` | 83,43 | 2,3377 |
| Qwen 4 35B | `agentG thinking` | 84,18 | 2,3972 |
| Qwen 4 35B | `agentB dense+30 thinking bm25` | 85,31 | 4,0289 |

### Как интерпретировать метрики

- Из 138 вопросов на `bl` у 124 есть рубрики. Качество — среднее нормированных баллов по этим вопросам. Судья `haiku_5_5` использует `anthropic/claude-haiku-5.5`, reasoning medium, стандартную для BL обрезку ответа до 1 200 символов и один одновременный запрос.
- TTFT считается от отправки запроса движку до первого токена последней генерации. В него входят retrieval, очередь и предшествующие вызовы инструментов. Первым может быть токен рассуждения. На всех точках фронта есть 124 валидных замера, порог дашборда — 112.
- В новой серии отключён кэш готовых ответов прокси на A100. Это также исключает повторное использование эмбеддингов и результатов reranker из этого кэша. В исторических прогонах встречаются попадания на промежуточных шагах. Кэш префиксов vLLM оставлен включённым.
- У исторического `longcontext post thinking` на прогретом сервере повторно использовалось около 611 тыс. токенов. Четыре вопроса без такого переиспользования заняли примерно 41–43 с до первого токена. Медиана не отражает эту задержку.
- Преимущество лучшего по качеству агента над `agentG thinking` составляет 1,13 п. п. Парный bootstrap по вопросам дал приблизительный 95%-й интервал от −3,4 до +5,7 п. п. Устойчивое преимущество пока не доказано.

## Что осталось проверить после снятия паузы

1. **Сокращённый корпус.** Провести полные прогоны № 9–11 и `longcontext prose bm25 thinking`. Объём общего префикса по токенизатору `cl100k_base` сократился с 579 835 до 172 587 токенов для прозы и до 82 714 при лимите 128 токенов на документ. Проверить, компенсирует ли BM25 потерю таблиц, рецептов и списков. Сравнить с `longcontext post thinking` и отдельно измерить холодный старт.
2. **Агенты с префиксом.** Сначала выполнить отменённые smoke-тесты № 12–13. Затем сравнить прошедшие варианты на `bl` с соответствующим LongContext без инструментов и с историческим `agentG thinking`. Измерить долю вопросов, где понадобились инструменты.
3. **Быстрый retrieval.** Проверить прямой RRF и thinking на коротких фрагментах. В историческом режиме top30 около 1,16 с медианного времени занимали 25 последовательных запросов reranker. Офлайн-анализ 123 вопросов с разметкой источников дал покрытие размеченных фрагментов 27,5% для dense, 32,9% для RRF top10 и 44,3% для RRF top20. Влияние на качество ответов ещё не измерено.
4. **Модели и инференс.** Проверить три новых пресета на GPU. Отдельная гипотеза — кэширование токенизации неизменной части запроса на CPU. На момент паузы готового плагина и замеров нет. До сравнения задержек нужно проверить полное совпадение входных token IDs.

## Где продолжать

- Рабочая копия на VPS — `/home/oleg/workdir/natural_rag`. Прочитать [правила проекта](AGENTS.md), [исходные заметки](../todo_expand.md), [инструкции runner](runs/runner/README.md) и раздел восстановления в [журнале](A100_JOURNAL.md). В рабочем дереве до создания этого снимка были незакоммиченные правки журнала и прежняя пользовательская правка группировки в `engines/dashboard_metainfo.yaml`.
- На VPS сохранены `local/campaign/control.py`, `metrics.py`, `progress.py`, БД и логи в `local/campaign/state/`. Эти файлы и `generated/` исключены из Git. В отдельной очереди использовались `127.0.0.1:18052` и порт прокси судьи `18160`. Секреты в снимок не включены.
- При остановке на A100 не было активного GPU-процесса кампании. Перед продолжением заново проверить доступность машины, обе очереди и блокировку `.git/ya.lock`. Проверить временный drop-in `90-a100-research.conf` для `natural-rag-models@8100.service`. Его удаление при паузе не подтверждено. После окончания исследования восстановить исходный режим кэширования.
- У № 9 статус `cancelled`. Локальный `control.py` допускает `resume` лишь для `failed`, а `submit` отклоняет существующий каталог. После проверки маркеров и владельца индекса использовать штатный Resume изолированного runner, если он предлагает продолжить с inference. Не подтверждать удаление или перезапись. У № 10–13 каталогов на VPS не создано.
- Проверить состояние без запуска экспериментов можно из корня репозитория.

```bash
git status --short --branch
.venv/bin/python local/campaign/control.py ledger
PYTHONPATH=. .venv/bin/python local/campaign/metrics.py 1 2 3 4 5 6 7 8
.venv/bin/python -m runs.analysis.local_frontier
```

<a id="follow-ups"></a>
## Последующие сообщения пользователя

В хронологическом порядке после исходного задания. Действующий предел расходов — $5 только для Haiku. Просьба о временной остановке остаётся в силе.

1. «You can spend up to 5$ for haiku judge only»
2. «Dony touch job 343, use 153.51.163.49 machine instead»
3. «Try to spend context carefully and auto compact when >100K tokens in your context»
4. «Продолжи»
5. «Остановись временно»
6. «Что было сделано основного?»
7. «Создай snapshot.md с описанием какова была цель (весь пользовательский промпт) и что сделано к текущему моменту»

<a id="original-prompt"></a>
## Полный исходный промпт пользователя

Ниже приведён исходный текст задания. Значение `$XXX` оставлено как в первом сообщении. Уточнения и просьба о паузе приведены выше.

~~~~markdown
Read `natural_rag/AGENTS.md` and `todo_expand.md`.

## Objective

I want you to conduct an autonomous series of experiments using agents.

I have a running machine at **153.51.163.49** equipped with an NVIDIA A100. An experiment is currently running on it. Wait until it finishes before using the GPU or making any changes that could interfere with it. In the meantime, you can analyze existing results, conduct research and prepare experiments.

The IP address specified above takes precedence over any outdated addresses in AGENTS.md.

## Background

I previously benchmarked a large number of configurations on the `bl` dataset using the Qwen 3.6 35B preset. I then selected configurations close to the quality/TTFT Pareto frontier and benchmarked them using the Qwen 4 35B preset.

My current objective is to find the best combinations of model presets and configurations on the quality/TTFT Pareto frontier for the `bl` dataset on an A100.

Exclude graph-based approaches for now because their indexing time is prohibitively long.

## Research directions

You are free to explore any promising approaches, including:

- Searching the web for suitable models, benchmarks, inference optimizations and recent research.
- Trying different LLMs, including smaller models.
- Installing and running models through vLLM, llama.cpp or other inference engines.
- Experimenting with speculative decoding, quantization and other inference optimizations.
- Changing the indexing model, embedding model and reranker.
- Exploring custom embedding strategies, such as using different models for query and document embeddings.
- Creating new configurations and model presets when existing ones are insufficient.
- Exploring other approaches that could improve the Pareto frontier.

If an experiment requires extending the existing architecture, implement a proper, maintainable architectural solution. Avoid hacks and experiment-specific workarounds.

Prioritize hypotheses based on their expected improvement, feasibility and computational cost. Use the results of completed experiments to inform subsequent research directions.

## Development workflow

Create a new Git branch named `a100` and commit your changes there. Write commit messages in English.

The existing experiment runner currently assumes the `oleg` branch on both the VPS and the A100. You are authorized to extend the runner to support deployment from the `a100` branch. Preserve its existing functionality and compatibility with the `oleg` branch.

Use the existing experiment infrastructure wherever possible. Follow the project conventions for indexing, inference, evaluation, result storage and synchronization.

Preserve comparability with previous benchmarks. Use consistent evaluation methodology and TTFT measurement conditions. Clearly document any methodological differences.

Run smoke tests on `bl_tiny` before expensive full-scale experiments where applicable.

## Autonomous operation

Work autonomously for up to 48 hours or until you have exhausted promising research directions.

Do not stop after producing a plan, implementing a feature, launching an experiment or completing an individual benchmark.

Keep iterating:

1. Analyze the existing results and identify promising hypotheses.
2. Research and implement the required changes.
3. Validate the implementation and run smoke tests.
4. Launch experiments.
5. Wait for completion and monitor progress.
6. Analyze the results and update the Pareto frontier.
7. Select the next promising experiments.

Repeat this cycle independently.

While the GPU is busy, use the time productively for research, implementation, analysis and preparation of subsequent experiments. Avoid unnecessary GPU idle time.

You may launch `gpt-6.2-sol` subagents for independent research, implementation, code review and result analysis. Coordinate their work to avoid conflicting changes and competing access to the GPU.

Use your own judgment for routine technical and research decisions. Do not repeatedly ask for confirmation of actions that have already been authorized.

Maintain a persistent experiment journal in the repository containing:

- Current research hypotheses and their rationale.
- Completed experiments and their results.
- Running and queued experiments.
- Failed experiments and diagnosed causes.
- The current Pareto frontier.
- Promising directions that remain unexplored.
- The next planned actions.
- Instructions for resuming work after a session interruption or context loss.

Update the journal regularly so that another session can continue the research independently.

## Explicit permissions

For the purposes of this research, I explicitly authorize you and your subagents to perform the following actions without additional confirmation:

- Connect to `153.51.163.49` via SSH and execute commands required for the experiments.
- Access the internet for research, documentation, package installation and model downloads.
- Download model weights of any size, subject to available disk space on the A100 server.
- Install dependencies and inference engines, create virtual environments, compile software, build Docker images and run containers.
- Install required system packages on the A100 server.
- Modify project code, configuration files, model presets and experiment infrastructure.
- Restart project-related services and stop processes and containers started as part of this research, provided this does not interfere with the currently running experiment or unrelated workloads.
- Use existing SSH credentials, dashboard credentials and API keys for their intended purposes without exposing their values.
- Submit experiments through the existing runner API.
- Run paid evaluations through the existing evaluation infrastructure within a total budget of **$XXX**.
- Transfer experiment results, indexes and other required project artifacts between the A100 server and the VPS.
- Create commits and push the `a100` branch to origin.
- Adapt the deployment infrastructure to support the `a100` branch.
- Delete temporary files, disposable build artifacts and model weights downloaded during this research when necessary to free disk space.

These permissions apply throughout the entire research session.

## Restrictions and failure handling

- Do not interrupt the experiment that was already running when this session started.
- Do not delete pre-existing models, experiment results, indexes or unrelated files.
- Do not use force pushes or destructive Git operations.
- Do not expose credentials or send private project data to unauthorized third parties.
- Do not access unrelated machines or services.
- Do not provision additional paid cloud infrastructure.
- Do not weaken system security or disable security mechanisms.
- Do not circumvent approval denials.

If an individual research direction is blocked by missing permissions, unavailable resources or technical limitations, document the blocker and move on to another independent research direction whenever possible.

If an experiment fails, investigate the cause and attempt a proper fix. Avoid repeatedly retrying an unchanged failing approach.

A failure of one experiment or research direction should not terminate the entire research campaign.

Only stop and request my intervention if a material issue prevents further meaningful progress across all remaining research directions.

Write the experiment journal.
~~~~
