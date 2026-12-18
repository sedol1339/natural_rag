# Dashboard · Python HTTP + Vue 3 / TypeScript

Один процесс обслуживает один датасет. Пути ниже относительно этого пакета,
для Vue — относительно `frontend/src/`. Формат артефактов см. в
[AGENTS.md](../../AGENTS.md#как-найти-готовые-результаты).

## Поток данных

1. `__main__.py` → `server.py:create_server` → `Dashboard` → `discovery.py:discover`.
   Вопросы и правила загружаются один раз без текстов корпуса. После их изменения перезапусти сервер.
2. `App.vue` при монтировании запрашивает `api/summary.json`.
   `Dashboard.lookup` под блокировкой повторяет `scan` по `generated/<dataset>/<config>/`.
   `api.py:summary` отдаёт конфиги, флаги, разреженные `cells`, оценки и счётчики архивов без распаковки.
   Для обновления результатов достаточно перезагрузить страницу.
3. `router/index.ts` разрешает hash по сводке. `views/Indexing.vue` выбирает конфиг,
   `views/Results.vue` — конфиг и вопрос через `components/QualityTable.vue`.
   Карточки зависят только от этой пары. При смене выбора отменяй устаревшие запросы.
4. `components/logs/LogsModal.vue` загружает список попыток и только выбранную попытку.
   `steps.ts` в том же каталоге разворачивает сообщения, вызовы инструментов и первый вариант ответа.
   `Dialogue.vue` переключает шаги без HTTP.

## Контракт и инварианты

- API v2. При изменении полей сверяй `api.py`, `logs.py`, `server.py` с `types/index.ts` и `api/index.ts`.
  Пути относительные. Для `R = api/runs/<encoded-config>` карточки — `api/questions/i.json` и `R/i.json`,
  логи движка — `R/index.txt` и `R/i.txt`. Список попыток — `R/S.json`, детали — `R/S/k.json`,
  где `S` принимает одно из значений `index`, `i/inference`, `i/evaluation`.
- `i` — исходный номер с 0. Флаги `.done` независимы. Различай отсутствие ячейки,
  `has_answer=false`, `score=null` и нулевой балл. `scores.py` учитывает штрафы в числителе.
  Mean — среднее долей с положительным знаменателем.
- `api.py:answer_card` выделяет хвост только для класса с обрезкой при совпадении префикса и маркера.
  `timings.py` вычисляет время готовности ответа по `started_at` и
  `answer_ready_at`. При отсутствии метки дашборд показывает прочерк.
  Модуль `ttft_calculation.py` измеряет End-to-end TTFT от `started_at` в `answers/i.json`
  до `response.body.metrics.first_token_at` в последнем архиве `requests/infer/i/raw/`
  в порядке `logs.py`. Это предполагает, что последний вызов генерирует итоговый ответ.
  Если метки нет или она вне времени обработки вопроса, показывается прочерк.
  При открытии карточки результат в миллисекундах сохраняется по номеру вопроса
  в `generated/<dataset>/<config>/infer_ttft.json`. Изменение времён ответа, имени,
  размера или времени модификации последнего архива вызывает пересчёт.
  Для полного пересчёта можно удалить файл кэша.
  Длительности судьи исключены из обоих маршрутов `evaluation`.
- `logs.py` сортирует архивы по sequence и request_id из имени. Повреждённые записи сохраняют позицию.
  `request=k` и `message` начинаются с 1. Пример маршрута
  `#/results?config=dense_512&question=33&logs=inference&request=1&message=3`.
  Для `#/indexing` используй `logs=index` без `question`.
- `App.vue` открывает окно через pushState, меняет попытку и шаг через replaceState.
  Смена попытки сбрасывает шаг. При прямом входе закрытие убирает параметры окна без history.back().
- HTTP без авторизации, по умолчанию `127.0.0.1:8051`. При `--host 0.0.0.0` доступны и логи.
  Раздавай только `static/` по разрешённым путям и публичные поля API. Не отдавай сырые архивы и заголовки.
  Логи выводи текстом. В `components/Markdown.vue` отключены HTML и изображения.

## Проверки из корня репозитория

```bash
.venv/bin/python -m unittest discover -s tests/smoke -p 'test_dashboard*.py'
frontend=natural_rag_evals/dashboard/frontend
npm --prefix "$frontend" ci          # Node.js 24, при первой установке или смене зависимостей
npm --prefix "$frontend" run build   # vue-tsc + Vite
npm --prefix "$frontend" test        # jsdom запускает собранный интерфейс
```

Включай `static/` в коммит вместе с исходниками Vue. Для интеграционного теста запусти
`.venv/bin/python -m natural_rag_evals.dashboard --dataset bl_medium` в другом терминале,
затем `DASHBOARD_URL=http://127.0.0.1:8051/ npm --prefix "$frontend" test`.
Фокус и прокрутку проверяй в браузере.
