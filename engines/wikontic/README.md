# Wikontic

Wikidata-aligned GraphRAG: адаптер `wikontic_pipeline.py`, префиксы Qdrant
`wikontic_prefix.py`, проверка покрытия `graph_health.py` и HTTP-сервер `serve.py`.

Все команды запускаются из корня репозитория.

## HTTP-сервис

Сервис принимает общий HTTP-контракт Natural RAG. Манифест хранится в
`--index-dir`, триплеты и алиасы — в отдельном persistent Qdrant. Для нового
индекса создаётся namespace `wikontic_<index_id>`. Для рестарта сохраните
каталог манифеста и Qdrant storage. Сервис сверит префикс, покрытие графа и
параметры векторов, загрузит Contriever и вернёт прежний ID. При повторном
`POST /v1/index` сервер очищает локальный каталог и строит индекс в новом
namespace. Прежние коллекции остаются в Qdrant.
Если сборка прервалась, сохраните `manifest.json.tmp` и Qdrant storage.
Повторите `index` для того же корпуса с теми же параметрами и
`--params '{"resume":true}'` (добавьте `resume` к исходным параметрам).
Wikontic продолжит запись в прежний namespace и пропустит документы с
сохранёнными триплетами. Страницы, состоящие из стандартной заглушки о
редиректах, сохраняются в составе корпуса и исключаются из проверки покрытия.
Серверный адаптер находится в [`engines/wikontic/serve.py`](serve.py).

### Запуск в Docker

Подготовьте `.env` с `OPENAI_API_KEY`, `OPENAI_BASE_URL`,
`LLM_MODEL` для извлечения триплетов и `ANSWER_MODEL` для ответов.

```bash
docker build --build-context rest_api_rag=./natural_rag/rest_api_rag -t natural-rag-wikontic engines/wikontic
docker network create natural-rag-wikontic
docker volume create wikontic_qdrant
docker run -d --name wikontic-qdrant --network natural-rag-wikontic \
  -v wikontic_qdrant:/qdrant/storage qdrant/qdrant:v1.18.3
mkdir -p generated/wikontic-http-index
docker run --rm --name wikontic-api --network natural-rag-wikontic \
  --env-file .env -e WIKONTIC_QDRANT_URL=http://wikontic-qdrant:6333 \
  -v "$PWD/generated/wikontic-http-index:/index" -p 127.0.0.1:8080:8080 \
  natural-rag-wikontic
```

Образ фиксирует Python 3.12, CPU-сборку PyTorch и ревизию `facebook/contriever`.
Для `mode=structured` заранее подготовьте общую онтологию в том же Qdrant.
Порядок подготовки описан в разделе [Общая онтология](#общая-онтология).

Для авторизации Qdrant добавьте `WIKONTIC_QDRANT_API_KEY` в `.env`.

### Запуск с локальной Qwen3.6-35B-A3B

Конфиг использует `Qwen3.6-35B-A3B` для извлечения триплетов и
ответов. Эмбеддинги вычисляет `facebook/contriever` из Docker-образа.
`run_rest_api` запускает Qdrant в Docker с хранилищем в `$INDEX_DIR/qdrant_storage/`.
Для `bl_medium` это `generated/bl_medium/wikontic/index/qdrant_storage/`.
`stop_rest_api` останавливает контейнер. Для переноса остановите прогон и
скопируйте весь `index/`, включая манифест и `qdrant_storage/`. При повторном
запуске с тем же каталогом готовый индекс открывается для `infer`, а прерванную
индексацию можно продолжить с `--params '{"resume":true}'`.

Для существующего внешнего Qdrant задайте `WIKONTIC_QDRANT_URL` и, при
необходимости, `WIKONTIC_QDRANT_API_KEY`. Если от старого прогона остался
только манифест и прежняя база утеряна, переместите старый `index/` и
запустите `index` заново. Индексация и инференс запускаются командой
`runs/all_experiments.sh wikontic`.

```bash
export MODELS_DIR=/mnt/rag-data/models
source runs/common.sh
DATASET_NAME=bl_tiny
source engines/wikontic/configs/wikontic.sh
source runs/set_paths.sh
run_rest_api
```

Для русскоязычной индексации передайте `--params '{"language":"ru"}'`
команде `index`. После прогона вызовите `stop_rest_api`.

### Параллельная нормализация при индексации

В конфиге `wikontic.sh` для A100 80 ГБ выбрано стартовое значение
`WIKONTIC_BATCH_SIZE=8`. Оно задаёт размер батча в триплетах и лимит
одновременных запросов к модели (`--max-num-seqs` в vLLM). Чтобы вернуть
последовательную обработку, задайте `WIKONTIC_BATCH_SIZE=1` перед запуском
`runs/all_experiments.sh wikontic`. Для сравнения используйте отдельные
каталоги результатов, готовый индекс сохраняет прежний граф.

В режиме `dynamic` документы обрабатываются по очереди. В каждом батче
сначала параллельно уточняются названия субъектов и объектов, затем
отношений. Каждый вызов LLM получает отдельный промпт. Поиск кандидатов
и запись алиасов идут в одном потоке. На каждом этапе кандидаты выбираются
до записи новых алиасов этого этапа, поэтому граф может отличаться
от последовательного. В режиме `structured` размер батча всегда равен 1.

При прямом запуске сервера `--batch-size` по умолчанию равен 1.
В запросе `POST /v1/index` можно переопределить размер батча через
`params.batch_size` (целое число от 1). Это не меняет лимит запущенного vLLM.
При `resume` сервер восстанавливает размер из манифеста, для старых
индексов использует 1 и отклоняет попытку изменить размер батча.

### Работа с API

`POST /v1/index` принимает `mode` (`dynamic` по
умолчанию), `language` (`en` или `ru`), `normalize_llm_replies` (по умолчанию
включено). Необязательное поле `agent_description` из запроса сохраняется
в манифесте и добавляется в системные промпты поиска сущностей,
декомпозиции вопроса и генерации ответа.
В динамическом режиме нормализация также повторяет извлечение из более
коротких фрагментов, если исходный ответ с триплетами не удалось разобрать.
`POST /v1/answer` принимает `hop_depth` (по умолчанию 1),
`use_qualifiers`, `use_filtered_triplets`, `qa_collapsing` и
`debug`. К ответу добавляются доступные триплеты в текстовом виде. При
`debug=true` клиент сохраняет их, доступные ID документов и длительность в
поле `extra.debug` файла `answers/<i>.json`.

```bash
client=(python -m natural_rag)
data=(--dataset-path datasets/bl_tiny)
answers=generated/wikontic-http-run/bl_tiny/answers
api=(--url http://127.0.0.1:8080)
"${client[@]}" index "${data[@]}" "${api[@]}" --params '{"mode":"dynamic","language":"ru"}'
"${client[@]}" infer "${data[@]}" "${api[@]}" --answers-dir "$answers" --startup-timeout 120 \
  --params '{"hop_depth":1}'
"${client[@]}" evaluate "${data[@]}" --answers-dir "$answers" --out generated/wikontic-http-run/bl_tiny/evals
```

Проверьте `curl -fsS http://127.0.0.1:8080/v1/health`. До сборки ожидается
`empty`, после сборки и рестарта с тем же томом — `ready` и прежний ID.

Для сохранённых бандлов используйте [диагностику Qdrant](analysis/README.md).
Для сохранения прежних ответов задайте новый `--answers-dir` в `infer`.

### Общая онтология

Для `structured` один раз подготовьте онтологию в том же постоянном Qdrant.
В примере Qdrant доступен из окружения Python по `WIKONTIC_QDRANT_URL`.

```bash
PYTHONPATH=. engines/wikontic/.venv/bin/python engines/wikontic/extensions/setup_ontology.py \
  --backend qdrant --qdrant-url "$WIKONTIC_QDRANT_URL" --language ru

python -m natural_rag index --dataset-path datasets/bl_tiny \
  --url http://127.0.0.1:8080 --params '{"mode":"structured","language":"ru"}'
```

### Резервная копия и перенос

Для копии одной коллекции выберите её физическое имя из ответа Qdrant.
Задайте `COLLECTION`, затем возьмите `SNAPSHOT` из ответа на POST.

```bash
curl -fsS "$WIKONTIC_QDRANT_URL/collections"
url="$WIKONTIC_QDRANT_URL/collections/${COLLECTION:?Укажите коллекцию}"
curl -fsS -X POST "$url/snapshots"
curl -fsS "$url/snapshots/${SNAPSHOT:?Укажите имя снимка}" -o "$SNAPSHOT"
```

На новом экземпляре задайте адрес `TARGET_URL` и восстановите коллекцию.

```bash
curl -fsS -X POST -F "snapshot=@$SNAPSHOT" \
  "${TARGET_URL:?Укажите новый Qdrant}/collections/$COLLECTION/snapshots/upload?wait=true"
```

Для всего графа сохраните том остановленного Qdrant и восстановите его
в новый пустой том. Не открывайте один каталог двумя процессами Qdrant.

```bash
docker stop qdrant
docker run --rm -v qdrant_storage:/source:ro alpine tar czf - -C /source . > qdrant_backup.tar.gz
docker start qdrant
docker volume create qdrant_restored
docker run --rm -i -v qdrant_restored:/target alpine tar xzf - -C /target < qdrant_backup.tar.gz
```

Сохраните также каталог HTTP-манифеста. Если сохранилось только старое
хранилище Qdrant, соберите HTTP-индекс из датасета в новом каталоге манифеста.
