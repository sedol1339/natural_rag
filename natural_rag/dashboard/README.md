# Dashboard · Python HTTP + Vue 3 / TypeScript

Each process serves one dataset. Paths below are relative to this package, or
to `frontend/src/` for Vue. See [AGENTS.md](../../AGENTS.md#finding-completed-results)
for artifact formats.

## Data flow

1. `__main__.py` → `server.py:create_server` → `Dashboard` → `discovery.py:load_dataset`.
   The server loads questions and rules once, leaving the corpus documents on disk.
   Restart the server after changing them.
2. On mount, `App.vue` requests `api/summary.json`.
   `Dashboard.lookup` calls `scan` on `generated/<dataset>/<model_preset>/<config>/` while holding a lock.
   `api.py:summary` returns configs, completion flags, sparse `cells`, scores,
   and archive counts without unpacking the archives.
   Reload the page to refresh the results.
   Indexing, Quality and Timings group rows by preset in catalog order,
   then by type. The Preset and Type cells span the visible rows in each group.
   Oracle uses `None`. Older flat archives appear under `Legacy`.
   Define groups in the `config_groups` section of [engines/dashboard_metainfo.yaml](../../engines/dashboard_metainfo.yaml).
   Group and row order follow the order of the YAML keys and lists.
   Each group lists exact config names. A config can appear in multiple groups.
   The remaining configs appear at the end of the table under Ungrouped.
   Reloading the page also reloads the grouping rules.
   In Indexing, Quality, and Timings, hover over the `?` before the config name.
   Each summary request reads `runs[].description` from `CONFIG_DESCRIPTION='…'`
   in `engines/<engine>/configs/<config>.sh`.
   The tooltip shows the preset and the models enabled by the config’s
   `USE_*` flags above the config name and description. Edit `tooltip_labels`
   in `engines/dashboard_metainfo.yaml` to change the headings, role labels
   or judge caption. Reload the page to see the changes.
   The YAML `descriptions` section can supply a description, for example for `oracle`.
   *Judged by* appears below the description with the model from `runs[].judge`.
   Set `default_judge` to a key from [judge_presets.yaml](../../engines/judge_presets.yaml).
   The dashboard uses `judge_labels` for display and falls back to the model ID.
   Each preset specifies the judge's API model ID in `llm` and either a registered
   evaluation class or `default_for_dataset` in `eval_class`.
   Each judge with verdicts in `evals/<judge>/` or logs in
   `requests/evaluate/<judge>/` gets its own table row. Rows share the
   index, answers and inference timings. The default judge appears only
   in the tooltip. Other judges also appear beside the config name in italics,
   e.g. *[judge: Qwen 3.6 35B]*. Restart the dashboard after changing the
   default judge or the judge preset catalog.
   For legacy runs, if the name ends in a suffix from
   `judge_suffixes`, the matching rule supplies the judge and the description
   lookup uses the name without the suffix.
   For example, `oracle judgeAstra` inherits the description of `oracle` even
   if there is no base run.
   Descriptions can contain line breaks. The icon is hidden when there is no description.
3. `router/index.ts` resolves the URL hash against the summary.
   `views/Indexing.vue` selects a config, and `views/Results.vue` selects a
   config and question via `components/QualityTable.vue`.
   Cards depend only on that pair. Cancel stale requests when the selection changes.
4. `App.vue` loads the indexing request list for the selected config in
   `views/Indexing.vue` and the inference request list for the selected question
   in `views/Results.vue`. Both tabs use `components/logs/RequestTable.vue` and
   pass the loaded list to `components/logs/LogsModal.vue`. For evaluation and
   inference opened from the combined list in Indexing, the modal loads the
   request list itself. Full messages load only for the selected attempt.
   `steps.ts` in the same directory expands the messages, tool descriptions
   (`tools`), tool calls, and the first response choice.
   A nonempty `tools` array appears as a separate step after the initial system
   and developer messages.
   The `reasoning_content`, `reasoning`, `thinking`, and `reasoning_details` fields
   appear as thinking steps before the message content and its tool calls.
   `Dialogue.vue` switches steps without making HTTP requests. When a step
   consists entirely of a JSON object or array, including inside a Markdown code
   block, Pretty JSON formats it with two-space indentation. Original restores
   the source text.

## Pareto

Open `#/pareto` and select a preset to plot Mean quality against median end-to-end inference TTFT
in seconds. The chart uses the same rubric questions and completeness rules as
Quality and Timings. Only the default judge contributes points. Pipelines missing either metric are omitted. The dashed
line connects the best available scores as the latency budget increases.
Hover or focus a point to see its config, group, Mean and median TTFT on
separate lines in the sidebar. If a description is available, the point shows
the same tooltip as the table's `?`. Follow its link to open Inference
& Evaluation for that pipeline.

The time axis runs from 0 to the 90th percentile of median TTFT plus 0.5 seconds.
The quality axis runs from the 10th percentile of Mean minus 0.05 to the
maximum Mean plus 0.05. Both axes use all eligible pipelines and linear
interpolation between adjacent sorted values. Only points inside these bounds
appear on the chart.

The chart, legend, and point details fit in a panel up to 720 px wide. On
narrow screens, the legend and details wrap below the chart.

Set `pareto_excluded_groups` in [dashboard_metainfo.yaml](../../engines/dashboard_metainfo.yaml)
to a list of group names to hide only on this tab. The first non-excluded group
containing a config determines its color. Each config appears once. Ungrouped
configs remain eligible unless Ungrouped is explicitly excluded.
In the same file, `pareto_group_colors` maps exact group names to quoted hex
colors for both points and legend markers. Groups without an explicit color
receive an automatic color based on their position in `config_groups`.

## Summary cache

The first API request scans the runs. Each request to `api/summary.json` scans
them again using `generated/<dataset>/<model_preset>/<config>/dashboard_summary.json`.
For completed stages, the cache stores archive counts, whether logs and answers
exist, and scores by question. The position in the `questions` array is the
question number.
The `index`, `inference`, and per-judge `evaluations` entries refresh independently based
on the corresponding `.done` modification time in nanoseconds. Evaluation
also checks the rule hash, and indexing checks artifact paths. Counts for shared
indexes are read from their owners and added together. If a stage has no
completion flag, the dashboard skips its results and recalculates available log
counts for visible cells.

The dashboard writes updated cache entries atomically. It rebuilds corrupted
caches and caches with an older format. If you edit results by hand without
updating the flag, remove the cache as described under
[Cache invalidation for individual results](../../AGENTS.md#cache-invalidation-for-individual-results).
If you replace index logs by hand, remove `dashboard_summary.json` from the
owner's run directory.

## Corpus browser

Click the dataset name in the header to open the document list on the left and
the selected document's source text on the right. Click a document name under
Relevant sources to highlight every match for the current question and scroll to
the first one. A direct link looks like
`#/results?config=Qwen%203.6%2035B%2Fdense%20512&question=1&logs=corpus&doc=Basic+Guide+to+Survival&highlight=1`.
Omit `highlight=1` to show plain text without highlighting. Selecting a different
document updates `doc` via `replaceState`. Back returns to the original screen.

`components/CorpusModal.vue` requests sorted document IDs from `api/corpus.json`,
then uses the zero-based document number to request `api/corpus/n.json` or
`api/corpus/n/i.json` for question `i`. The server reads only the selected file
from `docs/`. Restart the server after changing the corpus contents or revision.
When the server is accessible over the network, corpus text is also available
without authentication.

`api.py:document_card` merges overlapping matches. Numeric ranges use Python
character offsets and exclude the end offset. String matching accounts for
Markdown emphasis with asterisks, whitespace, and headings such as `<Title>` and
`[Title]`. Unmatched excerpts appear above the source text. The interface renders
the source as plain text.

## API contract and invariants

- API v2. When changing fields, keep `api.py`, `logs.py`, and `server.py` in sync
  with `types/index.ts` and `api/index.ts`.
  Each run has a `preset`, a `config_name` and a `models` mapping.
  The `config` field holds the row ID for links, groups and timing lookups.
  It is `preset/config` for the default judge and `preset/config@judge` for
  other judges. Encode the slash as `%2F` and the at sign as `%40` in URLs.
  Use `run_path` for the physical run directory and `judge_preset` for
  its evaluation subdirectory. Older flat evaluations have a null `judge_preset`.
  Render the `judge` label beside the config when `custom_judge` is true.
  Paths are relative. With `R = api/runs/<encoded-run-id>`, the card routes are
  `api/questions/i.json` and `R/i.json`, and the engine log routes are
  `R/index.txt` and `R/i.txt`. Attempt lists are at `R/S.json` and attempt details
  at `R/S/k.json`, where `S` is one of `index`, `i/inference`, or `i/evaluation`.
  The Indexing waterfall tab (`requests=waterfall`) loads `R/index/waterfall.json`
  with timings for all requests, without message previews.
  The timeline starts at the first request's UTC start time. Durations come
  from `timing_ms.finished`. TTFT is the difference between
  `response.body.metrics.first_token_at` and the request start time.
  When the TTFT is missing or invalid, the full duration appears in gray.
  Requests without a start time or duration are skipped.
  On first open, the dashboard saves these data to `index_ttft.json` in the run
  directory. Later requests read the cache after checking the archive list, file
  sizes, and modification times. Delete the file to force recalculation.
  The `index.json` and `i/inference.json` lists also return input and output token
  counts from `usage` and up to four message previews, including the first model
  response if there is room. Each preview is limited to 320 characters. The
  answer card shows up to three previews.
  In the inference table, Waterfall switches to a chart built from HTML rows.
  Lists with previews also return a `waterfall` field with the request start
  time as Unix milliseconds, full duration, and TTFT measured from the request
  start, as in Indexing.
  The answer card returns `started_at_ms`, the start of question processing and
  the origin of the timeline. If this timestamp is unavailable, the timeline
  starts at the first request. A vertical line marks end-to-end TTFT.
  The interface loads pages of up to 1,000 requests from
  `index/pages/<offset>.json`, with offsets starting at 0. Attempt numbers in
  viewing routes still start at 1.
- In the Indexing table, `index.graph.nodes` and `index.graph.edges` count nodes
  and all edges, including parallel edges. HippoRAG also counts chunk nodes.
  If a completed graph is unavailable, `index.graph` is `null` and the table
  displays dashes.
  For each summary request, `graph_stats.py` reads GraphML, GML, or an igraph
  edge list and caches the result in
  `generated/<dataset>/<model_preset>/<config>/graph_stats.json`.
  Each config has its own cache, including configs using a shared index.
  The dashboard recomputes the statistics if the graph file path, size,
  or modification time changes, or if `index/.done` has a new modification time.
  Delete the cache file to force recalculation.
  Wikontic uses the `triplets` collection and reads its revision from
  `index/manifest.json`. The initial calculation requires the script in
  `engines/wikontic/analysis/` and a compatible `qdrant` binary in `PATH` or
  specified via `QDRANT_BIN`. The script starts a local Qdrant instance on a
  temporary copy of the collection. Without the binary, only cached data are available.
- `i` is the original zero-based question number. The `.done` flags are
  independent. A missing cell, `has_answer=false`, `score=null`, and a zero
  score represent distinct states. `scores.py` includes penalties in the
  numerator. If penalties bring the total below zero, the question's score has
  a zero numerator and retains the original denominator.
  Mean averages the score fractions for dataset questions with at least one
  rubric. If any of those questions lacks an evaluation or has a zero
  denominator, the table displays a dash.
- `api.py:answer_card` marks the tail as unevaluated for
  `RAGAnswerAndEvalsWithTrimmedAnswer` when the saved prefix and truncation
  marker match the evaluated answer.
  `timings.py` calculates when the answer was ready using `started_at` and
  `answer_ready_at`. If a required timestamp is missing, the dashboard displays a dash.
  `ttft_calculation.py` measures end-to-end TTFT from `started_at` in
  `answers/i.json` to `response.body.metrics.first_token_at` in the last archive
  in `requests/infer/i/raw/`, using the order defined by `logs.py`. This assumes
  the final call generates the final answer. The dashboard displays a dash if
  the timestamp is missing or falls outside the question processing interval.
  The answer card shows each request's input and output token counts in the
  inference table. The dashboard caches the last call's token counts alongside TTFT.
  Opening the answer card or Timings table saves the result in milliseconds
  by question number in `generated/<dataset>/<model_preset>/<config>/infer_ttft.json`.
  The Timings table requests `api/timings.json` the first time it opens.
  After a full calculation, `_batch` stores the version, the modification time
  of `answers/.done` in nanoseconds, and the answer numbers. If these values match,
  the table reads TTFT from the cache without scanning answers or archives,
  including for questions with no requests.
  On first open with an old cache or after the flag changes, the server checks
  the answer timestamps and the last archive's name, size, and modification time
  for each question. The answer card always checks these values for its selected
  question. If a record changes, the full-calculation marker is cleared. After
  manually replacing answers or archives without updating the flag, delete
  `infer_ttft.json` and `dashboard_summary.json`.
  Median reports the median TTFT across dataset questions with at least one
  rubric, including zero measurements. The median uses available measurements
  when at most 10% of these questions lack a measurement. If this set is empty
  or more than 10% lack a measurement, the table displays a dash. TTFT and Index have
  independent color scales based on their respective minimum and maximum
  measurements in the table. Green indicates shorter durations.
  Question cells show rounded seconds or X for values greater than 99 seconds.
  Index shows whole seconds, and Median shows seconds to two decimal places.
  Tooltips show fractional seconds.
  In the HTTP log modal, TTFT (`ttft_ms`) is measured from
  `timing_ms.upstream_sent` to `response.body.metrics.first_token_at` relative to
  `started_at`. Full duration (`full_duration_ms`) is the difference between
  `timing_ms.response_complete` and `timing_ms.upstream_sent`. If the required
  timestamps are missing, the dashboard displays a dash. Both `evaluation`
  routes omit judge durations.
- `logs.py` sorts archives by the sequence and request ID in the filename.
  Corrupted entries retain their positions. The request list returns the
  archive filename as `archive_name`, including for corrupted entries.
  Copy path copies the path to the selected archive relative to the project root.
  `request=k` and `message` are one-based. An example route is
  `#/results?config=Qwen%203.6%2035B%2Fdense%20512&question=33&logs=inference&request=1&message=3`.
  For `#/indexing`, use `logs=index` without `question`, or use
  `requests=inference&question=33&logs=inference` to open the inference modal.
- `App.vue` opens modals with `pushState` and changes the attempt and step with
  `replaceState`. Changing the attempt resets the step. If a modal was opened
  directly by URL, closing it removes the modal parameters without calling
  `history.back()`.
- HTTP uses no authentication and binds to `127.0.0.1:8051` by default.
  `--host 0.0.0.0` exposes the logs too. Serve only allowlisted paths from
  `static/` and public API fields. Keep raw archives and headers private.
  Render logs as plain text. `components/Markdown.vue` disables HTML and images.

## Checks from the repository root

```bash
.venv/bin/python -m unittest discover -s tests/smoke -p 'test_dashboard*.py'
frontend=natural_rag/dashboard/frontend
npm --prefix "$frontend" ci          # Node.js 24, for initial setup or dependency changes
npm --prefix "$frontend" run build   # vue-tsc + Vite
npm --prefix "$frontend" test        # jsdom runs the built frontend
```

Commit `static/` alongside the Vue source. For the integration test, run
`.venv/bin/python -m natural_rag.dashboard --dataset bl_medium` in another
terminal, then run `DASHBOARD_URL=http://127.0.0.1:8051/ npm --prefix "$frontend" test`.
Check focus and scrolling in a browser.

## Multiple indexes

`use_index.txt` lists index owners for the same dataset, one `preset/config` per line.
The dashboard totals the durations from their `index_timing.json` files.
With `REPLACE_INDEX=1`, the total includes the run's own build time and the
time for every input index in the manifest's `index_sources`. Shared inputs
count once. The dashboard looks for the recorded index ID across presets.
If no matching input remains, the overall duration
is unknown. The run's completed index remains available for inference.
If any duration is unknown, the total is blank.
Complete requires all `index/.done` flags. Logs and `requests/index` records
appear in source order, with request numbers continuing across sources.
The waterfall joins request intervals without gaps between runs.
Each owner's run directory holds its `index_ttft.json` cache, and the current
run's `infer_ttft.json` applies to its own answers.
