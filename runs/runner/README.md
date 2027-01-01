# A100 experiment queue

## Setup on the VPS

Run these commands from the repository root.

```bash
uv sync --locked --extra runner --extra judge --inexact
test -e runs/runner/.env || install -m 600 runs/runner/.env.example runs/runner/.env
.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))'
```

Set `DASHBOARD_KEY` to the random key and `A100_IPS` to a comma-separated
list of A100 addresses. Git ignores `runs/runner/.env`. Use `SSH_USER` and
`SSH_KEY` for an account with access to Docker and user systemd.
The judge runs only on the VPS. Set `OPENROUTER_KEY=...` in
`~/.config/natural-rag/openrouter.env` on the VPS and set the file permissions
to `0600`. The runner reads the key again before each evaluation. The judge
uses a separate local model proxy at `127.0.0.1:8111` with the project's shared
SQLite cache.

The queue uses `default_judge` from [dashboard_metainfo.yaml](../../engines/dashboard_metainfo.yaml).
Restart the runner after editing that setting or [judge_presets.yaml](../../engines/judge_presets.yaml).
The dashboard shows completion for the default judge. To override the judge
for one job, pass an optional `judge` key to `POST /api/jobs`, e.g.
`{"dataset":"bl","preset":"Qwen 4 35B","config":"oracle_ND","judge":"haiku_5_5_no_trim"}`.
The worker checks the selected judge's completion marker. Pass the same
key when resuming that evaluation through the API.
To run another judge on saved answers, activate the project environment,
export `OPENROUTER_KEY` and use the VPS evaluation script while the VPS
worker is idle. This example uses paid API calls.

```bash
bash runs/runner/evaluate.sh bl nocorpus 'Claude Opus 5.6/nocorpus' \
  'generated/bl/Claude Opus 5.6/nocorpus' haiku_5_5_no_trim
```

The optional fifth argument is the technical judge key. Verdicts and logs
go to `evals/<judge>/` and `requests/evaluate/<judge>/` inside the run.
Rerunning a judge preserves the other judges' files. Select `None` to queue `reference_answer` and
`Qwen 3.6 35B` to queue `oracle`, `oracle_ND` or `oracle_docs`. All four use the [nocorpus image](../../engines/nocorpus/README.md#dataset-baselines).
The compatibility command `bash runs/reference_answer.sh None bl astra_6_3`
runs inference in Docker and then calls the paid judge.

Before adding an A100, verify SSH connectivity and its host key. The runner
enforces strict host key checking against `known_hosts`. The VPS needs write
access to the Git origin.

```bash
systemctl --user enable --now "$PWD/runs/runner/natural-rag-runner.service"
journalctl --user -fu natural-rag-runner
```

To start the runner in a terminal, use `.venv/bin/python -m runs.runner`.
Only one process can run at a time. The service listens on `0.0.0.0:8052`.
Enter the key on the sign-in page. The tab stores the key in `sessionStorage`
and sends it in the `Authorization` header. HTTP transmits it in plaintext.
To connect over a secure channel, use HTTPS on a reverse proxy or run
`ssh -L 8052:127.0.0.1:8052 oleg@VPS` and visit the [local address](http://127.0.0.1:8052/).

The runner reloads the IP list automatically. A removed address stops
receiving new jobs. Change IP addresses between runs because an active job
keeps its original address. After changing the key, port, or runner code, run
`systemctl --user restart natural-rag-runner`. Enable linger on both machines
so user systemd services keep running after you log out of SSH.

## A100 setup

- Keep the repository at `~/workdir/natural_rag` on a clean `oleg` branch
  with access to origin. Install Git, rsync, flock, Docker, uv, NVIDIA drivers,
  and vLLM at `~/.local/bin/vllm`. Put the models in `/mnt/rag-data/models`.
- Set up `natural-rag-models@8100.service` and `natural-rag-proxy.service`.
  Use the [model service template](../../natural_rag/serve_models/natural-rag-models@.service).
  If you installed the service before the packages were merged, update the
  template in `~/.config/systemd/user/` and run `systemctl --user daemon-reload`.
  `ExecStart` must run the `natural_rag.serve_models` module. The runner
  restarts the model service before an experiment. Reserve the entire server
  for the queue so that this restart does not interrupt manual experiments.
- For configs that use OpenRouter during indexing or inference, set
  `export OPENROUTER_KEY=...` in `~/.config/natural-rag/openrouter.env` on
  the A100. OpenRouter routes use `http://127.0.0.1:17890` by default.
  The local client connects directly to the model proxy.
- Verify that the data disk is mounted and the dataset directory is
  accessible. `generated/bl_medium` can be a symlink to the data disk.

## Running experiments

The default dataset is `bl`. Select a dataset and a model preset, then click **Start** beside a config. The runner
reads the completion flags for indexes, answers, and evaluations from
`generated/<dataset>/<model_preset>/<config>/` on the VPS. A full experiment includes paid
Luna evaluation. Check `bl_tiny` before a larger run. Open a row in the queue
to see its stages and log. The log shows engine output during indexing and
inference. The queue keeps running after you close the page.

**Cancel** removes a queued job or stops the current stage and cancels all
remaining stages. Completed stages stay green. You can **Resume** from the
index or answers after they have been copied to the VPS. Cancelling evaluation
preserves the answers. When you resume, the judge starts again from the first
question. A confirmed rerun deletes previous results, and cancellation cannot
restore them.

The row shows **Cancelling…** while the runner stops processes. The server and
config stay busy. The cancellation request survives a runner restart. If SSH
disconnects, the runner waits to reconnect to the A100. If the server is gone,
use **Mark as failed** as described below.

Each idle server takes the first eligible job. The queue accepts one active job per
dataset, model preset and config. `USE_INDEX` requires completed indexes on
the VPS. The runner checks `index/.done` and the manifest for each owner.
Before a run, the runner copies indexes from the VPS to the idle A100 if
they are missing on the A100 or their manifests differ. It reuses completed
indexes with matching manifests. Define the array on one line in the config,
for example
`USE_INDEX=('dense:/index' bm25:/bm25 llms:/llms)`.
A blue dot in the **Index** column means at least one index is unavailable.
Hover over it to see which indexes are missing. A blue check mark means all
shared indexes for inference are ready. See [shared indexes](../../engines/shared/README.md).

The authenticated `POST /api/jobs` endpoint accepts optional `host` and
`branch` fields alongside `dataset`, `preset`, and `config`. Set `host`
to a configured A100 address to reserve that server for the GPU stages,
even while it is offline. Set `branch` with `host` to deploy the checked-out
VPS branch. Commit tracked changes before submitting. The queue pins its
commit at submission and uses it even if the VPS checkout later changes.
The VPS checks for tracked changes again before pushing.
Both fields can be omitted for the regular dashboard workflow.

This request runs the `bm25` config on a specific A100 using a checked-out
research branch. Send it with the usual bearer token.

```json
{"dataset":"bl_tiny","preset":"Qwen 4 35B","config":"bm25","host":"192.0.2.10","branch":"autoresearch"}
```

### Reusing indexes across presets

Manual runs take the same two choices. The dataset is optional.

```bash
runs/all_experiments.sh 'dense' 'Qwen 3.6 35B' bl_tiny
runs/all_experiments.sh 'dense' 'Astra 6.3' bl_tiny
```

The second run can reuse the first vector index. Only the embedder matters
for this build. Graph indexes can also require the same indexing LLM, and
ROCsub requires both indexing LLMs. The runner compares the builder's
enabled indexing roles in [the preset catalog](../../engines/model_presets.yaml).
Inference and reranking models do not affect this decision.

A completed local build stays with its owner. For shared runs, the runner
keeps a previously recorded compatible owner when available. Otherwise it
checks the selected preset and then the other presets in catalog order.
Each line of `use_index.txt` identifies a direct owner as `preset/config`.
The queue pins these choices and verifies the manifests before use on the
A100. Graph engines that need write access to a reused build get a temporary
copy. Deletion confirmation includes affected runs across all presets.

The state API accepts `?dataset=bl&preset=Astra%206.3`. Send separate
`dataset`, `preset` and `config` fields to start or delete a run. Queue
history stores the pair as `preset/config` in the existing config column.
Legacy jobs remain visible. Copies from the old directory layout cannot be
retried through the new queue.

For answers without a judge, send `"infer_only":true` in `POST /api/jobs`
and omit `judge`. The runner builds or reuses the index, publishes the answers
to the VPS and marks the job done. Pass the same flag with `"resume":true`
to continue after indexing. A config declaring `INFER_ONLY=1` requires the flag.

Registered offline datasets such as `musique_ans` accept these submissions
through the API, including any index-only prerequisites. Prepare the registered
dataset path on every eligible A100 before submitting because the runner only
copies indexes and results. Prepare the same data on the VPS for offline scoring.
See [MuSiQue-Ans setup and scoring](../../prepare_dataset/musique_ans.md).

### Building an index from other indexes

If an engine uses input indexes only during its build, set the following in
its config.

```bash
USE_INDEX=(plain:/index roc:/roc)
REPLACE_INDEX=1
```

| State | Index column | Available action |
|---|---|---|
| The config has no index of its own and some inputs are missing | Blue dot | The build is blocked |
| All inputs are ready and the config has no index of its own | Dash | Start the build |
| The config's own index has been copied to the VPS | Green check mark | Resume inference or evaluation even if build inputs are missing |

Deleting or rebuilding `plain` or `roc` preserves the derived index, answers,
and evaluations. Rebuilding the derived index requires all input indexes
again. Other configs can reference the derived index's owner in `USE_INDEX`.

## Results dashboards

Click **Results dashboards** in the runner header. Each dataset has a
**Start** or **Restart** button and an **Open dashboard** link. The link becomes
available at startup and opens results in a new tab. Refresh the dashboard page
to reload results. Once running, the dashboard is accessible to anyone with
the direct link `/dashboards/<dataset>/`. Starting and restarting dashboards
requires the runner access key.

Each dataset uses a separate user service, `natural-rag-results-<dataset>.service`.
The runner serves it at the same address. You can run multiple dashboards and
restart each one independently. The experiment queue keeps running. Use
`journalctl --user -u natural-rag-results-bl_medium.service` for diagnostics.

## Deleting results and resuming

Click **×** for the config and confirm your choice. The runner deletes the
files on the VPS, including request logs for the selected stages.
Deleting evaluation removes the verdicts and logs of all judges. Copies on
an A100 are replaced the next time the config runs on the selected server.
Click **Resume** to run the remaining stages.

| What to delete | What stays on the VPS | Where the run resumes |
|---|---|---|
| Evaluation only | Index and answers | Judge on the VPS, with no SSH or GPU required |
| Inference and evaluation | Index | Copy the index to the A100 and run inference using the saved index |
| Everything | Nothing | Start with indexing or reuse a completed shared index |

Deleting a dependent config preserves the base index. When deleting the base
(**Everything, including the index**) or rebuilding it (**Rerun**), the runner
lists which other configs for the same dataset will lose their answers,
evaluations, and logs for those stages on the VPS. The list accounts for
`use_index.txt`, the config, and existing links to the index, including links
from old runs. Deleting only the base config's evaluation or inference leaves
its dependent configs intact.

The runner blocks deletion while the base or a dependent config has a running
or queued job. Before reindexing, the runner checks the confirmed list again.
If new dependent results have appeared, the job stops before deleting files.
The runner deletes dependent results first and then the base, preserving the
list of sources. After rebuilding the base, click **Resume** for dependent
configs to rerun inference and evaluation. Jobs from older runs cannot copy
back deleted results. Deleting results leaves the shared request cache intact.

## Queue and recovery

1. When assigning a job, the VPS pushes its selected commit to the deployment
   branch on origin. Regular jobs record HEAD of the VPS `oleg` branch at
   assignment. A systemd service starts on the A100 with the `.git/ya.lock`
   lock. It switches to the deployment branch in a clean checkout and updates
   by fast-forward only. A local branch ahead of, or diverged from, the
   selected commit causes the deployment to fail.
2. After checking the image and cleaning the directory, the first service
   runs `runs/all_experiments.sh` with `RUNNER_INDEX_ONLY=1`. When indexing
   completes, it shuts down the engine and closes the stores. The proxy
   keeps the models loaded for inference.
3. **Copy index** transfers the directory containing the index and logs
   to the VPS with `rsync -a`. The runner verifies the run ID and checks
   `index/.done` or `use_index.txt`. For `use_index.txt`, it verifies each
   manifest. With `INDEX_ONLY=1`, the job is complete. Otherwise, a second
   service starts on the same A100.
4. **Inference** opens the built index on the A100. If this stage fails,
   the index remains on the VPS. Click **Resume** to rerun inference and
   skip indexing and **Copy index**.
5. **Copy answers** updates the experiment directory on the VPS. The runner
   uses `rsync --link-dest` to skip retransmitting unchanged index files. The
   previous index stays in place until the runner verifies `answers/.done`.
   Each transfer can be attempted three times. If that stage fails, click
   **Retry copy**. The retry uses the original A100.
6. After the answers are copied, the A100 takes the next job. One worker on
   the VPS evaluates answers with the default judge in sequence. The same job shows
   the evaluation log and progress. If evaluation stops, for example because
   the OpenRouter balance runs out, fix the cause and click **Resume**.
   Evaluation starts again from the first question. Matching requests may
   use the cache. OpenRouter calls from the engines still require funds.

Experiments have no overall time limit. If SSH disconnects, the runner waits
for it to reconnect. If the server is gone, click **Mark as failed** in the
job's row for the unreachable A100 and confirm. The button is also available
after restarting the runner if the active job's address was removed from
`A100_IPS`. If the connection has already recovered, the runner rejects the
action.

The job changes to **Failed** and releases the config. The A100 process may
continue running and consuming resources. The queue will reject its results
even if the connection recovers. The VPS keeps its data. Click **Resume** to
use the saved index or answers, or **Start** if there is no index. Configs
that share an index require completed input indexes on the VPS.

After a restart, the runner resumes reading logs from active remote services
or restarts unfinished evaluation on the VPS. The logs and SQLite database
are in `runs/runner/state/`. To follow a single run, use
`tail -F runs/runner/state/1.log`. Remote logs are in
`~/.local/state/natural-rag-runner/<token>-index/` for indexing and
`~/.local/state/natural-rag-runner/<token>/` for inference.

Run the runner tests without a GPU or API with
`.venv/bin/python -m unittest runs.runner.test_runner`.
Run `node runs/runner/test_dashboard.mjs` to test the dashboard. The test uses
`jsdom` from the dependencies in `natural_rag/dashboard/frontend/`.

### Opt-in warm Qwen4 Dense models

An operator can enable warm reuse on a runner host by creating the empty file
`~/.config/natural-rag/warm-qwen4-dense`. It applies to inference from ready
indexes for the Qwen 4 35B preset and shared Dense configs marked
`WARM_QWEN4_DENSE=1`. The marked configs use local Qwen4 and GTE.
On a fresh run, the shared index checkpoint can preserve the model service
for the continuation with the same job and commit. Resuming at inference
uses the same warm preflight.

The proxy can retain the two backend processes for up to ten minutes after
successful inference. Reuse requires a different job and archive path, the same
deployed commit, the same resolved model specs and installed runtime snapshot
metadata, and healthy backends. A failed preflight restarts the usual model
service before any inference. Remove the flag to return to the default cold
lifecycle at the next deployment.

Each opted-in job uses a fresh vLLM prefix-cache salt on forwarded Qwen4 chat
requests. The salt stays stable within that job. Proxy response replay keeps its
existing cache key and logging semantics. Use the existing response-cache
configuration when measuring backend latency. Confirm backend process reuse and
prefix-cache isolation with two distinct ready-index runs before collecting
warm-start measurements.
