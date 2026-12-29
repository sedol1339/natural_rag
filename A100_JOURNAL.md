# A100 BL experiments

Campaign started 2026-12-29 08:11 UTC from `d9ea7a63` on branch `a100`.
The session deadline is 2026-12-30 08:11 UTC. Use only the user-specified
A100-SXM4-80GB at `153.51.163.49`. **Leave the original runner and job 343
alone.** It runs on a different host. On the assigned host the most recent
pre-existing job exited 0 at 21:37 UTC on Dec 28, with no pending GPU work,
active job unit, Docker workload or runner lock at preflight.

## Measurement and budget

- Use `bl` (138 questions). Mean normalized rubric scores and median
  end-to-end TTFT are both over the 124 rubric questions. The dashboard
  requires at least 112 valid timings. TTFT starts at the engine request and
  ends at the first token of the last generation, including retrieval, tool
  rounds and queueing. It can count reasoning. Check missing values, tails,
  full latency and warm versus cold behavior. Treat small leads as estimates.
- Judge only with the existing default `haiku_5_5` (Claude Haiku 5.5, medium,
  standard BL 1,200-character trim, concurrency 1). Hard campaign cap **$5**
  including tiny tests. No paid pipeline models. Historical evaluations cost
  $0.039–0.044 per BL run. Check actual uncached usage from all new judge
  archives before submissions. Existing indexes can be reused, including
  historical paid summaries. Never rebuild a paid index.
- Preserve the original single-request vLLM configuration and GPU prefix
  caching unless an ablation is named. To avoid proxy answer replay, installed
  a temporary runtime systemd drop-in on the target for the 8100 model
  service using an empty LLM_PROXY_CACHE_PATH. This also suppresses cached
  embeddings and reranks. Historical timings can include intermediate cache
  hits, which can favor prior runs. No change to historical results or caches.
- All new configs get a `bl_tiny` check before full runs. Avoid graph engines.
  Report pre-existing results separately from measurements in this campaign.

## Starting Pareto frontier

Recomputed Dec 29 on the VPS from 52 eligible local nongraph runs. All
frontier points have 124 valid rubric-question timings. Two near-identical
timings at the fast end and several quality gaps are within sampling noise.

| Local preset | Configuration | Median seconds | Quality % |
|---|---|---:|---:|
| Qwen 3.6 35B | nocorpus | 0.0973 | 14.89 |
| Qwen 4 35B | nocorpus | 0.0979 | 18.92 |
| Qwen 4 35B | dense 128 | 0.1582 | 57.87 |
| Qwen 4 35B | dense | 0.3370 | 61.03 |
| Qwen 4 35B | longcontext post | 0.4237 | 74.59 |
| Qwen 4 35B | longcontext post thinking | 0.4290 | 80.45 |
| Qwen 4 35B | agentB dense+ thinking bm25 | 2.2700 | 82.82 |
| Qwen 4 35B | agentB dense+ thinking plus2 bm25 | 2.3377 | 83.43 |
| Qwen 4 35B | agentG thinking | 2.3972 | 84.18 |
| Qwen 4 35B | agentB dense+30 thinking bm25 | 4.0289 | 85.31 |

The warm 611k-token prompt often reuses 611,456 tokens. Four rubric questions
had no prefix reuse and took about 41–43 seconds to first token. The top
agent's +1.13 percentage point advantage over agentG had a paired question
bootstrap 95% interval of roughly −3.4 to +5.7 points.

## Hypotheses and work queue

1. Recover latency spent on 25 sequential reranker batches (historical
   median 1.16 s for top30). Fuse 100 candidates per source before choosing
   10 or 20 chunks without a reranker. Offline locator recall over 123 BL
   questions with evidence rose from 27.5% for dense to 32.9% and 44.3%
   respectively. These labels are used for diagnostics only.
2. Combine more selective evidence and thinking, and test compact fixed
   prefixes. Target the 0.43–2.27 s gap and a genuinely fast local path.
3. Compare a cheaper baseline (installed Qwen 3 30B 2507 Instruct BF16),
   smaller local models, and alternate MoE presets after comparable smokes.
   For high quality, improve evidence selection before agent follow-up.
4. Measure end-to-end effects of prefix reuse, warm prefill and local
   decoding changes separately. Do not equate faster decoding with earlier
   first tokens.

## Campaign results

Last checked 2026-12-29 08:32 UTC. Completed runs account for $0.0036998 in uncached Haiku charges, before any in-progress or failed evaluations.

Counts give answers / valid rubric TTFTs / scored questions. Times are seconds. Tiny quality is intentionally omitted because five questions only establish readiness.

### Tiny tests

| Job | Preset/config | Counts | TTFT p50 | USD | Commit |
|---:|---|---|---:|---:|---|
| 1 | Qwen 3 30B 2507 Instruct BF16/bm25 | 5/5/5 | 1.100 | 0.001249 | `a69f8a37` |
| 2 | Qwen 4 35B/bm25 | 5/5/5 | 0.342 | 0.001242 | `2654cb1b` |
| 3 | Qwen 4 35B/dense | 5/5/5 | 0.325 | 0.001208 | `efd28497` |

### Queue and exceptions

| Job | Dataset | Preset/config | State |
|---:|---|---|---|
| 4 | bl_tiny | Qwen 4 35B/longcontext plain thinking | running, infer |
| 5 | bl_tiny | Qwen 4 35B/longcontext prose thinking | queued, waiting |
| 6 | bl_tiny | Qwen 4 35B/longcontext prose 128 thinking | queued, waiting |
| 7 | bl | Qwen 4 35B/bm25 | queued, waiting |
| 8 | bl_tiny | Qwen 4 35B/longcontext prose bm25 thinking | queued, waiting |

## Log

- 08:12–08:18 UTC. Confirmed the correct GPU and mounted disk. The original
  runner lists two hosts. Its service and state remain unchanged. Created
  isolated state, loopback listener and judge port. The session disallows
  explicit permission-escalation flags, and already grants full access.
  A stale test assertion expected the original launch arguments. Corrected
  it and passed 51 runner tests and the runner dashboard suite. Deployed
  branch-aware runner commit `a69f8a37`. Existing `oleg` remains intact.
- 08:15 UTC. Began retrieving Qwen/Qwen4-35B-A3B-FP8 pinned at
  `96ea0a8503cae69ab63ba4710bce595e50d2998e` to the project model disk.
  Original free space 166 GB. This checkpoint was absent despite historical
  runs. The custom vLLM 0.36 packages and base 0.34 environment are present.
- 08:19 UTC. Isolated job 1 runs Qwen 3 30B 2507 Instruct BF16 / bm25 on
  bl_tiny while the download finishes. Next, smoke Qwen 4 BM25 and dense to
  provide tiny indexes, then test direct RRF. Spending at first launch $0.

## Resume safely

Run from the repository root on the VPS. The private control helper and
credentials are in the ignored `local/campaign/` directory on this machine.
Always inspect the state before starting anything. The queue handles
deployments, locks, Docker, copying whole results to the VPS and evaluation.
No force push, no confirmed replacement, no deletions of prior results.

```bash
git status --short --branch
.venv/bin/python local/campaign/control.py status
.venv/bin/python local/campaign/control.py ledger
journalctl --user -u natural-rag-a100-campaign -n 10
tail -F local/campaign/state/1.log
ssh -i ~/.ssh/ir_rsa oleg@153.51.163.49 'nvidia-smi; df -h / /mnt/rag-data'
```

If the isolated service has stopped, first check the queue, remote lock and
unit history. Use the same state and ports to recover unfinished work.

```bash
systemd-run --user --unit=natural-rag-a100-campaign --property=WorkingDirectory="$PWD" \
  --setenv=RUNNER_JUDGE_PROXY_PORT=18160 --setenv=PYTHONUNBUFFERED=1 --collect \
  "$PWD/.venv/bin/python" -m runs.runner --env-file local/campaign/.env \
  --state-dir local/campaign/state --listen 127.0.0.1
.venv/bin/python local/campaign/control.py inspect bl_tiny 'Qwen 4 35B' bm25
```

Use `submit DATASET PRESET CONFIG` instead of `inspect` for a new job after
checking output paths and compatible manifest hashes on both machines.
Use `resume` only for this campaign's failed runs. Do not touch the main
queue. The existing user edit at the end of `engines/dashboard_metainfo.yaml`
must stay out of commits. Stage only new entries. At campaign end remove
only our temporary `90-a100-research.conf` runtime drop-in from the target
and reload the user manager after the last job finishes. Stop only our own
isolated service and proxy when idle.
