# BL quality and TTFT research journal

## 2026-12-30 — Baseline and first experiments

The checked-in `bl` benchmark has 138 questions, of which 124 have rubrics. I compared completed inference and default Haiku 5.5 evaluations from 55 Qwen 3.6 35B runs and 17 Qwen 4 35B runs. Quality is the dashboard mean over the 124 rubric questions. TTFT is the end-to-end median from the dashboard's final-call timing calculation. All points below have timing for all 124 rubric questions.

| Model preset | Configuration | Mean quality | Median TTFT, s |
| --- | --- | ---: | ---: |
| Qwen 3.6 35B | `nocorpus` | 0.14892 | 0.097 |
| Qwen 4 35B | `nocorpus` | 0.18925 | 0.098 |
| Qwen 4 35B | `dense 128` | 0.57875 | 0.158 |
| Qwen 4 35B | `dense` | 0.61026 | 0.337 |
| Qwen 4 35B | `longcontext post` | 0.74591 | 0.424 |
| Qwen 4 35B | `longcontext post thinking` | 0.80453 | 0.429 |
| Qwen 4 35B | `agentB dense+ thinking bm25` | 0.82823 | 2.270 |
| Qwen 4 35B | `agentB dense+ thinking plus2 bm25` | 0.83431 | 2.338 |
| Qwen 4 35B | `agentG thinking` | 0.84175 | 2.397 |
| Qwen 4 35B | `agentB dense+30 thinking bm25` | 0.85308 | 4.029 |

Qwen 4 `longcontext post thinking` reused 611,456 prompt tokens at the median. The first question in that run had zero reused prompt tokens and took 41.67 s to the first token. The second took 0.45 s. The median time to the complete answer was 3.38 s. Qwen 4 `dense` reused zero prompt tokens at the median and its median time to the complete answer was 1.50 s. Both runs had zero final-call response cache hits in the proxy archives. Interpret the long-context point as performance with a warmed shared corpus and report cold and warm times separately in future long-context comparisons.

The target host `153.51.163.49` has one A100-SXM4 with 80 GiB and installed weights for Qwen 4 35B FP8 and Qwen3 30B Instruct BF16. The initial SSH checks timed out through the configured jump host and directly. SSH and GPU checks passed after the operator started the machine.

First hypotheses and planned runs:

1. Enable Qwen 4 thinking with the existing 512-token, top-10 dense retrieval pipeline. The historical long-context pair gained 5.86 quality points with thinking. A gain under short retrieved context could improve the low-latency frontier. Compare to Qwen 4 `dense` and record time to the complete answer alongside TTFT.
2. Compare Qwen3 30B Instruct BF16 with Qwen 4 using that same dense pipeline. Both local weights are available on the target A100. Holding retrieval fixed isolates the effect of replacing the answer model on quality and latency.

Both candidates first use `bl_tiny`, then run on `bl` if the smoke tests validate model startup, reuse of the dense index, uncached inference timing and Haiku evaluation. No new graph indexes are needed. Plan for up to 0.3 GPU-hours for the two smokes and roughly 0.3–1 GPU-hour for the first two full runs, depending on model startup and reasoning length. The main risks are concurrent model memory reservations and long reasoning responses.

## 2026-12-30 — Smoke results and first full runs

Both smokes completed on `153.51.163.49` at revision `607d28e2` using `bl_tiny/Qwen 4 35B/dense` as their index owner. Each produced five answers with valid TTFT and zero final-call response cache hits. Haiku 5.5 completed all five verdicts for each run.

| Runner job | Model and configuration | Mean quality | Median TTFT, s | Median answer readiness, s |
| --- | --- | ---: | ---: | ---: |
| Historical | Qwen 4 35B `dense` | 1.00 | 0.325 | 1.159 |
| 358 | Qwen 4 35B `dense thinking` | 1.00 | 0.319 | 2.160 |
| 359 | Qwen3 30B Instruct BF16 `dense` | 0.80 | 0.338 | 1.194 |

Job 358 generated 20–129 reasoning tokens per answer. First-query TTFT was 1.167 s for job 358 and 1.181 s for job 359. These five questions validate the pipeline and show the difference between first-token and full-answer latency. The historical full `bl` Qwen 4 `dense` baseline ran on `153.51.191.81`, so a same-host control is needed to interpret small latency differences.

Submitted full `bl` runs 360 (Qwen 4 `dense thinking`) and 361 (Qwen3 30B Instruct BF16 `dense`). Both target `153.51.163.49` and reuse `bl/Qwen 3.6 35B/dense`. The runner tracks their logs in `runs/runner/state/360.log` and `runs/runner/state/361.log`.

For follow-up, the 128-token dense index is the next short-context test for thinking. Over the 123 rubric questions with annotated documents, `dense 128` retrieved at least one annotated document for 118 questions, compared with 116 for `dense`. Average annotated-document recall was 0.291 and 0.325 respectively. These counts measure document coverage. To diagnose errors, inspect whether the retrieved spans contain the facts required by the rubric.

## 2026-12-30 — Full BL results and closeout

Jobs 360 and 361 completed inference, copied the results to the VPS, and finished the default Haiku 5.5 evaluation at 18:54:44 and 19:02:19 UTC respectively. Both ran on `153.51.163.49` at revision `607d28e2` and reused `bl/Qwen 3.6 35B/dense`. Each saved 138 answers and 124 verdicts. The dashboard found valid TTFT and answer-readiness timestamps for all 124 rubric questions. The 138 final generation records from each run had zero response cache hits.

| Runner job | Model and configuration | Mean quality | TTFT p50 / p90, s | Answer readiness p50 / p90, s |
| --- | --- | ---: | ---: | ---: |
| Historical | Qwen 4 35B `dense` | 0.61026 | 0.337 / 0.370 | 1.483 / 2.026 |
| 360 | Qwen 4 35B `dense thinking` | 0.67337 | 0.330 / 0.363 | 2.613 / 4.172 |
| 361 | Qwen3 30B Instruct BF16 `dense` | 0.55885 | 0.353 / 0.387 | 1.692 / 2.310 |

Against historical Qwen 4 `dense`, `dense thinking` gained 6.31 quality points. Its rubric scores improved on 17 questions, tied on 100, and declined on 7. It adds a point to the observed quality/TTFT frontier around 0.33 s, with median time to the full answer increasing by 1.13 s. The historical control ran on `153.51.191.81`, so the 6.5 ms median TTFT difference cannot be attributed to thinking. TTFT can include a reasoning or control token.

Qwen3 30B Instruct lost 5.14 quality points relative to historical Qwen 4 `dense` and had higher observed median TTFT. Its rubric scores improved on 10 questions, tied on 88, and declined on 26. The Qwen3 run falls outside the observed frontier.

The two `bl_tiny` smokes and the two full `bl` runs all finished. The same-host Qwen 4 non-thinking control and the 128-token thinking variant remained proposals at closeout.

## 2026-12-30 — Same-host control and shorter passages

Resumed with two questions. Does 512-token dense thinking retain its quality gain against a same-host non-thinking control, and how much quality can thinking recover with 128-token passages? Commits `29cc33f1` and `809262eb` add fresh result paths for `dense control`, `dense 128 thinking`, and `dense thinking repeat`. The full 512-token pair uses `bl/Qwen 3.6 35B/dense`, the same index as job 360. The full 128-token candidate uses the ready `bl/Qwen 3.6 35B/dense 128` index. The runner tests passed (51 tests).

SSH initially timed out both directly and through the configured jump host. The operator started `153.51.191.81`, after which SSH and the A100 checks passed. Job 360 recorded no final-generation cache hits but did not log query embeddings. The new pair uses the same proxy configuration with the response cache disabled for both arms, including query embeddings. The comparison will report TTFT and time to the complete answer at p50 and p90.

Runner jobs 362 and 363 started the `bl_tiny` checks. Job 363 builds the prerequisite dense 128 index because no compatible smoke index was present on the VPS or GPU host. Both jobs target `153.51.163.49` on `autoresearch`.

A read-only inspection of the GPU host's pre-existing proxy cache found entries predating job 360 for all 138 reconstructed query-embedding keys. This supports a warmed embedding-cache interpretation for job 360. The new comparison keeps response replay disabled in both arms. The existing cache database stays available for restoration after the series.

Job 362 scored all five smoke questions at 1.00, with TTFT p50 of 0.326 s and answer readiness p50 of 1.355 s. Job 363 built and copied the 128-token smoke index, scored 0.80, and had TTFT and answer-readiness medians of 0.144 s and 1.220 s. The full 512-token pair is jobs 364 and 365. Job 366 smokes `dense 128 thinking` with the new index.

The next short-context comparison tests `dense 128 thinking top20` and `dense thinking top5` (commit `c019ef5d`). Each has a nominal passage budget of 2,560 tokens. Actual Qwen prompt lengths will also reflect titles, framing, short chunks, and tokenizer differences. Both reuse existing full-BL indexes.

For the high-quality end, historical `agentB dense+30 thinking bm25` and `agentB dense+ thinking plus2 bm25` scored 0.8531 and 0.8343. Their median TTFT was 4.029 and 2.338 s. Median rerank time was 1.131 and 0.010 s, with `plus2` replaying 984 of 992 reranker requests. Median time in preliminary LLM calls was 2.664 and 2.092 s. The first 20 original `top30` passages retain at least one annotated document for all 123 rubric questions with annotated documents. Average annotated-document recall moves from 0.610 to 0.541. Questions with more sequential LLM rounds in `top30` account for 1.47 of the aggregate 1.88 quality points of improvement. The trace comparison is observational. Commit `13ff3875` prepares a fresh top-30 control and a top-20 arm with the same 100 rerank candidates and the same agent policy. A matched run will test whether a smaller initial context saves prefill time or leads the agent to compensate with extra search rounds.

## 2026-12-31 — Matched 512-token pair completed

Jobs 364 and 365 completed all 138 answers and 124 Haiku 5.5 verdicts on the same A100. Response replay was disabled in both arms. Question order and retrieved contexts matched across both arms (contexts checked for all 124 rubric questions).

| Job | Qwen 4 35B configuration | Mean quality | TTFT p50 / p90, s | Answer readiness p50 / p90, s |
| --- | --- | ---: | ---: | ---: |
| 364 | `dense control` | 0.59910 | 0.335 / 0.368 | 1.474 / 2.018 |
| 365 | `dense thinking repeat` | 0.67203 | 0.334 / 0.366 | 2.692 / 4.144 |

Thinking gained 7.29 quality points, with 20 improvements, 95 ties, and 9 declines. The paired question bootstrap 95% interval was +1.72 to +13.22 points. The median paired TTFT shift was −0.44 ms, and the median paired time to the complete answer increased by 1.133 s. TTFT measures the first generated token, including reasoning tokens. Baseline pre-generation time was 20.0 ms at the median, compared with 13.2 ms in job 360 with warmed embedding keys.

Job 366 failed at deployment because changes to the tracked checkout were in progress. Job 367 retried after the checkout was committed. It completed all five `bl_tiny` answers and verdicts at quality 1.00, TTFT p50/p90 0.143/0.519 s and answer readiness p50/p90 1.938/2.818 s. The usage window reset before the full 128-token and top-k runs were submitted.

Commit `b7c3fb77` prepares a same-prompt `longcontext post thinking repeat` and `longcontext post thinking dense 128`. The hybrid adds four retrieved fragments before the question while preserving the static corpus prefix. The A100 startup log confirms Qwen 4 at 0.85 GPU memory fraction with 1,413,484 tokens of KV capacity and a 1,048,576-token configured context limit. Both arms use that setting. The two full runs share the existing `plain` and `llms` indexes. The smokes first need a `bl_tiny` `llms` index under `Qwen 4 35B local guide`. The 38 shared and 51 runner tests passed. Longcontext jobs have not started.

## 2026-12-31 — Short-context limits and parallel GPU hosts

Full BL job 368, `dense 128 thinking`, scored 0.57579 with valid timings and evaluations for all 124 rubric questions. TTFT p50/p90 was 0.154/0.160 s, and answer readiness was 2.248/3.598 s. The median and p90 prompt lengths were 1,800 and 1,850 tokens. The historical other-host `dense 128` scored 0.57875. The paired quality difference was −0.30 points (95% interval −5.36 to +4.70), with 8 improvements, 108 ties, and 8 declines and identical retrieved contents on all 124 rubric questions. The median paired time to completion increased by 0.971 s. The smokes for the larger short-passage budget began with job 369, which scored 1.00 and had 3,391/3,419 prompt tokens at p50/p90. Full top-20 job 376 was queued after it passed.

The operator authorized the second, identical A100 at `153.51.191.81` for Qwen 4 during this session only. Its proxy already had response replay disabled. Unstarted agent smoke jobs 371/372 were moved to it as 373/374. Job 370 stopped before deployment because another runner had pushed a descendant of its pinned commit to `origin/autoresearch`. Job 375 resubmitted the same smoke at the current revision. The first longcontext guide launch needs a runner process restart to load its new preset. Defer restart until deployment and evaluation are idle, since the current service stops active VPS evaluation subprocesses during restart.
