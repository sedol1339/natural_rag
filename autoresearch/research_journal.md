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

## 2026-12-30 UTC — Expanded dense retrieval and additional launches

Date correction for the previous two headings: these runs took place on December 30 UTC. Both target machines report A100-SXM4-80GB and driver 580.196.07. Their recorded Qwen 4 inference startup settings agree: GPU memory fraction 0.85, 28.37 GiB KV cache with 1,413,484 token slots, context limit 1,048,576, one active sequence, batch limit 8,192, prefix caching enabled, and engram CPU offload. Record the host for each run. Both proxies had response replay disabled during this round.

Full job 376, `dense 128 thinking top20`, scored 0.67121. TTFT p50/p90 was 0.239/0.249 s and answer readiness was 2.523/3.817 s. Prompt usage was 3,357/3,457 tokens. Compared to `128 thinking` top-10, the paired quality difference was +9.54 points (95% interval +3.06 to +15.97), with 32 improvements, 84 ties, and 8 declines. Paired median TTFT rose 84.8 ms and answer readiness rose 0.222 s. Compared to `512 thinking` top-10, quality changed by −0.08 points (95% interval −6.98 to +6.75), with 24 improvements, 78 ties, and 22 declines. Paired median TTFT fell 95.9 ms and readiness fell 0.173 s. Both comparisons use the same host and response replay setting. The `512 thinking` top-5 smoke passed in 375, with its full run in job 377.

Agent top-30 and top-20 smokes 373/374 completed 5/5 answers and verdicts on the secondary A100. TTFT p50/p90 was 3.106/4.256 s and 2.503/4.373 s, with median final prompt lengths 19,491 and 14,104 tokens. Full jobs 381/384 both target the secondary A100. Job 378 built and copied `llms` for `bl_tiny` with the local Qwen 4 guide preset after a guarded catalog reload. Longcontext smokes 379/380 both scored 1.00, reused 17,408 prefix tokens after warmup, and shared 66,919 bytes of the first prompt content. Their cold TTFT was 1.673/1.722 s, and warm median TTFT was 0.112/0.121 s. Full longcontext control and hybrid are jobs 382/383, pinned to the primary A100.

Commit `577576d3` fixes the runner push race after verifying that a rejected pinned SHA already exists in the authoritative branch history. It passed 53 runner tests and is loaded after a guarded service reload. Commit `6d2e46e4` adds `dense 128 thinking neighbors`, which retains the first ten hits and fills the remaining slots from adjacent chunks of the first five hits, deduplicating within the same document before filling from the normal ranking. The original prompt format and index are reused. The 38 shared and 6 Dense API tests passed. The candidate tests whether nearby facts and definitions help more than additional independently ranked passages.

Job 377, `dense thinking top5`, scored 0.60092 with TTFT p50/p90 0.200/0.218 s, readiness 2.494/3.729 s, and prompt usage 2,713/3,056 tokens. Compared to `128 thinking top20`, paired quality fell 7.03 points (95% interval −13.24 to −0.85), TTFT fell 40.4 ms, and readiness fell 0.126 s. Compared to `512 thinking` top-10, the quality difference was −7.11 points (95% interval −12.51 to −1.88) and TTFT fell 137.9 ms. It fills an intermediate latency position on the observed frontier.

An offline coverage check used the dashboard's matcher to resolve 1,777 annotated `loc` ranges from 123 questions. The counts of questions with at least one referenced document were 116, 118, 119, and 108 for 512×10, 128×10, 128×20, and 512×5. The corresponding counts of questions with a complete `loc` within one passage were 104, 68, 82, and 94. Interval union within each document gave 341, 151, 256, and 224 complete covered ranges. The coverage measure is stricter than fact availability, including 1,053 annotations with gap markers. Offline neighbor selection on the 128×20 results gained 12 and displaced 22 complete ranges, and introduced the first complete range on 1 question while removing the last on 7. Job 385 tests the neighbor pipeline on tiny. For the next retrieval comparison, commit `68e8b8e9` adds a CPU BM25 index with the same 128/64 windows and a 15-dense plus 5-unique-BM25 arm. BM25 and dense searches currently execute sequentially, and the hybrid will use the same prompt format and passage count as the dense control.

An audit over all 138 questions found reranker replay in 1,104/1,104 historical `agentB dense+ thinking bm25` calls and 1,096/1,104 historical `plus2` reranker calls. All 408 and 418 generation requests respectively reached the backend. `agentG thinking` and `agentB dense+30 thinking bm25` omit the cache flag, but their recorded requests reached upstream. Historical longcontext controls had no proxy replay and both used vLLM prefix reuse (134/138 generations, median 611,456 tokens). Treat the two cached reranker points as warm-response-cache observations and report the longcontext warm-prefix regime separately from the cold start. Commit `637764b4` adds a fresh `plus2` replica for the no-response-replay regime. Commit `708bf9c5` adds 128×10 and 128×20 non-thinking controls for the same-session comparison.

## 2026-12-30 UTC — Longcontext control and shutdown preparation

Job 382, fresh `longcontext post thinking repeat`, scored 0.840948. Compared to the historical control, the paired quality difference was +3.64 points (95% interval −2.07 to +9.43, 17 improvements, 95 ties, 12 declines). The first request had TTFT 43.019 s and readiness 44.848 s. The remaining 137 requests reused 611,456 prefix tokens each, with TTFT p50/p90 0.424/0.430 s and readiness 3.330/4.796 s. There was no response replay. For the first 10 and 100 requests, mean TTFT was 4.693/0.851 s, mean readiness was 7.819/4.135 s, and elapsed time was 78.590/417.777 s. The warmed result is a separate deployment regime from a fresh corpus per request.

The operator asked to drain ongoing jobs and cancel unstarted work before powering off both hosts. Runner cancelled jobs 385–389 without starting them: dense neighbors, the two non-thinking 128 smokes, the tiny 128-token BM25 index build, and the fresh plus2 smoke. Jobs 381, 383, and 384 had already started. They were left to finish synchronization and normal Haiku evaluation. No new experiments were submitted after the request.

Job 383, `longcontext post thinking dense 128`, scored 0.821718, a paired difference of −1.92 points versus job 382 (95% interval −7.18 to +3.28, 10 improvements, 97 ties, 17 declines). Cold TTFT/readiness were 43.101/45.412 s. Warm TTFT p50/p90 was 0.479/0.494 s and readiness was 2.992/4.675 s. The median paired shifts were +54.62 ms TTFT and −0.133 s readiness. No response replay was observed. Both arms reused 611,456 prefix tokens on all 137 warm questions, and their first prompts had 2,127,745 matching prefix bytes. The hybrid first 10/100 requests took 78.081/382.737 s wall time, with mean TTFT 4.753/0.906 s and mean readiness 7.768/3.785 s. With lower observed quality and higher TTFT, this hybrid does not advance the warm-corpus quality/TTFT frontier.

Job 381, `agentB dense+30 thinking bm25 repeat`, scored 0.845893. TTFT p50/p90 was 3.986/6.255 s, readiness 5.938/8.876 s, reranking 1.115/1.164 s, and preliminary generation 2.584/4.818 s. All 361 LLM calls and all 3,100 reranker calls for the 124 rubric questions were free of proxy replay. Compared to the historical top-30, the paired quality difference was −0.72 points (95% interval −5.40 to +3.74, 12 improvements, 101 ties, 11 declines), with a median TTFT shift of −28.2 ms.

## 2026-12-31 UTC — Agent comparison verified after the pause

Job 384, `agentB dense+20 thinking bm25`, completed 138 answers and 124 verdicts. It scored 0.802140, or −4.38 quality points against the fresh top-30 control (95% interval −9.30 to +0.40, 5 improvements, 100 ties, 19 declines). TTFT p50/p90 was 3.720/6.655 s, and readiness was 5.480/8.999 s. The median paired shifts were −0.349 s TTFT and −0.263 s readiness. At the p90 of per-question shifts, the same measures rose by 1.932 and 1.840 s. Both arms reranked 25 batches per question without replay. Top-20 cut the median final prompt from 20,529 to 14,843 tokens but used 22 more generation calls across the 124 rubric questions. It gave up observed quality for modest median speed and worse tail latency.

On resumption, runner had no active or queued jobs and jobs 385–389 were still cancelled before startup. The primary host responded over SSH and its A100 was idle. The usage limit interrupted overnight proxy restoration. The original configuration continues to point to `/mnt/rag-data/experiments/model-cache.sqlite3`, and the two temporary files still disable response replay when the runner starts the proxy. The controlled follow-up will reuse this setting and verify it after launch. The secondary host was authorized for computation only during the previous session.

## 2026-12-31 UTC — Short-passage thinking ablation

Jobs 395 and 396 completed all 138 answers and 124 verdicts on the same primary A100 as their thinking counterparts. The proxy had response replay disabled. Each pair used the same saved index and returned identical ranked contexts on all 124 rubric questions.

| Job | Qwen 4 35B dense 128 | Mean quality | TTFT p50 / p90, s | Answer readiness p50 / p90, s |
| --- | --- | ---: | ---: | ---: |
| 395 | top-10, non-thinking | 0.58856 | 0.153 / 0.156 | 1.227 / 1.840 |
| 368 | top-10, thinking | 0.57579 | 0.154 / 0.160 | 2.248 / 3.598 |
| 396 | top-20, non-thinking | 0.59071 | 0.233 / 0.244 | 1.348 / 1.927 |
| 376 | top-20, thinking | 0.67121 | 0.239 / 0.249 | 2.523 / 3.817 |

Adding thinking at top-10 changed quality by −1.28 points (paired 95% interval −5.78 to +3.29) and median paired readiness by +1.007 s. At top-20 it gained 8.05 points (95% interval +3.39 to +12.96), with median paired shifts of +5.42 ms TTFT and +1.108 s readiness. Increasing top-k without thinking gained 0.21 points (95% interval −5.51 to +5.75) and increased median paired TTFT by 80.79 ms.

The operator made the secondary A100 available again. The unstarted plus2 smoke 392 was replaced with job 394 there. It passed, followed by full plus2 job 399 on the same host as the fresh agent top-20/top-30 runs. CPU index jobs 393/398 built BM25 over the same 128-token windows. All 230 tiny and 8,615 full SQLite rows matched dense rows on position, document ID, title, and text. Tiny hybrid job 397 returned 15 initial dense hits plus five unique lexical hits on all five queries. Eighteen of the 25 lexical additions did not occur in the corresponding pure dense top-20. Full hybrid is job 400.

For overlap-aware prompt assembly, commit `f883f69e` adds `dense 128 thinking top20 merged`. It reconstructs saved dense ranges exactly from the available `plain` index. It merges only contiguous source intervals and preserves the original 20 ranked hits in `extra.context`. On archived full BL top-20 prompts, the median estimate is 575 duplicate passage tokens (cl100k) and 802 full-prompt tokens including fewer JSON object wrappers. The latency estimate is observational. The 42 shared and 7 Dense tests passed. Automatic approval rejected a runner catalog restart while inference and evaluation were still active. The restart and smoke await idle service state.

## 2026-12-31 UTC — Lexical supplementation and uncached plus2

The paired thinking-by-top-k interaction across the four dense 128 cells is +9.33 quality points (95% interval +2.07 to +17.20, paired bootstrap of 124 common questions). This is the top-20 thinking effect minus the top-10 thinking effect.

Full lexical hybrid job 400 scored 0.667128 versus 0.671212 for dense 128 thinking top-20 (paired −0.41 points, 95% interval −6.94 to +6.04, 18 improvements, 88 ties, 18 declines). TTFT p50/p90 was 0.250/0.263 s, and readiness was 2.400/3.911 s. Paired medians changed by +10.9 ms TTFT and −0.050 s readiness. All 138 retrieved lists retained dense ranks 1–15 and used five lexical slots, with 641 of 690 lexical selections absent from pure dense top-20. Prompt length p50/p90 was 3,374/3,455 vs 3,357/3,457 tokens. There was zero generation replay. This mixture did not improve the observed quality/TTFT frontier.

Full plus2 repeat job 399 on the secondary A100 scored 0.845202, with TTFT p50/p90 2.840/6.325 s and readiness 5.024/9.312 s. Historical plus2 scored 0.834309 with TTFT 2.338/5.709 s and readiness 4.318/8.269 s. Paired shifts were +0.389 s TTFT, +0.507 s readiness, and +1.09 quality points (95% interval −2.84 to +5.22). Reranker replay fell from 984/992 to 0/992 for rubric questions, while median rerank time rose from 0.010 to 0.363 s. The generation phase also varied and delivered identical saved contexts on only 26/124 questions. No generation replay was recorded in either run. The fresh configuration scored 0.07 points below the fresh top-30 arm (95% interval −5.30 to +5.38) while taking 1.164 s less paired median TTFT and 0.782 s less paired median readiness. It adds a replay-free point near the high-quality end of the observed frontier.

The catalog restart succeeded after both jobs and VPS evaluations finished. Job 401 tests the merged top-20 configured on the existing dense and plain indexes. An offline follow-up suggests using the available prompt space to restore Markdown blocks surrounding retrieved evidence. It increased complete annotated ranges from 245 to 325 under a per-question budget capped at original top-20 input length in a single consistent coverage calculation. That estimate measures coverage and leaves online cost and quality to be tested.

## 2026-12-31 UTC — Context overlap and budget-matched follow-ups

Merged smoke 401 preserved all 100 ranked hit identities and passed five evaluations. Full merged job 402 scored 0.677731 versus 0.671212 for raw top-20 (paired +0.65 quality points, 95% interval −3.78 to +5.28, 11 improvements, 101 ties, 12 declines). All 138 retrieved lists kept the original 20 ranked hits. The 2,760 retrieved hits were rendered as 1,518 overlapping or contiguous source spans. Prompt length p50/p90 fell from 3,357/3,457 to 2,568/2,969 tokens. TTFT p50/p90 fell from 0.239/0.249 to 0.191/0.210 s, with median paired change −48.9 ms. Readiness was 2.440/3.891 s (median paired change −0.045 s). No responses were replayed.

Commit `d43a17e5` adds CommonMark block completion at the exact serialized original top-20 `cl100k_base` budget, reusing verified source coordinates. Smoke 403 preserved all original hits and spent a median of 124 tokens below the raw cap, or 129 fewer model-accounted Qwen tokens. Offline block completion for those five questions took 7.93/10.54 ms p50/p90. Commit `29080b19` adds a 32-to-20 rerank over the same dense windows. Smoke 404 verified exactly eight live batches of four per question and the resulting order. Its physical rerank timing was 0.317/0.333 s p50/p90. Both smokes passed five verdicts without replay. The operator approved continuation after a usage warning. Full block completion and rerank are jobs 405 and 406, on the primary and secondary A100 respectively.

Job 405, whole-block completion, scored 0.685795 at TTFT p50/p90 0.240/0.254 s and readiness 2.340/3.509 s. Relative to merge-only, paired quality moved +0.81 points (95% interval −4.10 to +5.58), median TTFT rose 42.1 ms, and median readiness fell 0.085 s. Relative to raw top-20, quality moved +1.46 points (95% interval −4.03 to +6.98) and median paired TTFT rose 0.8 ms. All 138 prompts retained the exact ranked hits and respected the original `cl100k_base` cap. Qwen token counts exceeded the raw prompt on 8/138 queries, by at most 28 tokens. Offline expansion cost p50/p90 14.7/27.2 ms, and archived paired pre-generation time increased 10.9/21.0 ms against merge-only. There was zero replay.

Job 406 rerank32 scored 0.670418 against raw top-20's 0.671212 (paired −0.08 points, 95% interval −5.70 to +5.59). TTFT p50/p90 was 0.597/0.622 s, readiness 2.706/4.159 s. The median paired shifts were +0.358 s TTFT and +0.284 s readiness. All 1,104 physical rerank calls completed without replay, with a within-question rerank sum p50/p90 of 0.349/0.372 s. Reranking replaced 804 of 2,760 retrieved hits without measured quality improvement. Batch tuning is deferred.

Commit `d2fefeb2` adds a budget-matched control for block completion. From the same dense query it takes the 20 mandatory original hits, then tests up to 12 subsequent hits in order and accepts only spans that add source text and remain under the raw prompt's exact `cl100k_base` cap. It uses no new index or model call. An offline synthetic-candidate check took 28/44 ms p50/p90. Smoke 407 was submitted after both full evaluations completed and the local runner reloaded its catalog idle.

Smoke 407 passed five verdicts and exact archive verification, with 51 extra hits after the 100 base hits. Full job 408 scored 0.690084. Relative to complete Markdown blocks, paired quality moved +0.43 points (95% interval −5.47 to +6.30, 16 improvements, 93 ties, 15 declines), median TTFT rose 25.0 ms and readiness rose 0.151 s. Relative to merged-only, paired quality moved +1.24 points (95% interval −3.77 to +6.27) and median TTFT rose 69.9 ms. TTFT p50/p90 was 0.260/0.284 s, readiness 2.485/3.955 s, and prompt size 3,313/3,405 tokens. It added 990 verified ranked hits across 137/138 questions. All prompts respected the original `cl100k_base` cap. Three exceeded the raw model token count, by at most 21 tokens. Offline context assembly took 22.6/24.7 ms p50/p90 and archived paired pre-generation latency rose 26.6/47.6 ms relative to merged-only. There was zero replay.

Commit `490424d2` tests complete source documents selected by the first rank of their constituent dense hits. It retains all 20 original evidence hits, replaces their fragments when the whole verified source fits a 6,500-token serialized `cl100k_base` budget, and requires one embedding and one model call. The original merged evidence takes priority if it already exceeds the cap. On the archives it raised offline complete annotated range coverage from 245 to 441, with prompt length p50/p90 6,109/6,455 `cl100k_base` tokens and assembly time 33/72 ms. The 47 shared and 7 Dense tests passed. Job 409 tests the same ready dense and plain indexes on tiny.

## 2026-12-31 UTC — Whole-document context and embedding swap

Job 409 passed the whole-document smoke with all five answers and verdicts. Full job 410 scored 0.744789, at TTFT p50/p90 0.430/0.474 s and readiness 2.657/4.128 s. The paired quality gain was +6.71 points over merged-only (95% interval +2.48 to +11.21, 21 improvements, 96 ties, 7 declines), +7.36 over raw top-20 (+2.13 to +12.92), +5.90 over Markdown blocks (+0.94 to +11.18), and +5.47 over budgeted dense fill (+0.71 to +10.51). Relative to merged-only, paired medians rose 0.237 s TTFT and 0.171 s readiness. All 138 retrieved lists kept the original ranked top-20 and all serialized user prompts fit the `cl100k_base` cap. Qwen prompt length p50/p90 was 6,353/6,705 tokens, including its own tokenizer and chat overhead. Relative to merge-only the renderer inserted 637 whole documents over all questions. Offline assembly cost was 28.0/53.5 ms, and paired archived pre-generation time increased 36.7/67.4 ms. There was zero response replay. This defines a new point without a warmed corpus. Compare against 6,500-token extra ranked passages before attributing the quality gain to complete documents.

Commit `0efc4593` adds an index-only dense 128 owner and a matched merged top-20 consumer using Qwen3-Embedding-0.6B under a new Qwen4 model preset. The retrieval instruction is added on the query side only. The official weight revision is `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, with 1,191,586,416 weight bytes and SHA-256 `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`, verified on the secondary A100. Hugging Face's tree endpoint returned HTTP 429; downloading the exact revision by explicit filenames succeeded from the same official source. Job 411 indexes `bl_tiny` on the secondary after an idle runner reload. The consumer must pass an index-alignment and vLLM co-residency smoke before full BL.

## 2026-12-31 UTC — Embedding and equal-cap passage controls

Jobs 411 and 414 built the Qwen3-Embedding-0.6B index on the secondary A100. All 230 tiny and 8,615 full rows matched the GTE index in order, document identity, title, and text, with the same corpus fingerprint and 128/64 token windows. The new float32 vectors were normalized and 1,024-dimensional. The tiny consumer 412 passed five verdicts with exact archived source unions, 31 of 100 hits absent from the matching GTE retrieval, and no response replay. Neighbor smoke 413 also passed five verdicts, preserving the initial ten hits and using deduplicated adjacent or fallback hits for the other slots. Three hits differed from ordinary top-20. Its readiness p90 was 8.765 s across five questions. No full neighbor run was submitted.

Full embedding job 416 on the secondary A100 completed 138 answers and 124 verdicts. It rendered exact source unions and replaced 1,595 of 2,760 retrieved hits compared with GTE job 402. Quality was 0.632906 versus 0.677731 (paired −4.48 points, 95% interval −10.50 to +1.48, 12 improvements, 89 ties, 23 declines). TTFT p50/p90 was 0.203/0.226 s, readiness 2.390/3.906 s, and prompt size 2,634/3,050 Qwen tokens. The median paired shifts were +9.45 ms TTFT and +0.034 s readiness. No response replay was observed. The GTE control ran on the primary A100. The Qwen3 embedding did not advance the observed frontier.

Commit `714de01a` adds ranked passage fill at the same 6,500-token serialized `cl100k_base` cap as whole-document job 410. Tiny job 415 passed five verdicts and verified all original hits and exact source text. Full job 417 on the primary A100 completed 138 answers and 124 verdicts. It kept the original top-20 hits and added 5,101 verified hits, with a median of 37 extras per question. Quality was 0.693769 versus 0.744789 for whole documents (paired −5.10 points, 95% interval −11.38 to +0.81, 13 improvements, 93 ties, 18 declines). TTFT p50/p90 was 0.539/0.553 s and readiness was 2.842/4.291 s. Paired shifts at p50/p90 were +0.106/+0.237 s TTFT and +0.290/+1.116 s readiness. Qwen prompt length p50/p90 was 6,691/6,781 tokens versus 6,353/6,705 for whole documents under the same cap. Offline assembly cost was 112/191 ms p50/p90. There was zero replay. Against raw-budget fill job 408, paired quality moved +0.37 points (95% interval −5.49 to +5.99). Among the two 6,500-cap arms, whole documents had the higher observed quality and lower TTFT. The paired quality interval includes zero.

Commit `f3120114` prepares a 12,000-token complete-document arm on the existing dense and plain indexes. The operator requested a pause after jobs 416 and 417. Both completed and the queue drained. The 12,000-token arm was left unstarted.

At pause, both A100s were idle and both experiment locks were free. The two temporary primary proxy overrides were removed and the model proxy was restarted. Its live response-cache path returned to `/mnt/rag-data/experiments/model-cache.sqlite3`. The secondary kept its original cache setting. The runner was left running with an empty queue.

## 2026-12-31 UTC — Context beyond the 6,500-token cap

The operator resumed the series and powered the machines back on. The first SSH check through the configured jump host timed out during boot. The primary recovered, the idle runner refreshed the catalog, and the primary proxy was set to disable response replay for controlled inference. The secondary did not receive any runs on resumption.

Job 418 tested complete-document expansion under the 12,000-token serialized `cl100k_base` cap. All five queries passed evaluation, retained the exact original top-20, used verified source text, and stayed under the cap without response replay. The expansion included five more whole documents than the 6,500-token variant on the same tiny questions. TTFT p50/p90 was 0.709/0.977 s, readiness 2.580/2.693 s, and Qwen prompt length 6,667/11,762 tokens. Full BL job 419 is pinned to the same primary A100 and commit `585c2cd4`.

Commit `f6f219f9` adds a 6,500-token arm that completes CommonMark heading sections touching ranked hits before attempting full documents. A section extends to the next heading of the same or higher level. Both stages preserve source offsets and the original evidence. Offline replay across 138 BL questions exactly reproduced the old whole-document prompts. The new arm changed 115 prompts, covered 452 annotated ranges versus 441 (48 gained, 37 lost), and covered at least one range on 115 of 123 comparable questions versus 112. Its serialized prompt median was 6,307 tokens and offline context assembly cost was 59/142 ms p50/p90. Coverage is an offline proxy. The 50 shared and 7 Dense integration tests passed.

An offline control changed only the order of whole-document expansion at 6,500 tokens, using reciprocal-rank contribution from up to two non-overlapping hits per document. It changed attempt order on 66 questions but changed rendered context on just 10. It covered 445 ranges versus 441, with unchanged question-level coverage. This arm was not queued.

The operator reauthorized the secondary A100 in this session. The runner read the new section config from disk without a restart. Job 420 on the secondary passed all five answers and judgments, exact independent section-first prompt reconstruction, the original dense top-20, and zero response replay. The maximum serialized context was 6,457 tokens against the cap of 6,500. TTFT p50/p90 was 0.435/0.887 s, readiness 2.608/2.871 s, and Qwen prompt length 6,292/6,630. Full sections job 421 is on the secondary.

The #399 replay-free Agent B plus2 archive shows 259 preliminary calls and 124 final calls over 124 rubric questions. Exactly one preliminary round occurred for 56 questions, two for 34, three for 21, and at least four for 13. The first round requested two tools on 121 questions. Preliminary calls contributed 388.6 of 472.9 seconds of summed measured TTFT. Commit `7a611ada` keeps the plus2 prompt, initial retrieval, reranker, and final thinking settings and changes only the maximum steps from 16 to 2. This gives the model one tool-enabled call and reserves the second for a final answer. The original prompt still asks for two or three search iterations. The new config tests the effect of allowing one tool round under that prompt. Smoke job 422 started on the primary when #419 entered VPS evaluation.

An offline screen of new documents supported by two non-overlapping hits in the GTE ranks 21–60 could not proceed. The archive retains an exact top-32 from reranking and an accepted-only list from ranked fill. It did not retain the 138 GTE query vectors or full ranked lists needed to recover an exact top-60.

The runner's model-service restart and end-of-run unload caused a fresh Qwen4 vLLM load on each job. Weight read, full model load, and KV profiling plus warmup took 173.56/187.77/31.79 s on primary job 418 after boot and 15.66/29.55/29.65 s on the next job 419. On the secondary, those phases took 130.29/144.62/32.10 s for job 420 after boot and 15.51/29.55/30.02 s for job 421. These phases are outside per-question TTFT. An isolated opt-in prototype will explore retaining compatible model processes while isolating vLLM prefix reuse by job and retaining the existing request archive and response replay semantics.

Full 12k job 419 converged to 0.741169 quality against 0.744789 for the 6,500-token job 410 (paired −0.36 points, 95% interval −4.48 to +3.46, 15 improvements, 99 ties, 10 declines). TTFT p50/p90 was 0.693/0.822 s and readiness 2.946/4.301 s. Paired shifts were +0.256/+0.379 s TTFT and +0.236/+1.032 s readiness. Qwen prompt length p50/p90 rose to 10,537/12,172. All 138 retrieved lists kept the original top-20, all prompts fit the serialized `cl100k_base` cap (maximum 11,992), and there was zero response replay. Whole-document expansion inserted 237 new whole documents and displaced 27 relative to 6,500, for a net increase of 210. The larger cap did not improve the observed quality/TTFT frontier.

Agent B one-round smoke 422 passed five judgments. Each question used two generation calls, with two executed tools in the first round and a forced final call with thinking. Forty reranker calls and all generation calls reached the backend. TTFT p50/p90 was 2.321/2.842 s and readiness 4.453/5.028 s. No final call recorded vLLM prefix hits, whereas the old secondary smoke 394 reused 5,440 to 9,792 tokens on each final call. Both used the same Qwen4 nightly and prefix caching was enabled. The forced-final path in 422 omitted tool schemas, changing the template prefix. In addition, the cross-host reranker returned different scores despite equivalent parsed requests and the same configured model. Job 423 is a matched replay-free tiny control on the primary under the original plus2 config, with no overwrite of earlier results. Commit `f62dba8e` adds a separate one-round variant that preserves schema order in the forced-final payload with `tool_choice=none` while keeping the existing guard against executing any final tool call. All 13 Agent B tests passed after enabling the local sockets used by the tests. Nightly prefix reuse remains to be verified.
