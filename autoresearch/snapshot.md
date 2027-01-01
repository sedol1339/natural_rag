# Autoresearch handoff

On 2027-01-01 the operator requested a merge and planning only. Merge `68ddf38c` brings in `oleg` up to `21ad01b0`. Follow the [new comparison plan](experiment_plan.md) on resumption. It supersedes the exploratory priorities below and fixes one configuration per approach, role-wise model comparisons and an external transfer check. Experiment execution remains paused.

The operator requested an overnight pause. Resume only on request. The usual target is A100 `153.51.163.49`. Permission to use `153.51.191.81` was tied to the session. Read [goal.md](goal.md), [AGENTS.md](../AGENTS.md), and the [research journal](research_journal.md).

Both GPUs were idle with free experiment locks. The primary proxy returned to `/mnt/rag-data/experiments/model-cache.sqlite3`. The secondary kept its original response-cache setting. Job 430 synchronized its GPU outputs and finished judging on the VPS. The runner queue was empty.

## Results to carry forward

All rows used Qwen 4 without proxy response replay. Job 382 used warm vLLM prefix reuse for the full corpus.

| Job | BL configuration | Mean quality | TTFT p50, s |
| --- | --- | ---: | ---: |
| 395 | Dense 128 top-10, non-thinking | 0.58856 | 0.153 |
| 402 | Dense 128 thinking top-20, merged GTE spans | 0.67773 | 0.191 |
| 405 | Complete Markdown blocks at raw top-20 budget | 0.68580 | 0.240 |
| 408 | Ranked fill at raw top-20 budget | 0.69008 | 0.260 |
| 410 | Complete source documents at 6,500-token cap | 0.74479 | 0.430 |
| 382 | Warm full corpus | 0.84095 | 0.424 |
| 427 | Agent B one tool round, schemas on forced final | 0.76468 | 2.162 |
| 430 | Agent B one tool round, no schemas on forced final | 0.77613 | 2.431 |
| 399 | Fresh plus2 | 0.84520 | 2.840 |
| 381 | Fresh Agent B top-30 | 0.84589 | 3.986 |

Job 410 gained 6.71 quality points over the merged top-20 at the same initial evidence (paired 95% interval +2.48 to +11.21). TTFT p90 was 0.474 s and readiness p50/p90 2.657/4.128 s. The 12,000-token complete-document cap, section expansion, ranked passage fill, and Qwen3 embedding swap did not improve the observed subsecond frontier. Offline wider dense retrieval, forward and reverse title matches, and archival BM25 reformulation missed their evidence gates. Reformulation showed the strongest of these screens (+5 questions with any annotated range and 3 of 10 decisive facts against gates of +7 and 4). Its queries had seen initial evidence. The scratch auditor is `/tmp/natural-rag-bm25-rewrite/rewrite.py`.

Job 382 had a first cold TTFT of 43.019 s and warm readiness p50/p90 of 3.330/4.796 s. Keep this regime separate in comparisons. The historical dense BM25 rerank top-30 archive dominates job 427 in the unfiltered plot at 0.77016 and 2.161 s, with 213 proxy hits on 3,450 reranker calls.

## Resume priorities

- Consider a bounded fallback only on empty finals with schema preservation as a separate experiment. On the same primary host, #430 had zero empty finals in 138, including all 11 questions that were empty in #427. Its final calls had zero APC hits instead of the #427 median 6,528 cached tokens. TTFT and readiness p50/p90 were 2.431/3.037 s and 4.712/6.886 s. Its paired quality gain over #427 was +1.15 points (95% interval −5.63 to +8.06) and its paired loss to #399 was 6.91 points (95% interval −12.51 to −1.47). Agent G thinking at 0.84175 and 2.397 s dominates #430. Reranker requests matched between #427 and #430 but selected evidence order could differ.
- Seek a new subsecond evidence hypothesis before more paid evaluations. Eight of the 12 largest gains over #410 had the decisive fact absent, and two lacked part of the decisive evidence. Keep #410 as the replay-free control. Agree on an offline success gate before implementing an experimental variant.
- The opt-in warm model pool worked on #428 and #429 on the same host and pinned revision. Time from job start to first completed answer fell from 147.084 to 17.852 s with the same Qwen4 and GTE PIDs and isolated vLLM prefix state. This is setup time. The secondary opt-in marker was removed. Use exact checkout and compatible launch specs for any later pilot. The live default still starts cold.
- Use the Architect for design and review and workers for implementation and experiment operations. Append results to the journal. Keep the 138 inference records and 124 verdicts on full BL, report readiness with TTFT, and check proxy replay explicitly.
