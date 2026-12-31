# Autoresearch handoff

The operator requested a pause after active jobs 416 and 417. Both completed, the runner queue drained, and both A100s were idle. The primary model proxy returned to its original response-cache path, `/mnt/rag-data/experiments/model-cache.sqlite3`. The secondary retained its original settings. Resume only on request. The usual target is `153.51.163.49`. Permission to use `153.51.191.81` was tied to the session. Read [goal.md](goal.md), [AGENTS.md](../AGENTS.md), and the [research journal](research_journal.md).

## Results to carry forward

All rows below used Qwen 4 without proxy response replay. The full-corpus row reports warm vLLM prefix reuse.

| Job | BL configuration | Mean quality | TTFT p50, s |
| --- | --- | ---: | ---: |
| 395 | Dense 128 top-10, non-thinking | 0.58856 | 0.153 |
| 402 | Dense 128 thinking top-20, merged GTE spans | 0.67773 | 0.191 |
| 405 | Complete Markdown blocks at raw top-20 budget | 0.68580 | 0.240 |
| 408 | Ranked fill at raw top-20 budget | 0.69008 | 0.260 |
| 410 | Complete source documents at 6,500-token cap | 0.74479 | 0.430 |
| 382 | Warm full corpus | 0.84095 | 0.424 |
| 399 | Fresh plus2 | 0.84520 | 2.840 |
| 381 | Fresh Agent B top-30 | 0.84589 | 3.986 |

Job 410 gained 6.71 quality points over the merged top-20 on the same initial evidence (paired 95% interval +2.48 to +11.21). Its TTFT p90 was 0.474 s and readiness p50/p90 was 2.657/4.128 s. At the same serialized `cl100k_base` cap, ranked passage fill job 417 scored 0.69377 at TTFT p50 0.539 s. Its quality difference against whole documents was −5.10 points (95% interval −11.38 to +0.81). Qwen counted more input tokens for passage fill at both p50 and p90. Qwen3-Embedding-0.6B job 416 scored 0.63291 at TTFT p50 0.203 s against the GTE merged control 402 (paired −4.48 points, 95% interval −10.50 to +1.48). Both last jobs completed 138 answers and 124 verdicts. Neighbor selection passed the tiny smoke only.

The warm full-corpus result includes a 43.019 s cold first TTFT and warm readiness p50/p90 of 3.330/4.796 s. Keep the warm and cold regimes distinct. Historical cached reranker timings for plus2 and Agent B require a separate response-cache regime. The fresh runs above had no replay. At dense 128, the thinking-by-top-k interaction was +9.33 points (95% interval +2.07 to +17.20).

## Prepared experiment

Commit `f3120114` adds `dense 128 thinking top20 merged docs 12k`. It shares the ready dense and plain indexes on both `bl_tiny` and `bl`. No 12k experiment was launched. After resumption and an idle catalog reload, verify the existing evidence and 12,000-token serialized context cap on tiny and compare full BL to job 410 with replay disabled. Record answer readiness along with TTFT. Use the Architect for design and review and workers for implementation and experiment operations.
