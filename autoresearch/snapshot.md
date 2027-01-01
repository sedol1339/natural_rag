# Autoresearch handoff

The operator restricted all further experiments to BL. The [fixed comparison plan](experiment_plan.md) calls for one representative configuration per approach, role-wise model swaps, and limited hyperparameter selection. Merge `68ddf38c` incorporates `oleg` up to `21ad01b0`. The [research journal](research_journal.md) records the completed runs and their paired controls.

The BL wave is complete. At the final queue check both A100 experiment locks were free and both GPUs showed zero memory in use. No answer inference or judgment remained pending. The temporary model-proxy overrides from the fixed comparison still disable response replay. The primary target is `153.51.163.49`, and authorization for the secondary `153.51.191.81` was for this session.

## BL reference points

| Job | Configuration | Mean quality | TTFT p50, s |
| --- | --- | ---: | ---: |
| 395 | Qwen 4 Dense 128 top-10, non-thinking | 0.58856 | 0.153 |
| 402 | Qwen 4 Dense 128 thinking top-20, merged GTE spans | 0.67773 | 0.192 |
| 410 | Qwen 4 Dense Docs, 6,500-token cap | 0.74479 | 0.434 |
| 330 | Qwen 4 Agent G thinking | 0.84175 | 2.404 |
| 399 | Qwen 4 fresh Agent B plus2 | 0.84520 | 2.840 |
| 382 | Qwen 4 warm full corpus | 0.84095 | 0.424 |

These runs recorded no proxy response replay. Job 382 used a warmed vLLM prefix after its first request, which had TTFT 43.019 s. The table uses all-question medians where recomputed in the final audit, and the original rubric-question medians for jobs 395 and 399. Oracle Docs #444 (0.8481) uses annotated documents and is diagnostic.

The newly tested embedding and reranking models did not displace Dense Docs or the agent points. BGE reranking reduced its median per-question rerank time from 343 to 252 ms on the same host and ordered inputs. The no-rerank control was faster with similar quality. Phi-4 and Qwen 3.6 both scored below Qwen 4 on the exact matched Dense Docs prompts. The fixed, question-only Qwen 3.5 4B router selected Dense Docs on all 138 questions. The evidence-aware #466 selected Agent G on 128 of 138 with exact #410 evidence. Its archive-projected quality was 83.58%, +0.19 pp versus matched-rate random, with 2.668 s simulated median serial TTFT. It missed the prespecified 30% Agent G and subsecond timing limits. Both router runs were inference-only.

Use the existing 138-question inference and 124-question rubric evaluation for subsequent full BL runs. Follow [goal.md](goal.md) and [AGENTS.md](../AGENTS.md) for deployment, response replay, and result preservation.

The fixed GTE + BM25 RRF Dense Docs comparison is also complete. Full job #468 scored 73.02% at 0.465 s median TTFT versus 74.48% at 0.434 s for matched #410. The paired quality interval was −7.38 to +4.35 pp. With the same index owners for GTE and Plain and the same generation budget, hybrid retrieval changed the prompts and covered at least one full annotated range on four more questions, while total range coverage stayed constant. This variant did not improve the observed frontier.

Agent G with an initial raw GTE top-20 seed (#471) is complete. It reduced model and tool calls and scored 76.02% versus 84.18% for #330 (paired −8.16 pp). Observed median TTFT was 1.792 s versus 2.404 s. These latency measurements used different A100 hosts. The seeded point is intermediate between Dense Docs and unseeded Agent G in the observed results.
