# BL autoresearch handoff

Last verified job #471. The VPS runner queue was empty when this snapshot was written. No experiment was launched while preparing the handoff. The branch is `autoresearch`. Merge `68ddf38c` incorporated `oleg` up to `21ad01b0`.

## Scope and operation

- Use BL only. The operator removed the external transfer benchmark. Follow the [fixed comparison plan](experiment_plan.md) and [goal](goal.md). Choose one representative configuration per approach or model role. Avoid broad hyperparameter sweeps and new graph indexing. Existing graph indexes may be reused.
- Use the standard [runner](../runs/runner/README.md) from the VPS and follow [project instructions](../AGENTS.md). Use primary A100 `153.51.163.49`. The secondary `153.51.191.81` was authorized for an earlier session. Obtain current authorization before accessing it. Check host availability, locks, active jobs, and live proxy settings before launching. The temporary primary override disabled proxy response replay at the last BL run.
- Use `bl_tiny` to validate startup, index owners, prompt construction, and trace capture. On full BL verify 138 answer records and 124 Haiku 5.5 rubric verdicts. Preserve raw traces and results. Log the checkout, source index manifests, preset, host, and cache regime. Report TTFT and answer readiness p50/p90 over 138 questions and paired quality differences over 124.
- Use `tail -F runs/runner/state/<job>.log` from the repository root to monitor a run. Qwen 4 35B, GTE and Qwen 3.5 4B were verified on the primary. Dense Docs #410 and full BL hybrid and seeded-agent runs use the physical `Qwen 3.6 35B/dense 128` and `Qwen 3.6 35B/plain` index owners. Reuse the same files for matched comparisons.

## BL reference results

| Job | Qwen 4 configuration | Mean quality | TTFT p50, s |
| --- | --- | ---: | ---: |
| #395 | Dense 128 top-10, non-thinking | 58.86% | 0.153 |
| #402 | Dense 128 thinking top-20, merged GTE spans | 67.77% | 0.192 |
| #410 | Dense Docs, 6500-token cap | 74.48% | 0.434 |
| #471 | Agent G with raw GTE top-20 seed | 76.02% | 1.792 |
| #330 | Agent G thinking | 84.18% | 2.404 |
| #399 | Fresh Agent B plus2 | 84.52% | 2.840 |
| #382 | Full corpus with warm prefix | 84.10% | 0.424 warm |

All rows recorded zero proxy response replay. TTFT uses all questions where available and the historical rubric subset for #395 and #399. #330 and #471 ran on different A100s with different observed prefix cache behavior. #382 reused a 611,456-token vLLM prefix after its first request, whose TTFT was 43.019 s. Oracle Docs #444 (84.81%) used annotated documents and is a diagnostic control.

**Strongest new result.** #410 improved quality by +6.71 pp over #402 (paired 95% CI +2.48 to +11.21), with TTFT increasing from 0.192 to 0.434 s. It retained the same raw top-20 and expanded passages to verified whole documents. Against ranked passage fill #417 at the same cap, #410 scored +5.10 pp (paired 95% CI −0.81 to +11.38) with lower observed TTFT. This is the strongest new point for retrieval without a warm full-corpus prefix.

## Completed comparisons to carry forward

- **Retrieval and models.** BM25 alone #448 lost 11.01 pp to matched GTE #402. BGE-M3 #460 was within +0.04 pp of GTE. BGE reranking #456 reduced the median reranking stage from 343 to 252 ms compared with Qwen reranking #406 on the same host and ordered inputs. Its quality was close to both #406 and the faster direct top-20 #376. On identical Dense Docs messages, Qwen 3.6 #445 and Phi-4 #457 scored 65.80% and 43.24%, below Qwen 4 #410. The Qwen 3.5 2B Dense Docs smoke exhausted its context on one question. The preset has only a full Oracle result.
- **Decision models.** Question-only Qwen 3.5 4B #458 chose Dense Docs for all 138 questions. Evidence-aware #466 chose Agent G for 128/138. Its archive-projected quality was 83.58%, +0.19 pp over same-rate random routing (paired 95% CI −0.70 to +0.98). Simulated serial TTFT was 2.668 s p50. It missed the 30% Agent G and subsecond TTFT limits. Both collectors were inference-only. There is no live cascade measurement.
- **Hybrid retrieval.** #468 used native RRF with one fixed `k=60`, up to 20 GTE and 20 BM25 candidates, fused top-20, and unchanged #410 document assembly. It scored 73.02% at 0.465 s median TTFT. Paired quality versus #410 was −1.46 pp (95% CI −7.38 to +4.35). The same-host audit reproduced all 138 prompts. Complete annotated ranges remained at 441, with at least one range covered on 116 versus 112 of 123 questions. The earlier #400 used 15+5 raw passages and is a different approach.
- **Agent G seed.** #471 received the exact #410 raw GTE ranks before the first chat, with the same agent prompt, tools, and limits as #330. Model calls fell from 537 to 404 and tool calls from 678 to 470. Quality fell by 8.16 pp (95% CI −14.93 to −1.66). Observed median TTFT fell from 2.404 to 1.792 s across hosts. #469 failed before any answers because the agent expected 512-token chunks. `dda2d396` fixed the config to 128/64 and #470 passed.

## Reproducibility gap

There is no controlled series of multiple independent full BL runs per config. The replay-free Agent B top-30 repeat #381 differed from its historical counterpart by −0.72 pp. The #399 plus2 repeat differed by +1.09 pp, and the historical run replayed 984/992 rubric reranker requests. Published paired bootstrap intervals resample questions and leave run-to-run variance unmeasured. To confirm a gain near 1 pp, repeat both candidate and control on one A100 with fixed artifacts and launch settings, fresh answer generation, and a consistent prefix-cache policy. Record per-run quality and timing and keep judge variation visible if the same saved answers are rejudged.

## Pending ideas

The operator paused all agents on January 2 to switch Codex accounts. Runner job #494 had already generated 138 answers on the primary and was left to complete its normal pipeline. Audit it against #471, including fixed judge cohort, seed provenance, paired metrics and prefix-cache behavior. Earlier full Qwen3 4B results #485 (68.10%, 0.221 s) and #492 (75.01%, 0.444 s) are observed nondominated points among comparable archives. Their paired quality gains over GTE remain uncertain. #492 used the verified full #491 owner.

Both A100 servers are authorized. Primary `153.51.163.49` is assigned T-lite next. Check pending transfer and #494 status, stage the pinned weights, wait for a globally idle runner before refreshing the registry, then run `dense 128 control` on Tiny. The journal specifies the comparison with #390 and when to run full BL against #395. Secondary `153.51.191.81` is assigned paired multiround Agent B Qwen and GTE reranker pilots on the same host and commit, after the registry reload. Check health and exact model/index readiness before submitting either. Current T-lite code is `f76fa04f`; the prepared pin `ba36ffb0` includes that code. Updates since that pin are journal and snapshot only.

These have been discussed and remain unqueued. Start with one fixed design and predeclare its control and success criteria.

1. **Fact decomposition for retrieval.** One small-model call splits the question into independent fact queries. Run searches in parallel, combine their candidates, and use the same generator and 6500-token assembly cap as #410. Measure incremental evidence recovery, answer quality and end-to-end TTFT, including the decomposition call. A prior offline lexical rewrite missed both evidence gates. This design retrieves separately for different required facts.
2. **Dense evidence after the first Agent G tool round.** Let the unseeded Agent G take a search step before exposing GTE results. Compare with #330 and early-seed #471. Verify the first request matches unseeded Agent G and track calls, quality, and latency.
3. **Conditional recovery of empty Agent B finals.** Preserve the normal final request with schemas. Retry once without schemas when a completed final has empty visible content. #427 had 11 empty finals in 138. Removing schemas on all finals in #430 eliminated them while changing prefix reuse and latency. Measure recovery and the added tail latency against the original schema-preserving control.

The [research journal](research_journal.md) records detailed metrics, failures, and completed offline screens.
