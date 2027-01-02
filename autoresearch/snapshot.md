# BL autoresearch handoff

Paused on the 2027-01-02 Codex 10% warning. Primary #509 entered full inference at `b9a6df0b` and was left to the runner for standard Haiku evaluation. Secondary #507 failed before answering. The service fix is active and a retry is pending. The branch is `autoresearch`.

## Scope and operation

- Use BL only. The operator removed the external transfer benchmark. Follow the [fixed comparison plan](experiment_plan.md) and [goal](goal.md). Choose one representative configuration per approach or model role. Avoid broad hyperparameter sweeps and new graph indexing. Existing graph indexes may be reused.
- Use the standard [runner](../runs/runner/README.md) from the VPS and follow [project instructions](../AGENTS.md). Both A100s are authorized, primary `153.51.163.49` and secondary `153.51.191.81`. Keep each paired control and candidate on the same host. Check the queue, host health and live proxy settings before launching. Delegate network and runner operations. Prefer new models and reuse existing experiment configs unless a model genuinely requires adaptation.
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

Both A100 servers are authorized. The current model round is complete. Primary seeded Agent G #494 (82.16%, 1.710 s) is observationally nondominated among comparable runs and improved both metrics over the GTE-seeded #471. Its quality gain over same-primary unseeded #503 (81.44%, 2.513 s) is uncertain. Qwen3 4B merged #485 (68.10%, 0.221 s) and Dense Docs #492 (75.01%, 0.444 s) are also observed frontier points, with inconclusive paired quality gains. Corrected T-lite #501 (44.68%, 0.137 s) missed its quality threshold. Secondary multiround Agent B GTE #499 (83.03%, 2.754 s) improved measured TTFT and quality against matched Qwen #498 (82.30%, 2.954 s), with uncertain quality gain and a stronger archived #330 on quality and p50.

1. Audit #509 against primary #471 and #494 after it finishes. Verify the 138 saved answers, 124 Haiku rubric scores, exact stock inputs and owners, replay and prefix trajectory. #508 passed the corresponding five-item control smoke. The #509 log is `runs/runner/state/509.log`.
2. Retry LFM2.5 #507 on the secondary through the standard runner, with the stock Dense Docs config and the model settings from `b9a6df0b`. Check the status of the instance-only NVRTC drop-in and the clean checkout before retry. Use same-secondary #504 as the paired control. Require five nonempty stops and separate reasoning, exact ordered inputs, zero replay, mean quality at least 0.80, paired last-four median TTFT ratio at most 0.80, and median readiness ratio at most 1.50. Qwen3.5-9B #505 and the existing 4B #506 both missed the latency gates at 4/5 quality, versus 5/5 for their respective controls. The 9B and LFM weights are staged on the secondary.
3. If there is a free slot after the active pilots, consider [Mixedbread mxbai-rerank-base-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-base-v2/blob/3ea9d4dffa7d12a4f366be8e275c349de9fc9865/README.md), 0.92 GiB. The [vLLM 0.34 scoring guide](https://docs.vllm.ai/en/v0.34.0/models/pooling_models/scoring/#mxbai-rerank-v2) documents the binary-head conversion. It fits the existing secondary multiround Agent B preset with #496 and #499 GTE controls and exact index owners. Test the hypothesis of improved quality at comparable latency. Reserve [Jina v5 Nano Retrieval](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-retrieval/blob/ac5d898c8d382b17167c33e5c8af644a3519b47d/README.md), 0.39 GiB, for offline coverage with the stock dense owner after adding its model-specific query and document prefixes. No integration, transfer or runs were started for either candidate. Recheck VPS disk space before copying new results and preserve prior archives.

These have been discussed and remain unqueued. Start with one fixed design and predeclare its control and success criteria.

1. **Fact decomposition for retrieval.** One small-model call splits the question into independent fact queries. Run searches in parallel, combine their candidates, and use the same generator and 6500-token assembly cap as #410. Measure incremental evidence recovery, answer quality and end-to-end TTFT, including the decomposition call. A prior offline lexical rewrite missed both evidence gates. This design retrieves separately for different required facts.
2. **Dense evidence after the first Agent G tool round.** Let the unseeded Agent G take a search step before exposing GTE results. Compare with #330 and early-seed #471. Verify the first request matches unseeded Agent G and track calls, quality, and latency.
3. **Conditional recovery of empty Agent B finals.** Preserve the normal final request with schemas. Retry once without schemas when a completed final has empty visible content. #427 had 11 empty finals in 138. Removing schemas on all finals in #430 eliminated them while changing prefix reuse and latency. Measure recovery and the added tail latency against the original schema-preserving control.

The [research journal](research_journal.md) records detailed metrics, failures, and completed offline screens.
