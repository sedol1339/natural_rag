# Autoresearch handoff

Read [goal.md](goal.md), [AGENTS.md](../AGENTS.md), and the [research journal](research_journal.md). The operator requested a stop for the night after the active jobs finished. Jobs 385–389 were cancelled before startup. Resume only on request and recheck host access. The session-only permission to use `153.51.191.81` for Qwen 4 does not carry forward to a new session. The usual target is `153.51.163.49` via the configured jump host.

## Results to carry forward

- The matched no-response-replay 512×10 pair on `153.51.163.49` gained 7.29 quality points with thinking. TTFT medians were 0.335/0.334 s, and the thinking arm added 1.133 s to median paired answer readiness.
- `dense 128 thinking top20` (job 376) scored 0.67121 at 0.239 s median TTFT, close to the observed quality of the 512×10 thinking arm (0.67203). Its median paired TTFT was 95.9 ms lower. `dense thinking top5` (job 377) scored 0.60092 at 0.200 s. `dense 128 thinking` (job 368) scored 0.57579 at 0.154 s.
- The full-corpus `longcontext post thinking repeat` (job 382) scored 0.84095 at 0.424 s warm median TTFT and 43.019 s cold TTFT. The four-fragment hybrid (job 383) scored 0.82172 at 0.479 s warm median TTFT. Record cold and warm regimes and time to the complete answer alongside TTFT.
- The historical `agentB dense+ thinking bm25` and `plus2` reranker replay rates were 1,104/1,104 and 1,096/1,104. Treat both timings as warmed proxy-response-cache measurements. Fresh agent top-30/top-20 (jobs 381/384) scored 0.84589/0.80214 at median TTFT 3.986/3.720 s. Top-20 increased p90 TTFT from 6.255 to 6.655 s.

## Prepared experiments left unstarted

- Requeue the `dense 128 control` and `dense 128 top20` smokes, then compare against their thinking arms under identical cache settings. The full and tiny dense indexes are ready.
- If improving cold reranking latency is the next priority, smoke `agentB dense+ thinking plus2 bm25 repeat`, then rerun full BL with response replay disabled. Its indexes are ready. Keep runtime conditions and candidate depths in the report.
- For a general dense improvement, build the index-only `bm25 128` on `bl_tiny`, then verify every SQLite row's document ID and passage text against the matching dense index before the `dense 128 thinking bm25 15+5` smoke. A full experiment will need a separate `bl` BM25 build. The hybrid currently searches sequentially.
- `dense 128 thinking neighbors` is ready for a smoke. An offline coverage check found 12 gained and 22 displaced complete annotated ranges versus top-20. The BM25 alternative has priority for improving retrieval coverage.

Continue avoiding new graph index builds. Keep the main checkout clean during runner deploys. The runner now checks whether an explicitly pinned commit already exists upstream when a normal branch push fails; it still checks out the pinned SHA. Use the Architect for repository guidance, design, and review. Use workers for routine implementation and experiment operations.
