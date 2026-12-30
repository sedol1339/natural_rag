# Autoresearch handoff

The lead session ended after jobs 358–361 completed through Haiku 5.5 evaluation. There are no unfinished jobs from this session. Read [goal.md](goal.md), [AGENTS.md](../AGENTS.md), and the [research journal](research_journal.md) before resuming. The journal holds the results, run IDs, and methodology.

## First decision on resumption

The Qwen 4 35B `dense thinking` result gained 6.31 quality points over the historical `dense` run, while taking 1.13 s longer to produce the complete answer at the median. The 6.5 ms TTFT difference is unresolved because the two runs used different A100 hosts.

- Run a non-thinking Qwen 4 `dense` control on `153.51.163.49` with the same 512-token, top-10 retrieval, shared index, and question order. Give the control its own output path to preserve the historical result. Check query-embedding cache conditions and final-generation response cache hits. Report TTFT and full-answer latency together. If cache conditions differ across runs, repeat both arms under matched conditions before interpreting small timing differences.
- The next candidate is `dense 128 thinking`, using the existing full-`bl` 128-token index. Smoke-test on `bl_tiny` first. The previous smokes used a 512-token index, so check for a compatible 128-token smoke index and build a dense one if needed. The control and this candidate were both left at the proposal stage.

## Checkout and deployment

The completed jobs ran at `607d28e2`. The smoke and full-results journal commits (`64765a63` and `fa61a165`) are on the VPS branch `autoresearch`. The local `origin/autoresearch` ref was still at `607d28e2` at handoff. The working copy of `goal.md` is untracked on the VPS and carries the current operating instructions.

For new GPU jobs, submit to the runner with `host` set to `153.51.163.49` and `branch` set to `autoresearch`. The runner pins the checked-out revision. Check the target host before submitting and choose a fresh result path for experimental controls.
