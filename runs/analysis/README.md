# Local quality and TTFT frontier

Run from the repository root with the project environment active.

```bash
python -m runs.analysis.local_frontier
python -m runs.analysis.local_frontier --preset 'Qwen 4 35B' \
  --compare 'Qwen 4 35B/agentG thinking' 'Qwen 4 35B/longcontext post thinking'
python -m runs.analysis.local_frontier --format json > /tmp/bl-local-frontier.json
```

By default the report scans `generated/bl` and pools the eligible model presets
whose inference model is registered for local serving. Use `--preset` more than
once to select several presets. The report excludes graph configuration groups
in `engines/dashboard_metainfo.yaml` and rejects runs whose final request logs
identify a remote inference backend. Local inference can reuse an index built
using an API model. The frontier includes all eligible points before the
dashboard chart's axis clipping.

- Quality uses the completed default judge folder. On BL this is
  `haiku_5_5` with medium reasoning and the BL evaluation class, which trims
  answers to 1,200 characters plus a note. Each rubric question contributes
  its clipped score divided by the sum of its positive rubric weights. A run
  needs scores for all 124 rubric questions out of the 138 BL questions.
- The dashboard's median and this report both use only those 124 rubric
  questions. A point needs at least 112 valid timings. TTFT is the last
  recorded inference call's first-token timestamp minus the answer start
  timestamp. This includes retrieval and preceding tool calls. The calculation
  discards proxy response-cache hits and timestamps outside the answer
  interval. It retains valid vLLM prefix-cache timings. Long-context runs have
  different cold and warm timings. P90, the sample count and per-question
  timings help characterize that difference.
- The JSON records missing timings, failed or empty answers, and evaluated
  answers that differ from the current answer after expected trimming. The
  dashboard still reports the saved quality score for a matching set of
  rubric IDs. Review the mismatch before interpreting that score.
- The judge cost is the sum of OpenRouter `usage.cost` fields in the saved
  default judge archives, excluding proxy response-cache hits. The JSON
  distinguishes priced, unpriced, cached and unreadable requests and
  questions with no archived request. The sum covers the recorded attempts.
  Earlier runs that were overwritten and charges absent from the archives
  cannot be recovered from it.

`--compare` takes candidate and baseline run names in that order. The
paired bootstrap resamples question indices and reports the 2.5th and 97.5th
percentiles of the candidate minus baseline difference. Quality uses the mean
and TTFT uses the difference of medians over common timings, with its own
sample count. The interval describes question sampling within these saved
runs. It cannot estimate system variation across runs or variation between
judges. `--seed` and `--bootstrap-replicates` control the bootstrap.

The report reads the raw artifacts and sends its output to standard output.
It does not update dashboard caches or call any model services.
