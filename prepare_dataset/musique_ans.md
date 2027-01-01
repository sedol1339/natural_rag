# MuSiQue-Ans transfer slice

Obtain the official `musique_ans_v1.0_dev.jsonl` from [Stony Brook NLP's MuSiQue release](https://github.com/StonyBrookNLP/musique#data), distributed under CC BY 4.0. Prepare it from the repository root.

```bash
python -m prepare_dataset.musique_ans prepare /path/to/musique_ans_v1.0_dev.jsonl
```

This selects 30 questions per hop count (2, 3 and 4) using the SHA-256 order of the original IDs. It uses every paragraph in the entire dev split, including distractors and paragraphs from questions outside the slice, in one shared corpus. Exact `(title, text)` duplicates share an ID. The neutral corpus instruction applies to every approach. `local/musique_ans` is gitignored and must be prepared on each machine running inference or scoring. To submit via the [runner API](../runs/runner/README.md#running-experiments), set `"dataset":"musique_ans"` and `"infer_only":true` for both index and inference jobs.

After setting up the normal engine environment, build any required source indexes with `runs/all_experiments.sh CONFIG PRESET musique_ans`, then run each answer config the same way. To score the saved answers offline, run:

```bash
python -m prepare_dataset.musique_ans score 'generated/musique_ans/PRESET/CONFIG/answers'
```

EM and token F1 use the [MuSiQue v1.0 answer metric](https://github.com/StonyBrookNLP/musique/blob/main/metrics/answer.py) with the official answer and aliases. Scores apply to the shared-corpus slice. The scorer uses the full saved answer string.

For support coverage, pass `--retrieved-docs FILE` containing a JSON object keyed by original question IDs and listing the corpus paragraph IDs actually supplied to the model. Include every question, with an empty list when no passages were supplied. This yields macro support recall and the fraction with every supporting paragraph covered at document-ID granularity. Derive this artifact from the inference trace for each engine. Gold support labels in `questions.yaml` are used for scoring.

## Routing transfer

Collect MuSiQue-Ans routing decisions with the same question-only config and
Qwen 3.5 4B preset used for BL. Run this from the normal engine environment.

```bash
bash runs/all_experiments.sh 'bl question router' 'Qwen 3.5 4B' musique_ans
```

Compare against the two Qwen 4 control runs locally:

```bash
python -m prepare_dataset.musique_router \
  'generated/musique_ans/Qwen 3.5 4B/bl question router/answers' \
  'generated/musique_ans/Qwen 4 35B/dense 128 thinking top20 merged docs/answers' \
  'generated/musique_ans/Qwen 4 35B/agentG thinking/answers'
```

The scorer checks all 90 paired questions and sample-matches the number of Agent G routes
for its seeded random control. It reports EM, token F1, route fallback counts, and router
request latency.
