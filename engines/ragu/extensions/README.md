# Calibrating the decision model with Brier loss

Run the commands from the repository root.
See [Examples of running RAGU variants](../README.md#decision-model-experiments).

This is the variant without reasoning from OpenJev-RLCD (arXiv 2609.38850).
A LoRA adapter is fine-tuned with Brier loss on the decision model's first
yes/no token. The base model still generates the answer, and the adapter
only selects context.

1. Prepare JSONL with prompts and labels. A positive label corresponds to a
   chunk from a question's gold document or an edge or entity extracted from
   such a chunk. The script reads `question`, `messages`, `label`, and
   optional `p_yes` for cross-checking against the vLLM cache.

2. Train the adapter. You need a GPU, torch, `transformers<5`, and `peft`.
   If `p_yes` is present, the script checks P(Y) against the vLLM cache.
   A discrepancy of more than about 0.02 indicates a prompt or template mismatch.

   ```bash
   python engines/ragu/extensions/train_brier_readout.py \
     --model "/path/to/meno-lite-0.1" \
     --train decisions_train.jsonl \
     --train-ids 0-449 --val-ids 450-499 \
     --out adapters/meno-brier
   ```

3. Start vLLM with `--enable-lora --max-lora-rank 16 --lora-modules
   meno-brier=<path>`. Generate answers with `--decision-model-name meno-brier`
   and `--assistant-model-name meno-lite-0.1`. Select the threshold on the
   development set.

Use different questions for training and validation, preferably from
different datasets. Preserve the positive sampling rate to keep the model
calibrated. The labels are weak because a chunk from the target paragraph
may still be unnecessary to answer the question.
