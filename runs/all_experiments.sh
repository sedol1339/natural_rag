#!/usr/bin/env bash
set -euo pipefail

source runs/common.sh

# RAGU, GigaChat и локальный графовый поиск
DATASET_NAME=bl_medium
source engines/ragu/configs/ragu_gigachat_local.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"

# Dense, GigaChat и локальный эмбеддер
DATASET_NAME=bl_medium
source engines/dense/configs/dense_gigachat_128.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"

# FastGraphRAG, GigaChat и локальный эмбеддер
DATASET_NAME=bl_medium
source engines/fast_graphrag/configs/fast_graphrag_gigachat.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"

# Wikontic с локальной GigaChat и Qdrant в каталоге индекса.
if [[ ${RUN_WIKONTIC:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/wikontic/configs/wikontic_gigachat.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Агент с локальной GigaChat через vLLM. Включить явно.
if [[ ${RUN_AGENT:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_gigachat_bash.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Бейзлайн без корпуса через OpenRouter. Включить явно.
if [[ ${RUN_NOCORPUS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/nocorpus/configs/nocorpus_gpt_6_2_sol.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 300
  stop_rest_api
  OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" \
    python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Bash-агент с Qwen3.5-9B через OpenRouter.
if [[ ${RUN_AGENT_QWEN:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_qwen3_5_9b_bash.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" \
    python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Bash-агент с Qwen3.5-9B и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_QWEN_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_qwen3_5_9b_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" \
    python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Bash-агент с DeepSeek V4.1 Flash 1017 через OpenRouter.
if [[ ${RUN_AGENT_DEEPSEEK:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_deepseek_v4_1_flash_1017_bash.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" \
    python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Bash-агент с DeepSeek V4.1 Flash 1017 и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_DEEPSEEK_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_deepseek_v4_1_flash_1017_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" \
    python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi

# Bash-агент с GPT-6.2 Sol и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_SOL_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_gpt_6_2_sol_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  OPENAI_API_KEY="${OPENROUTER_KEY:?Укажите OPENROUTER_KEY}" \
    python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
fi
