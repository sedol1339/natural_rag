#!/usr/bin/env bash
set -euo pipefail

source runs/common.sh
start_llm_proxy

# RAGU, Qwen3.6-35B-A3B и локальный графовый поиск с контекстом 30k
DATASET_NAME=bl_medium
source engines/ragu/configs/ragu_local_30k.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_models

# RAGU с контекстом 12k на готовом индексе ragu_local_30k
DATASET_NAME=bl_medium
source engines/ragu/configs/ragu_local_12k.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_models

# RAGU с контекстом 8k на готовом индексе ragu_local_30k
DATASET_NAME=bl_medium
source engines/ragu/configs/ragu_local_8k.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_models

# Dense, Qwen3.6-35B-A3B и локальный эмбеддер
DATASET_NAME=bl_medium
source engines/dense/configs/dense_128.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_models

# BM25, Qwen3.6-35B-A3B и лексический поиск. Включить явно.
if [[ ${RUN_BM25:-0} == 1 ]]; then
  DATASET_NAME=${BM25_DATASET:-bl_medium}
  source engines/bm25/configs/bm25.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# BM25 с Qwen3-Reranker-0.6B на готовом индексе bm25. Включить явно.
if [[ ${RUN_BM25_RERANK:-0} == 1 ]]; then
  DATASET_NAME=${BM25_RERANK_DATASET:-bl_medium}
  source engines/bm25/configs/bm25_rerank.sh
  USE_INDEX=bm25
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Dense 512 с Qwen3-Reranker-0.6B. Включить явно.
if [[ ${RUN_DENSE_RERANK:-0} == 1 ]]; then
  DATASET_NAME=${DENSE_RERANK_DATASET:-bl_medium}
  source engines/dense/configs/dense_512_rerank.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Dense 512 и BM25 с RRF и Qwen3-Reranker-0.6B. Включить явно.
if [[ ${RUN_DENSE_BM25_RERANK:-0} == 1 ]]; then
  DATASET_NAME=${DENSE_BM25_RERANK_DATASET:-bl_medium}
  source engines/dense/configs/dense_512_bm25_rerank.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Dense 512 без инструкций из agent_description.txt. Включить явно.
if [[ ${RUN_DENSE_NO_AGENT_DESCRIPTION:-0} == 1 ]]; then
  DATASET_NAME=${DENSE_NO_AGENT_DESCRIPTION_DATASET:-bl_medium}
  source engines/dense/configs/dense_512_ND.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" "${DENSE_DATASET_ARGS[@]}" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" "${DENSE_DATASET_ARGS[@]}" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" "${DENSE_DATASET_ARGS[@]}" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Hierarchical, Qwen3.6-35B-A3B для индексации и инференса. Включить явно.
if [[ ${RUN_HIERARCHICAL:-0} == 1 ]]; then
  DATASET_NAME=${HIERARCHICAL_DATASET:-bl_medium}
  source engines/hierarchical/configs/hierarchical.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# FastGraphRAG, Qwen3.6-35B-A3B и локальный эмбеддер
DATASET_NAME=bl_medium
source engines/fast_graphrag/configs/fast_graphrag.sh
source runs/set_paths.sh
run_rest_api
python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
stop_rest_api
source runs/serve_judge.sh
python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
stop_models

# Wikontic с локальной Qwen3.6-35B-A3B и Qdrant в каталоге индекса.
if [[ ${RUN_WIKONTIC:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/wikontic/configs/wikontic.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Агент с локальной Qwen3.6-35B-A3B через vLLM с MTP. Включить явно.
if [[ ${RUN_AGENT:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_bash_thinking.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с локальной Qwen без thinking и обязательным первым вызовом инструмента.
if [[ ${RUN_AGENT_TOOLS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_bash_tools.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с десятью фрагментами Dense в начальном контексте.
if [[ ${RUN_DENSE_AGENT_TOOLS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_dense_bash_tools.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с десятью фрагментами Dense и введением llms.txt через OpenRouter.
if [[ ${RUN_DENSE_AGENT_TOOLS_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_dense_bash_tools_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с Dense, llms.txt и дополнительными документами Reasoning over Corpus.
if [[ ${RUN_DENSE_AGENT_TOOLS_ROC:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_dense_bash_tools_roc.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с thinking, десятью фрагментами Dense и введением llms.txt.
if [[ ${RUN_DENSE_AGENT_THINKING_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_dense_bash_thinking_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Агент с обязательным первым вызовом инструмента, Dense и llms.txt.
if [[ ${RUN_DENSE_AGENT_GREP_TOOLS_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_dense_grep_tools_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR"
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Бейзлайн без корпуса через OpenRouter. Включить явно.
if [[ ${RUN_NOCORPUS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/nocorpus/configs/nocorpus_gpt_6_2_sol.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 300
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с Qwen3.5-9B через OpenRouter.
if [[ ${RUN_AGENT_QWEN:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_qwen3_5_9b_bash.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с Qwen3.5-9B и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_QWEN_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_qwen3_5_9b_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с DeepSeek V4.1 Flash 1017 через OpenRouter.
if [[ ${RUN_AGENT_DEEPSEEK:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_deepseek_v4_1_flash_1017_bash.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с DeepSeek V4.1 Flash 1017 и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_DEEPSEEK_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_deepseek_4.1_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с GPT-6.2 Sol и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_SOL_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_gpt_6_2_sol_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с GPT-6.3 Astra и введением llms.txt через OpenRouter.
if [[ ${RUN_AGENT_ASTRA_LLMS:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_gpt_6_3_astra_bash_llms.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi

# Bash-агент с GPT-6.2 Sol и llms.txt без agent_description.txt.
if [[ ${RUN_AGENT_SOL_LLMS_ND:-0} == 1 ]]; then
  DATASET_NAME=bl_medium
  source engines/agent/configs/agent_gpt_6_2_sol_bash_llms_ND.sh
  source runs/set_paths.sh
  run_rest_api
  python -m natural_rag_evals index --dataset "$DATASET_NAME" "${AGENT_DATASET_ARGS[@]}" --index-timeout 0 --run-dir "$OUTPUT_DIR"
  python -m natural_rag_evals infer --dataset "$DATASET_NAME" "${AGENT_DATASET_ARGS[@]}" --answers "$ANSWERS_DIR" --answer-timeout 2400
  stop_rest_api
  source runs/serve_judge.sh
  python -m natural_rag_evals evaluate --dataset "$DATASET_NAME" "${AGENT_DATASET_ARGS[@]}" --answers "$ANSWERS_DIR" --out "$EVAL_DIR" "${JUDGE_ARGS[@]}"
  stop_models
fi
