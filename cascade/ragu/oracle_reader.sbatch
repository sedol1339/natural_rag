#!/usr/bin/env bash
# Reader ceiling on an ideal context (engines/ragu/local/oracle_reader.py), Meno-Lite on vLLM.
#
#   DATASET_NAME="$JSONL_DATASET" sbatch cascade/ragu/oracle_reader.sbatch [ids] [kinds...]
#
# Defaults: questions 100-497, kinds docs facts noisy. A smoke on the first ten
# questions runs first and stops the job if they are not answered. Answered
# questions are skipped, so resubmitting resumes. Score the saved answers with
# python -m natural_rag_evals evaluate.
#
#SBATCH --job-name=dm_oracle
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --chdir=/userspace/sse/dm_engine/natural_rag
#SBATCH --output=/userspace/sse/dm_engine/logs/oracle_%j.log
#SBATCH --error=/userspace/sse/dm_engine/logs/oracle_%j.err
set -uo pipefail

DATASET_NAME="${DATASET_NAME:?Укажите имя датасета в datasets/}"

IDS="${1:-100-497}"
shift || true
KINDS=("$@")
[ "${#KINDS[@]}" -gt 0 ] || KINDS=(docs facts noisy)

W=/userspace/sse/dm_engine
project_root="${PROJECT_ROOT:-${W}/natural_rag}"
# torch must match the node driver (CUDA 12.6): env ragu has a CUDA 13.0 build and fails.
SERVE_ENV=/userspace/sse/.conda/envs/gb_ragu
RUN_ENV=/userspace/sse/.conda/envs/ragu_dev
MODEL=/userspace/kms/models/meno-lite-0.1
PORT=8711

source "$project_root/cascade/job.sh" || exit 1
cascade_environment
export HF_HOME="$W/cache/hf" XDG_CACHE_HOME="$W/cache/xdg" VLLM_CACHE_ROOT="$W/cache/vllm"
export PYTHONUTF8=1
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$W/logs"

hostname
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

source "$project_root/cascade/services.sh" || exit 1
trap stop_services EXIT
# Не принять ответ чужого сервера на фиксированном порту за готовность своего.
find_free_port "$RUN_ENV/bin/python" "$PORT" 1 >/dev/null || exit 1
oracle_log="$W/logs/vllm_${SLURM_JOB_ID}.log"
start_vllm "$oracle_log" 1800 "http://127.0.0.1:$PORT/v1/models" \
  "$SERVE_ENV/bin/vllm" "$MODEL" --served-model-name meno-lite-0.1 \
  --port "$PORT" --max-model-len 32768 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --dtype bfloat16 --max-logprobs 20 || {
    tail -30 "$oracle_log"
    exit 1
}
echo "vLLM up: $(date '+%F %T')"

# The decision model reads first-token logprobs: stop now if the server does not return them.
PROBE=$(curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"meno-lite-0.1","messages":[{"role":"user","content":"Answer Y or N: is 2+2=4?"}],"max_tokens":1,"logprobs":true,"top_logprobs":20}')
if ! echo "$PROBE" | grep -Eq '"top_logprobs": *\[ *\{'; then
  echo "logprobs probe failed: ${PROBE:0:400}"; exit 1
fi
echo "logprobs ok"

export PYTHONPATH="${project_root}:$W/RAGU"
PY="$RUN_ENV/bin/python"
START="${IDS%-*}"
SMOKE="${START}-$((START + 9))"
"$PY" -u "${project_root}/engines/ragu/local/oracle_reader.py" --dataset "$DATASET_NAME" docs --ids "$SMOKE" --base-url "http://127.0.0.1:${PORT}/v1" || exit 1
ANSWERED=$(ls "${project_root}"/generated/"ragu_${DATASET_NAME}__meno_oracle_docs/${DATASET_NAME}/gpt-oss-20b/answers"/*.txt 2>/dev/null | wc -l)
if [ "$ANSWERED" -lt 10 ]; then
  echo "smoke failed: $ANSWERED answers"; exit 1
fi
echo "smoke ok: $(date '+%F %T')"

"$PY" -u "${project_root}/engines/ragu/local/oracle_reader.py" --dataset "$DATASET_NAME" "${KINDS[@]}" --ids "$IDS" --base-url "http://127.0.0.1:${PORT}/v1"
RC=$?
echo "done rc=$RC: $(date '+%F %T')"
[ "$RC" = 0 ] && touch "$W/logs/oracle_${IDS}.done"
exit "$RC"
