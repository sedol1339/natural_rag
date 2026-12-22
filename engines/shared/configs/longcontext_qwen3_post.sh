source engines/shared/run.sh || return
CONFIG_NAME=longcontext_qwen3_post
CONFIG_DESCRIPTION='Model (inference): Qwen3.6-35B-A3B via OpenRouter
Inference: llms.txt, full corpus sorted by title, agent description, question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api qwen/qwen3.6-35b-a3b post
}
