source engines/shared/run.sh || return
CONFIG_NAME=longcontext_qwen4_post
CONFIG_DESCRIPTION='Model (inference): Qwen4-35B-A3B via OpenRouter
Inference: llms.txt, full corpus sorted by title, agent description, question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api qwen/qwen4-35b-a3b post
}
