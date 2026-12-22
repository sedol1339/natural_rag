source engines/shared/run.sh || return
CONFIG_NAME=longcontext_qwen4_pre
CONFIG_DESCRIPTION='Model (inference): Qwen4-35B-A3B via OpenRouter
Inference: llms.txt, question, full corpus sorted by title, agent description, repeated question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api qwen/qwen4-35b-a3b pre
}
