source engines/shared/run.sh || return
CONFIG_NAME=longcontext_qwen4_pre_thinking
CONFIG_DESCRIPTION='Model (inference): Qwen4-35B-A3B FP8 via local vLLM (thinking high)
Inference: llms.txt, question, full corpus sorted by title, agent description, repeated question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api Qwen4-35B-A3B pre thinking
}
