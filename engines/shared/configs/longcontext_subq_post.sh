source engines/shared/run.sh || return
CONFIG_NAME=longcontext_subq_post
CONFIG_DESCRIPTION='Model (inference): SubQ Savant 1.5 via OpenRouter
Inference: llms.txt, full corpus sorted by title, agent description, question.'
USE_INDEX=(plain:/index llms:/llms)

run_rest_api() {
  run_longcontext_api subquadratic/subq-savant-1.5 post
}
