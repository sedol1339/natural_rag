source engines/shared/run.sh || return
CONFIG_NAME=llms
CONFIG_DESCRIPTION='In a single Bash session, Kimi K3 independently explores the corpus and writes llms.txt, a guide of up to 9,000 characters.'
INDEX_ONLY=1

run_rest_api() {
  run_corpus_index llms
}
