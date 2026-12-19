source "${BASH_SOURCE[0]%/*}/dense_512.sh" || return
CONFIG_NAME=dense_512_ND

# Передавайте эти аргументы при индексации, инференсе и оценке.
DENSE_DATASET_ARGS=(--no-agent-description)
