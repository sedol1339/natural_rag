#!/usr/bin/env bash
# Не принимать путь к блокировке из окружения login-узла.
OWNER_FILE=

stop_wikontic() {
    # Освобождаем storage только после завершения Qdrant.
    stop_services
    if [[ -n "$OWNER_FILE" && -f "$OWNER_FILE" ]] &&
       [[ $(< "$OWNER_FILE") == "${SLURM_JOB_ID:-$$}" ]]; then
        rm -f "$OWNER_FILE"
    fi
}
trap stop_wikontic EXIT
