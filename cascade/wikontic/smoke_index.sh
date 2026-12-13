#!/usr/bin/env bash
# Проверить модель на десяти документах, прежде чем ставить в очередь на сутки.
#
# Полная индексация graphrag_bench_medical — около 22 часов и 25 тысяч вызовов
# LLM. Всё, что делает её бессмысленной, видно на первых документах: модель, чьи
# ответы не парсятся (граф выходит пустым), модель, сыплющая пустыми сущностями,
# неподнятый vLLM, неверный путь к contriever. Этот скрипт ловит такое за
# минуты.
#
# Индексирует во ВРЕМЕННЫЙ префикс `<RUN_ID>__smoke`, чтобы не смешивать пробу
# с боевым индексом, и заканчивает проверкой целостности.
#
# Смоучится тот же самый скрипт, который потом пойдёт в очередь — иначе проба
# проверяет не то, что запускается. Задаётся через SCRIPT:
#
#   SCRIPT=launch_wikontic_qwen.sh ./cascade/wikontic/smoke_index.sh
#
# Скрипт НЕ уходит в SLURM сам: он выполняет целевой файл через bash здесь же.
# На login-узле vLLM не поднимется, поэтому запускать через srun, на той же
# ноде, что зашита в целевом скрипте:
#
#   srun -p a100 -w ngpu06 bash -c \
#     'SCRIPT=launch_wikontic_qwen.sh ./cascade/wikontic/smoke_index.sh'
#
# Ненулевой код возврата означает: в очередь не ставить.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCRIPT="${SCRIPT:-run_universal_wikontic.sh}"
# Только эти сценарии передают --smoke в общий код до запуска сервисов.
case "$SCRIPT" in
    run_universal_wikontic.sh|launch_wikontic_gpt.sh|launch_wikontic_meno.sh|launch_wikontic_qwen.sh) ;;
    *) echo "Неизвестный пресет $SCRIPT" >&2; exit 2 ;;
esac
SMOKE_DOCS="${SMOKE_DOCS:-10}"
echo "=== Смоук индексации: $SCRIPT, $SMOKE_DOCS документов ==="
bash "$here/$SCRIPT" --smoke "$SMOKE_DOCS"
status=$?

echo
if [ ${status} -eq 0 ]; then
    echo "=== СМОУК ПРОЙДЕН. Проверьте результаты перед полным прогоном. ==="
    echo "Временные коллекции с суффиксом __smoke можно удалить."
else
    echo "=== СМОУК ПРОВАЛЕН (код ${status}). В очередь не ставить. ==="
    echo "Смотрите строки 'Graph health' и 'ИНДЕКС НЕПРИГОДЕН' в логе прогона."
    echo "Пустой граф при живом vLLM почти всегда означает, что ответы модели"
    echo "не парсятся — ищите 'Failed to parse JSON' и 'NO TRIPLETS STORED'."
fi
exit ${status}
