#!/usr/bin/env bash
# ACE-Step 1.5 autorun for Linux with AMD ROCm.
set -Eeuo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
PORT=7860
HOST="127.0.0.1"
LANGUAGE="en"
INIT_LLM=true
OFFLINE="${ACESTEP_OFFLINE:-1}"
DIT_MODEL="${ACESTEP_CONFIG_PATH:-acestep-v15-turbo}"
LM_MODEL="${ACESTEP_LM_MODEL_PATH:-acestep-5Hz-lm-1.7B}"
BACKEND="${ACESTEP_LM_BACKEND:-pt}"

usage() {
    cat <<'EOF'
ACE-Step 1.5 — автоматический запуск с AMD ROCm

Использование:
  ./start_acestep_rocm.sh [опции]

Опции:
  -h, --help           Показать эту справку и выйти
  --port ПОРТ          Порт веб-интерфейса (по умолчанию: 7860)
  --host АДРЕС         Адрес прослушивания (по умолчанию: 127.0.0.1)
  --language КОД       Язык интерфейса: en, zh, he или ja
  --no-lm              Не загружать языковую модель (режим DiT-only)
  --online             Разрешить скачивание моделей из сети

Переменные окружения:
  ACESTEP_OFFLINE=0         Разрешить обращения к сети (как --online)
  ACESTEP_CONFIG_PATH       Другая DiT-модель
  ACESTEP_LM_MODEL_PATH     Другая LM-модель
  ACESTEP_LM_BACKEND        LM-бэкенд (по умолчанию: pt)
  ACESTEP_COMPILE_MODEL=1   Включить torch.compile

После запуска откройте http://127.0.0.1:7860/
Остановка: Ctrl+C. Руководство: USER_GUIDE_RU.md.

Важно: скрипт использует существующий .venv напрямую и не запускает
uv sync/uv run, чтобы случайно не заменить ROCm-сборку PyTorch на CUDA.
EOF
}

fail() {
    printf 'Ошибка: %s\n' "$1" >&2
    exit 1
}

require_value() {
    [[ $# -ge 2 && -n "$2" ]] || fail "для $1 требуется значение"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --port)
            require_value "$@"
            PORT="$2"
            shift 2
            ;;
        --host)
            require_value "$@"
            HOST="$2"
            shift 2
            ;;
        --language)
            require_value "$@"
            LANGUAGE="$2"
            shift 2
            ;;
        --no-lm)
            INIT_LLM=false
            shift
            ;;
        --online)
            OFFLINE=0
            shift
            ;;
        *)
            printf 'Ошибка: неизвестная опция: %s\n\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ "$PORT" =~ ^[0-9]+$ ]] || fail "порт должен быть числом"
((PORT >= 1 && PORT <= 65535)) || fail "порт должен быть от 1 до 65535"
case "$LANGUAGE" in
    en|zh|he|ja) ;;
    *) fail "поддерживаемые языки интерфейса: en, zh, he, ja" ;;
esac
[[ "$OFFLINE" == "0" || "$OFFLINE" == "1" ]] || fail "ACESTEP_OFFLINE должен быть 0 или 1"
[[ -x "$PYTHON" ]] || fail "не найден $PYTHON; установите ROCm-зависимости согласно USER_GUIDE_RU.md"

ROCM_LIB="$PROJECT_ROOT/runtime/rocm-7.2/lib"
if [[ -d "$ROCM_LIB" ]]; then
    export LD_LIBRARY_PATH="$ROCM_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ "$OFFLINE" == "1" ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
else
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
fi
export ACESTEP_LM_BACKEND="$BACKEND"
export ACESTEP_COMPILE_MODEL="${ACESTEP_COMPILE_MODEL:-0}"
export PYTHONDONTWRITEBYTECODE=1

ARGS=(
    -m acestep.acestep_v15_pipeline
    --port "$PORT"
    --server-name "$HOST"
    --language "$LANGUAGE"
    --init_service true
    --init_llm "$INIT_LLM"
    --backend "$BACKEND"
    --device cuda
    --config_path "$DIT_MODEL"
)
if [[ "$INIT_LLM" == "true" ]]; then
    ARGS+=(--lm_model_path "$LM_MODEL")
fi

printf 'ACE-Step 1.5: http://%s:%s/\n' "$HOST" "$PORT"
printf 'DiT: %s; LM: %s; бэкенд: %s\n' "$DIT_MODEL" "$LM_MODEL" "$BACKEND"
printf 'Остановка: Ctrl+C\n'

cd "$PROJECT_ROOT"
exec "$PYTHON" "${ARGS[@]}"
