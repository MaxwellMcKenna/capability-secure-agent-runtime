#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

if [[ -z "${DEEPSEEK_API:-}" && -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "DEEPSEEK_API or DEEPSEEK_API_KEY must be set." >&2
  exit 2
fi

WAVE="${1:?usage: tools/start_deepseek_wave.sh WAVE [START_TASK] [END_TASK]}"
START_TASK="${2:-}"
END_TASK="${3:-}"
REPAIR_ATTEMPTS="${DEEPSEEK_REPAIR_ATTEMPTS:-5}"
RESCUE_ATTEMPTS="${DEEPSEEK_RESCUE_ATTEMPTS:-2}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
MANIFEST="deepseek_tasks/AI_NATIVE_WAVE${WAVE}_MANIFEST.json"
CONSOLE_LOG="logs/deepseek_wave${WAVE}_console_${STAMP}.log"
PROGRESS_FILE="logs/deepseek_progress.json"
STREAM_ARGS=()
RANGE_ARGS=()

if [[ ! -f "$MANIFEST" ]]; then
  echo "missing manifest: $MANIFEST" >&2
  exit 2
fi

if [[ -n "$START_TASK" ]]; then
  RANGE_ARGS+=(--start "$START_TASK")
fi
if [[ -n "$END_TASK" ]]; then
  RANGE_ARGS+=(--end "$END_TASK")
fi
if [[ "${DEEPSEEK_STREAM:-1}" != "0" ]]; then
  STREAM_ARGS=(--stream)
fi

nohup python3 tools/run_deepseek_manifest.py \
  --workspace "$ROOT" \
  --manifest "$MANIFEST" \
  --model "${DEEPSEEK_MODEL:-deepseek-v4-pro}" \
  "${RANGE_ARGS[@]}" \
  --repair-attempts "$REPAIR_ATTEMPTS" \
  --rescue-attempts "$RESCUE_ATTEMPTS" \
  "${STREAM_ARGS[@]}" \
  --progress-file "$PROGRESS_FILE" \
  > "$CONSOLE_LOG" 2>&1 &

PID="$!"
echo "$PID" > "logs/deepseek_wave${WAVE}.pid"

echo "Started DeepSeek wave${WAVE}"
echo "pid: $PID"
echo "console log: $CONSOLE_LOG"
echo "progress: $PROGRESS_FILE"
echo
echo "Watch it live with:"
echo "  python3 tools/watch_deepseek_progress.py"
