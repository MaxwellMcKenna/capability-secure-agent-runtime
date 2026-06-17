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

START_WAVE="${1:-11}"
END_WAVE="${2:-19}"
START_TASK="${3:-${DEEPSEEK_START_TASK:-}}"
REPAIR_ATTEMPTS="${DEEPSEEK_REPAIR_ATTEMPTS:-5}"
RESCUE_ATTEMPTS="${DEEPSEEK_RESCUE_ATTEMPTS:-2}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
CONSOLE_LOG="logs/deepseek_autopilot_${START_WAVE}_${END_WAVE}_${STAMP}.log"
PROGRESS_FILE="logs/deepseek_autopilot_progress.json"
WAVE_PROGRESS_FILE="logs/deepseek_progress.json"
STREAM_ARGS=()
if [[ "${DEEPSEEK_STREAM:-1}" != "0" ]]; then
  STREAM_ARGS=(--stream)
fi
TASK_ARGS=()
if [[ -n "$START_TASK" ]]; then
  TASK_ARGS=(--start-task "$START_TASK")
fi

nohup python3 tools/run_deepseek_autopilot.py \
  --workspace "$ROOT" \
  --start-wave "$START_WAVE" \
  --end-wave "$END_WAVE" \
  "${TASK_ARGS[@]}" \
  --model "${DEEPSEEK_MODEL:-deepseek-v4-pro}" \
  --repair-attempts "$REPAIR_ATTEMPTS" \
  --rescue-attempts "$RESCUE_ATTEMPTS" \
  "${STREAM_ARGS[@]}" \
  --progress-file "$PROGRESS_FILE" \
  --wave-progress-file "$WAVE_PROGRESS_FILE" \
  > "$CONSOLE_LOG" 2>&1 &

PID="$!"
echo "$PID" > logs/deepseek_autopilot.pid

echo "Started DeepSeek autopilot wave${START_WAVE}..wave${END_WAVE}"
if [[ -n "$START_TASK" ]]; then
  echo "resume task: $START_TASK"
fi
echo "pid: $PID"
echo "console log: $CONSOLE_LOG"
echo "overall progress: $PROGRESS_FILE"
echo "current wave progress: $WAVE_PROGRESS_FILE"
echo
echo "Watch current task live with:"
echo "  python3 tools/watch_deepseek_progress.py"
echo
echo "Watch autopilot log with:"
echo "  tail -f $CONSOLE_LOG"
echo
echo "Repair attempts per task: $REPAIR_ATTEMPTS (override with DEEPSEEK_REPAIR_ATTEMPTS=N)."
echo "Wave rescue attempts per failed task: $RESCUE_ATTEMPTS (override with DEEPSEEK_RESCUE_ATTEMPTS=N)."
