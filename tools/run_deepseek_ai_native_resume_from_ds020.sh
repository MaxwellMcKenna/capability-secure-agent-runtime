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

run_task() {
  local id="$1"
  local task_file="$2"
  shift 2
  echo "=== ${id} START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  python3 tools/deepseek_runner.py \
    --workspace "$ROOT" \
    --task-file "$task_file" \
    --model deepseek-v4-pro \
    --max-output-tokens 32000 \
    --save-response "logs/${id}_response.txt" \
    --files "$@"
  echo "=== ${id} DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
}

echo "=== AI-NATIVE RESUME FROM DS-020 START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

run_task DS-020 deepseek_tasks/DS-020-ai-native-mesh-demo.md \
  src/agent_environment_lab/ai_native/__init__.py \
  src/agent_environment_lab/ai_native/agent_port.py \
  src/agent_environment_lab/ai_native/capsule_transfer.py \
  src/agent_environment_lab/ai_native/daemon.py \
  src/agent_environment_lab/ai_native/daemon_http.py \
  src/agent_environment_lab/ai_native/instrument_forge.py \
  src/agent_environment_lab/ai_native/market.py \
  src/agent_environment_lab/ai_native/reputation.py \
  src/agent_environment_lab/ai_native/shadow_world.py \
  src/agent_environment_lab/ai_native/state_capsule.py

tools/run_deepseek_ai_native_stage4_9.sh

echo "=== AI-NATIVE RESUME FROM DS-020 COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
