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
  echo "DEEPSEEK_API or DEEPSEEK_API_KEY must be set in the VM environment." >&2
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

if [[ "${RUN_DS006:-1}" = "1" ]]; then
  run_task DS-006-007 deepseek_tasks/DS-006-007-agent-port-contract.md \
    src/agent_environment_lab/ai_native/__init__.py \
    src/agent_environment_lab/ai_native/intent_cell.py \
    src/agent_environment_lab/ai_native/state_capsule.py \
    src/agent_environment_lab/ai_native/capability_wallet.py \
    src/agent_environment_lab/models.py
else
  echo "=== DS-006-007 SKIPPED ==="
fi

if [[ "${RUN_DS008:-1}" = "1" ]]; then
  run_task DS-008-010 deepseek_tasks/DS-008-010-instruments-shadow-world.md \
    src/agent_environment_lab/ai_native/__init__.py \
    src/agent_environment_lab/ai_native/capability_wallet.py \
    src/agent_environment_lab/models.py
else
  echo "=== DS-008-010 SKIPPED ==="
fi

if [[ "${RUN_DS011:-1}" = "1" ]]; then
  run_task DS-011-012 deepseek_tasks/DS-011-012-affordance-miner-deal-demo.md \
    src/agent_environment_lab/ai_native/__init__.py \
    src/agent_environment_lab/ai_native/agent_port.py \
    src/agent_environment_lab/ai_native/contract.py \
    src/agent_environment_lab/ai_native/intent_cell.py \
    src/agent_environment_lab/ai_native/state_capsule.py \
    src/agent_environment_lab/ai_native/capability_wallet.py \
    src/agent_environment_lab/ai_native/shadow_world.py \
    src/agent_environment_lab/ai_native/instrument.py
else
  echo "=== DS-011-012 SKIPPED ==="
fi

echo "=== AI-NATIVE BATCH COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
