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

run_task DS-013 deepseek_tasks/DS-013-ledger-namespace.md \
  src/agent_environment_lab/ai_native/__init__.py \
  src/agent_environment_lab/ai_native/intent_cell.py \
  src/agent_environment_lab/ai_native/state_capsule.py \
  src/agent_environment_lab/ai_native/capability_wallet.py \
  src/agent_environment_lab/ai_native/contract.py \
  src/agent_environment_lab/ai_native/instrument.py

run_task DS-014 deepseek_tasks/DS-014-aid-daemon-cli.md \
  src/agent_environment_lab/ai_native/__init__.py \
  src/agent_environment_lab/ai_native/intent_cell.py \
  src/agent_environment_lab/ai_native/state_capsule.py \
  src/agent_environment_lab/ai_native/capability_wallet.py \
  src/agent_environment_lab/ai_native/contract.py \
  src/agent_environment_lab/ai_native/instrument.py \
  src/agent_environment_lab/ai_native/affordance_miner.py \
  src/agent_environment_lab/ai_native/causal_ledger.py \
  src/agent_environment_lab/ai_native/namespace.py

run_task DS-015 deepseek_tasks/DS-015-instrument-forge.md \
  src/agent_environment_lab/ai_native/__init__.py \
  src/agent_environment_lab/ai_native/instrument.py \
  src/agent_environment_lab/ai_native/shadow_world.py \
  src/agent_environment_lab/deepseek_client.py

echo "=== AI-NATIVE STAGE2 COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
