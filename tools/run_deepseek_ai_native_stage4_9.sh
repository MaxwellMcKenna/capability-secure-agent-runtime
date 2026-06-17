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

run_task DS-021 deepseek_tasks/DS-021-verifier-mesh.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/shadow_world.py
run_task DS-022 deepseek_tasks/DS-022-constraint-field.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/capability_wallet.py
run_task DS-023 deepseek_tasks/DS-023-commit-protocol.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/shadow_world.py src/agent_environment_lab/ai_native/verifier_mesh.py src/agent_environment_lab/ai_native/constraint_field.py
run_task DS-024 deepseek_tasks/DS-024-authority-audit.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/capability_wallet.py
run_task DS-025 deepseek_tasks/DS-025-supervisor-recovery.md src/agent_environment_lab/ai_native/__init__.py

run_task DS-026 deepseek_tasks/DS-026-peer-discovery.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-027 deepseek_tasks/DS-027-mesh-router.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/peer_discovery.py src/agent_environment_lab/ai_native/reputation.py src/agent_environment_lab/ai_native/market.py
run_task DS-028 deepseek_tasks/DS-028-capsule-sync.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/state_capsule.py
run_task DS-029 deepseek_tasks/DS-029-attention-scheduler.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-030 deepseek_tasks/DS-030-mesh-http-demo.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/agent_port_http.py src/agent_environment_lab/ai_native/daemon_http.py

run_task DS-031 deepseek_tasks/DS-031-escrow-ledger.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-032 deepseek_tasks/DS-032-dispute-resolver.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-033 deepseek_tasks/DS-033-market-clearing.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/market.py src/agent_environment_lab/ai_native/reputation.py
run_task DS-034 deepseek_tasks/DS-034-cost-model.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/instrument.py src/agent_environment_lab/ai_native/affordance_miner.py
run_task DS-035 deepseek_tasks/DS-035-economy-demo.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/market.py src/agent_environment_lab/ai_native/reputation.py src/agent_environment_lab/ai_native/escrow.py src/agent_environment_lab/ai_native/dispute.py

run_task DS-036 deepseek_tasks/DS-036-filesystem-adapter.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/state_capsule.py
run_task DS-037 deepseek_tasks/DS-037-git-adapter.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-038 deepseek_tasks/DS-038-device-affordance-bus.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-039 deepseek_tasks/DS-039-command-sandbox.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/capability_wallet.py
run_task DS-040 deepseek_tasks/DS-040-oldworld-demo.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/oldworld_filesystem.py src/agent_environment_lab/ai_native/oldworld_git.py src/agent_environment_lab/ai_native/device_bus.py src/agent_environment_lab/ai_native/command_sandbox.py

run_task DS-041 deepseek_tasks/DS-041-eval-harness.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-042 deepseek_tasks/DS-042-instrument-evolution.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/instrument.py src/agent_environment_lab/ai_native/instrument_forge.py
run_task DS-043 deepseek_tasks/DS-043-capability-graph.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-044 deepseek_tasks/DS-044-causal-memory-miner.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/causal_ledger.py
run_task DS-045 deepseek_tasks/DS-045-self-improvement-demo.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/instrument_evolution.py src/agent_environment_lab/ai_native/eval_harness.py src/agent_environment_lab/ai_native/capability_graph.py

run_task DS-046 deepseek_tasks/DS-046-benchmarks-scorecards.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-047 deepseek_tasks/DS-047-conformance-suite.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-048 deepseek_tasks/DS-048-cli-entrypoint.md src/agent_environment_lab/ai_native/__init__.py src/agent_environment_lab/ai_native/governance_cli.py
run_task DS-049 deepseek_tasks/DS-049-docs-runbook.md src/agent_environment_lab/ai_native/__init__.py
run_task DS-050 deepseek_tasks/DS-050-grand-demo.md src/agent_environment_lab/ai_native/__init__.py

echo "=== AI-NATIVE STAGE4-9 COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
