#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VM_HOST_VALUE="${VM_HOST:-max@192.168.64.8}"
TASKS="eval/coding_agent_eval/tasks/"
OUTPUT="/tmp/eval_results"
LOCAL_RESULTS="./eval_results"

usage() {
  echo "Usage: ./run_vm_eval.sh [--tasks tasks/] [--output /tmp/eval_results] [VM_HOST=max@192.168.64.8]"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tasks)
      TASKS="$2"
      shift 2
      ;;
    --output)
      OUTPUT="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      VM_HOST_VALUE="$1"
      shift
      ;;
  esac
done

echo "==> Syncing lab to ${VM_HOST_VALUE}:~/agent-lab/"
rsync -av --delete --exclude __pycache__ --exclude .git "${LAB_ROOT}/" "${VM_HOST_VALUE}:~/agent-lab/"

echo "==> Running eval on VM"
ssh "${VM_HOST_VALUE}" "cd ~/agent-lab && PYTHONPATH=src python3.13 -m eval.coding_agent_eval.run_eval --tasks ${TASKS} --config eval/coding_agent_eval/agents.json --baselines claude_code codex_cli --treatment mcpfs_treatment --output ${OUTPUT}"

echo "==> Syncing results back"
mkdir -p "${LOCAL_RESULTS}"
rsync -av "${VM_HOST_VALUE}:${OUTPUT}/" "${LOCAL_RESULTS}/"

echo "Results at ./eval_results/REPORT.md"
