#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VM_USER="${DEEPSEEK_VM_USER:-max}"
VM_HOST="${DEEPSEEK_VM_HOST:-192.168.64.8}"
VM_DIR="${DEEPSEEK_VM_DIR:-/home/max/agent-lab/projects/agent-environment-lab}"
VM_KEY="${DEEPSEEK_VM_KEY:-$HOME/.ssh/agent-lab/agent_vm_ed25519}"
START_WAVE="${1:-11}"
END_WAVE="${2:-19}"
START_TASK="${3:-${DEEPSEEK_START_TASK:-}}"
REPAIR_ATTEMPTS="${DEEPSEEK_REPAIR_ATTEMPTS:-5}"
RESCUE_ATTEMPTS="${DEEPSEEK_RESCUE_ATTEMPTS:-2}"

SSH=(ssh -i "$VM_KEY" -o ConnectTimeout=12)
REMOTE="${VM_USER}@${VM_HOST}"

FILES=(
  tools/deepseek_runner.py
  tools/run_deepseek_manifest.py
  tools/run_deepseek_autopilot.py
  tools/start_deepseek_autopilot.sh
  tools/start_deepseek_wave.sh
  tools/start_deepseek_wave10.sh
  tools/watch_deepseek_progress.py
  tools/generate_deepseek_wave_manifests.py
)

while IFS= read -r -d '' file; do
  FILES+=("$file")
done < <(find deepseek_tasks -maxdepth 1 \( -name 'AI_NATIVE_WAVE*_MANIFEST.json' -o -name 'DS-[0-9][0-9][0-9]-*.md' \) -print0 | sort -z)

echo "Syncing ${#FILES[@]} autopilot files to ${REMOTE}:${VM_DIR}"
"${SSH[@]}" "$REMOTE" "mkdir -p '$VM_DIR'"
rsync -azR -e "ssh -i '$VM_KEY' -o ConnectTimeout=12" "${FILES[@]}" "${REMOTE}:${VM_DIR}/"

echo "Starting DeepSeek autopilot on VM wave${START_WAVE}..wave${END_WAVE}"
if [[ -n "$START_TASK" ]]; then
  echo "Resuming first wave at $START_TASK"
fi
"${SSH[@]}" "$REMOTE" "cd '$VM_DIR' && chmod +x tools/deepseek_runner.py tools/run_deepseek_manifest.py tools/run_deepseek_autopilot.py tools/start_deepseek_autopilot.sh tools/start_deepseek_wave.sh tools/start_deepseek_wave10.sh tools/watch_deepseek_progress.py tools/generate_deepseek_wave_manifests.py && DEEPSEEK_REPAIR_ATTEMPTS='$REPAIR_ATTEMPTS' DEEPSEEK_RESCUE_ATTEMPTS='$RESCUE_ATTEMPTS' tools/start_deepseek_autopilot.sh '$START_WAVE' '$END_WAVE' '$START_TASK'"

echo
echo "Watch current task:"
echo "  ssh -i '$VM_KEY' $REMOTE \"cd '$VM_DIR' && python3 tools/watch_deepseek_progress.py\""
echo
echo "Watch overall autopilot:"
echo "  ssh -i '$VM_KEY' $REMOTE \"cd '$VM_DIR' && latest=\\\$(ls -t logs/deepseek_autopilot_*.log | head -1) && tail -f \\\"\\\$latest\\\"\""
