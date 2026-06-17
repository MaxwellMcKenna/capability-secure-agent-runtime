#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== AI-NATIVE REMAINING BACKLOG START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "workspace: $ROOT"
echo

echo "=== RUNNING STAGE 3 PLUS: DS-016..DS-020 ==="
tools/run_deepseek_ai_native_stage3_plus.sh
echo

echo "=== RUNNING STAGES 4..9: DS-021..DS-050 ==="
tools/run_deepseek_ai_native_stage4_9.sh
echo

echo "=== AI-NATIVE REMAINING BACKLOG COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
