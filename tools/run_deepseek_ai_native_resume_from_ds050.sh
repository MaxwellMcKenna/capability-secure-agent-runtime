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

echo "=== AI-NATIVE RESUME FROM DS-050 START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
python3 tools/deepseek_runner.py \
  --workspace "$ROOT" \
  --task-file deepseek_tasks/DS-050-grand-demo.md \
  --model deepseek-v4-pro \
  --max-output-tokens 32000 \
  --save-response logs/DS-050_response.txt \
  --files src/agent_environment_lab/ai_native/__init__.py
echo "=== DS-050 DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "=== AI-NATIVE RESUME FROM DS-050 COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
