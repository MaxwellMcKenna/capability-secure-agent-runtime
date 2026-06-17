#!/bin/bash
set -euo pipefail

PYTHONPATH=src /opt/homebrew/bin/python3.13 -m eval.coding_agent_eval.run_eval \
  --tasks eval/coding_agent_eval/tasks/ \
  --baselines claude_code \
  --treatment mcpfs_treatment \
  --output /tmp/dry_run_results \
  --dry-run
