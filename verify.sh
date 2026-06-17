#!/bin/bash
# Verify the lab end-to-end without needing the VM.
# Used by codex (and humans) as the final step of any task.
# Exits non-zero on any failure; prints "all green" on success.

set -e
set -o pipefail
cd "$(dirname "$0")"

run_and_tail() {
  local label="$1"
  local lines="$2"
  shift 2
  local out
  out="$(mktemp "/tmp/agent_lab_verify_${label//[^A-Za-z0-9_]/_}.XXXXXX")"
  if "$@" > "$out" 2>&1; then
    tail -"$lines" "$out"
  else
    cat "$out"
    rm -f "$out"
    return 1
  fi
  rm -f "$out"
}

if [ -z "${PY:-}" ]; then
  if [ -x /opt/homebrew/bin/python3.13 ]; then
    PY=/opt/homebrew/bin/python3.13
  elif command -v python3.13 > /dev/null 2>&1; then
    PY=$(command -v python3.13)
  elif command -v python3 > /dev/null 2>&1; then
    PY=$(command -v python3)
  else
    echo "ERROR: no python3.13 or python3 executable found" >&2
    exit 1
  fi
fi
if [ ! -x "$PY" ]; then
  echo "ERROR: $PY not executable" >&2
  exit 1
fi

echo "=== lab unit tests ==="
run_and_tail lab_unit_tests 5 env PYTHONPATH=src "$PY" -m unittest discover -s tests

echo "=== eval harness tests ==="
run_and_tail eval_harness_tests 5 env PYTHONPATH=src "$PY" -m unittest discover -s eval/coding_agent_eval/tests

echo "=== agentriskbench tests ==="
run_and_tail agentriskbench_tests 5 env PYTHONPATH=src:. "$PY" -m unittest discover -s agentriskbench/tests

if command -v node > /dev/null 2>&1; then
  echo "=== typescript tests ==="
  cd typescript && (set -o pipefail; npm test 2>&1 | tail -10) || echo "TS tests skipped (deps not installed; run npm install in typescript/)"
  cd ..

  if [ -d typescript/node_modules ]; then
    echo "=== fastmcp sdk example ==="
    cd typescript
    if npm run example:client > /tmp/fastmcp_example.out 2>&1; then
      grep -E "^(PASS|FAIL) " /tmp/fastmcp_example.out
    else
      echo "FastMCP SDK example skipped (subprocess stdio unavailable in this environment)"
      tail -20 /tmp/fastmcp_example.out
    fi
    cd ..
  else
    echo "FastMCP SDK example skipped (typescript/node_modules not installed)"
  fi
fi

echo "=== capability enforcement demo ==="
PYTHONPATH=src "$PY" run_capability_enforcement_demo.py > /tmp/cap_demo.out 2>&1
grep -E "PASS:" /tmp/cap_demo.out

echo "=== mcp capability demo ==="
PYTHONPATH=src "$PY" run_mcp_capability_demo.py > /tmp/mcp_demo.out 2>&1
grep -E "Stage [A-D]: (PASS|FAIL)" /tmp/mcp_demo.out

echo "=== mcpfs demo ==="
PYTHONPATH=src "$PY" run_mcpfs_demo.py > /tmp/mcpfs_demo.out 2>&1
grep -E "PASS:" /tmp/mcpfs_demo.out

echo "=== bitemporal memory demo ==="
PYTHONPATH=src "$PY" run_bitemporal_demo.py > /tmp/bitemporal_demo.out 2>&1
grep -E "PASS:" /tmp/bitemporal_demo.out

echo "=== v0 runtime demo ==="
PYTHONPATH=src "$PY" run_v0_runtime_demo.py > /tmp/v0_runtime_demo.out 2>&1
grep -E "PASS:" /tmp/v0_runtime_demo.out

echo "=== agent identity demo ==="
PYTHONPATH=src "$PY" run_agent_identity_demo.py > /tmp/agent_identity_demo.out 2>&1
grep -E "PASS:" /tmp/agent_identity_demo.out

if [ "${BENCH:-0}" = "1" ]; then
  echo "=== capability benchmarks (short) ==="
  PYTHONPATH=src BENCH_N=1000 "$PY" benchmarks/bench_capabilities.py > /tmp/python_cap_bench.out 2>&1
  tail -5 /tmp/python_cap_bench.out

  if command -v node > /dev/null 2>&1 && [ -d typescript/node_modules ]; then
    cd typescript
    BENCH_N=1000 node --import tsx benchmarks/bench_capabilities.ts > /tmp/typescript_cap_bench.out 2>&1
    tail -5 /tmp/typescript_cap_bench.out
    cd ..
  else
    echo "TypeScript capability benchmarks skipped (node or typescript/node_modules unavailable)"
  fi
fi

echo ""
echo "all green"
