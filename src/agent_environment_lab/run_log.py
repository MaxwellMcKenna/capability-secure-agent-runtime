"""
Append-only experiment run log.

Every time the harness scores a plan against a scenario we can call
`append_run` to capture the result as a JSONL row. This is the raw audit trail
that analyze.py reads later. Never edit runs.jsonl by hand.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_environment_lab.models import Plan, SimulationResult


DEFAULT_LOG_PATH = Path(__file__).resolve().parents[2] / "experiments" / "runs.jsonl"


def append_run(
    scenario: str,
    approach: str,
    plan: Plan,
    result: SimulationResult,
    sample_id: int = 1,
    metadata: dict[str, Any] | None = None,
    log_path: Path | None = None,
) -> None:
    """
    Append a single run record to runs.jsonl.

    approach should be one of: 'naive', 'llm_baseline', 'semantic_planner'.
    sample_id distinguishes multiple samples of the same (scenario, approach);
    deterministic approaches should always pass 1.
    """
    path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenario": scenario,
        "approach": approach,
        "sample_id": sample_id,
        "plan_name": plan.name,
        "actions": [
            {
                "kind": action.kind,
                "target_id": action.target_id,
                "params": action.params,
            }
            for action in plan.actions
        ],
        "total_score": result.total_score,
        "verifier_breakdown": [
            {
                "name": verifier.name,
                "applicable": verifier.applicable,
                "passed": verifier.passed,
                "score_delta": verifier.score_delta,
            }
            for verifier in result.verifier_results
        ],
        "metadata": metadata or {},
    }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def read_runs(log_path: Path | None = None) -> list[dict[str, Any]]:
    """Load all run records from runs.jsonl. Returns empty list if the file is missing."""
    path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records
