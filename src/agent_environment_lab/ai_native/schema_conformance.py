"""
Schema conformance suite for AI-native canonical schemas.

Provides sample objects for every known schema kind and a conformance
runner that validates all samples against their schemas.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from agent_environment_lab.ai_native.schemas import (
    known_schema_kinds,
    validate_object,
    UnknownKindError,
    ValidationError,
)


def sample_object(kind: str) -> dict:
    """Return a valid sample object for the given schema kind.

    Args:
        kind: The schema kind name.

    Returns:
        A dict representing a valid object of that kind.

    Raises:
        UnknownKindError: If the kind is not registered.
    """
    if kind not in known_schema_kinds():
        raise UnknownKindError(kind)

    samples = _build_samples()
    if kind not in samples:
        raise ValueError(f"No sample defined for kind: {kind!r}")
    return samples[kind]


def sample_objects() -> dict[str, dict]:
    """Return a dict mapping every known schema kind to a valid sample object.

    Returns:
        A dict where keys are kind names and values are valid sample dicts.
    """
    return dict(_build_samples())


def run_schema_conformance() -> dict:
    """Validate every sample object against its schema and return a summary.

    Returns:
        A JSON-serializable dict with keys:
          - total: total number of schema kinds tested
          - passed: number of kinds that validated successfully
          - failed: number of kinds that failed validation
          - failures: list of dicts with 'kind' and 'error' for each failure
    """
    samples = _build_samples()
    total = len(samples)
    passed = 0
    failures: List[Dict[str, str]] = []

    for kind, obj in samples.items():
        try:
            validate_object(kind, obj)
            passed += 1
        except (UnknownKindError, ValidationError) as e:
            failures.append({"kind": kind, "error": str(e)})

    failed = total - passed
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "failures": failures,
    }


def _build_samples() -> dict[str, dict]:
    """Build and return all sample objects."""
    return {
        "principal": {
            "principal_id": "principal-001",
            "kind": "user",
            "public_identity": {"type": "ed25519", "key": "abc123"},
            "trust_domain": "example.com",
            "policy_refs": ["policy-001"],
            "revoked": False,
        },
        "intent": {
            "intent_id": "intent-001",
            "owner": "principal-001",
            "goal": "Complete task X",
            "state": "active",
            "priority": 1.0,
            "constraints": ["constraint-001"],
            "capsule_refs": ["capsule-001"],
            "delegated_to": None,
        },
        "capsule": {
            "capsule_id": "capsule-001",
            "owner": "principal-001",
            "artifacts": {"file.txt": "hash123"},
            "provenance": ["event-001"],
            "constraints": ["constraint-001"],
            "export_policy": {"allow": ["*.txt"]},
        },
        "capability": {
            "capability_id": "capability-001",
            "issuer": "principal-001",
            "holder": "principal-002",
            "target": "resource-001",
            "action": "read",
            "caveats": ["expires_at:2025-01-01"],
            "expires_at": "2025-01-01T00:00:00Z",
            "revoked": False,
        },
        "agent": {
            "agent_id": "agent-001",
            "identity": {"name": "Agent Smith", "type": "ai"},
            "capabilities": ["capability-001"],
            "instruments": ["instrument-001"],
            "budget": {"max_cost": 100.0, "currency": "credits"},
            "policy_refs": ["policy-001"],
            "reputation": 0.95,
            "ports": {"http": 8080},
        },
        "instrument": {
            "instrument_id": "instrument-001",
            "name": "File Reader",
            "version": "1.0.0",
            "manifest": {"entry": "read_file", "language": "python"},
            "required_capabilities": ["capability-read"],
            "cost_model": {"per_call": 0.01},
            "risk_model": {"level": "low"},
            "verifier_refs": ["verifier-001"],
        },
        "contract": {
            "contract_id": "contract-001",
            "requester": "principal-001",
            "provider": "principal-002",
            "task": "Process data",
            "price": {"amount": 50.0, "currency": "credits"},
            "deadline": "2025-06-01T00:00:00Z",
            "state": "active",
            "proofs": ["proof-001"],
            "verifier_refs": ["verifier-001"],
        },
        "proof": {
            "proof_id": "proof-001",
            "claim": "Task completed successfully",
            "evidence": {"logs": "hash456", "output": "result.txt"},
            "verifier": "verifier-001",
            "confidence": 0.99,
            "timestamp": "2025-01-01T12:00:00Z",
        },
        "event": {
            "event_id": "event-001",
            "kind": "state_change",
            "source": "agent-001",
            "timestamp": "2025-01-01T12:00:00Z",
            "data": {"from": "idle", "to": "active"},
            "causal_parents": ["event-000"],
        },
        "memory": {
            "memory_id": "memory-001",
            "scope": "global",
            "content": {"summary": "Important knowledge"},
            "provenance": ["event-001"],
            "confidence": 0.9,
            "timestamp": "2025-01-01T12:00:00Z",
        },
        "constraint": {
            "constraint_id": "constraint-001",
            "type": "budget",
            "rule": {"max_cost": 100.0},
            "severity": "hard",
            "enforced_by": None,
        },
        "resource": {
            "resource_id": "resource-001",
            "type": "compute",
            "amount": 10.0,
            "unit": "cpu-hours",
            "allocated_to": "agent-001",
            "constraints": ["constraint-001"],
        },
        "route": {
            "route_id": "route-001",
            "request": "Process data",
            "target": "agent-002",
            "reason": "Best capability match",
            "confidence": 0.85,
            "cost_estimate": {"expected": 5.0, "currency": "credits"},
        },
        "commit": {
            "commit_id": "commit-001",
            "proposal_ref": "proposal-001",
            "authority_ref": "authority-001",
            "constraint_results": ["pass"],
            "proof_refs": ["proof-001"],
            "timestamp": "2025-01-01T12:00:00Z",
            "accepted": True,
        },
    }
