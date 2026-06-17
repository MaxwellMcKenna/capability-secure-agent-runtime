"""
Canonical fixture suite for AI-native primitives.

Publishes well‑formed sample objects for intents, capsules, capabilities,
agents, instruments, contracts, proofs, events, memory, routes, and commits.

Each fixture passes schema validation. Stateful objects (intents, contracts,
proofs) expose their legal states and can be returned in any valid state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.schemas import (
    UnknownKindError,
    known_schema_kinds,
    validate_object,
)
from agent_environment_lab.ai_native.intent_cell import VALID_STATUSES as INTENT_VALID_STATUSES
from agent_environment_lab.ai_native.contract import VALID_STATES as CONTRACT_VALID_STATES
from agent_environment_lab.ai_native.proof_model import ProofState as ProofStateEnum

# ---------------------------------------------------------------------------
# Public definitions of valid states (subset needed by the suite)
# ---------------------------------------------------------------------------

# For convenience we re‑export the existing enums/sets so callers do not
# need to import internal modules just to check states.
VALID_STATES_BY_KIND: Dict[str, frozenset[str]] = {
    "intent": INTENT_VALID_STATUSES,
    "contract": CONTRACT_VALID_STATES,
    "proof": frozenset(s.value for s in ProofStateEnum),
}

# ---------------------------------------------------------------------------
# Fixture definitions
# ---------------------------------------------------------------------------

def _make_intent(state: str = "active") -> Dict[str, Any]:
    return {
        "intent_id": "intent-001",
        "owner": "principal-001",
        "goal": "Complete task X",
        "state": state,
        "priority": 1.0,
        "constraints": ["constraint-001"],
        "capsule_refs": ["capsule-001"],
        "delegated_to": None,
    }

def _make_capsule() -> Dict[str, Any]:
    return {
        "capsule_id": "capsule-001",
        "owner": "principal-001",
        "artifacts": {"file.txt": "hash123"},
        "provenance": ["event-001"],
        "constraints": ["constraint-001"],
        "export_policy": {"allow": ["*.txt"]},
    }

def _make_capability() -> Dict[str, Any]:
    return {
        "capability_id": "capability-001",
        "issuer": "principal-001",
        "holder": "principal-002",
        "target": "resource-001",
        "action": "read",
        "caveats": ["expires_at:2025-01-01"],
        "expires_at": "2025-01-01T00:00:00Z",
        "revoked": False,
    }

def _make_agent() -> Dict[str, Any]:
    return {
        "agent_id": "agent-001",
        "identity": {"name": "Agent Smith", "type": "ai"},
        "capabilities": ["capability-001"],
        "instruments": ["instrument-001"],
        "budget": {"max_cost": 100.0, "currency": "credits"},
        "policy_refs": ["policy-001"],
        "reputation": 0.95,
        "ports": {"http": 8080},
    }

def _make_instrument() -> Dict[str, Any]:
    return {
        "instrument_id": "instrument-001",
        "name": "File Reader",
        "version": "1.0.0",
        "manifest": {"entry": "read_file", "language": "python"},
        "required_capabilities": ["capability-read"],
        "cost_model": {"per_call": 0.01},
        "risk_model": {"level": "low"},
        "verifier_refs": ["verifier-001"],
    }

def _make_contract(state: str = "draft") -> Dict[str, Any]:
    return {
        "contract_id": "contract-001",
        "requester": "principal-001",
        "provider": "principal-002",
        "task": "Process data",
        "price": {"amount": 50.0, "currency": "credits"},
        "deadline": "2025-06-01T00:00:00Z",
        "state": state,
        "proofs": ["proof-001"],
        "verifier_refs": ["verifier-001"],
    }

def _make_proof(state: str = ProofStateEnum.PENDING.value) -> Dict[str, Any]:
    return {
        "proof_id": "proof-001",
        "claim": "Task completed successfully",
        "evidence": {"logs": "hash456", "output": "result.txt"},
        "verifier": "verifier-001",
        "confidence": 0.99,
        "timestamp": "2025-01-01T12:00:00Z",
        # Note: the schema does not have a 'state' field; we attach it
        # as metadata so that callers can track the state machine without
        # breaking schema validation. The canonical fixture stays valid.
        "_state": state,
    }

def _make_event() -> Dict[str, Any]:
    return {
        "event_id": "event-001",
        "kind": "state_change",
        "source": "agent-001",
        "timestamp": "2025-01-01T12:00:00Z",
        "data": {"from": "idle", "to": "active"},
        "causal_parents": ["event-000"],
    }

def _make_memory() -> Dict[str, Any]:
    return {
        "memory_id": "memory-001",
        "scope": "global",
        "content": {"summary": "Important knowledge"},
        "provenance": ["event-001"],
        "confidence": 0.9,
        "timestamp": "2025-01-01T12:00:00Z",
    }

def _make_route() -> Dict[str, Any]:
    return {
        "route_id": "route-001",
        "request": "Process data",
        "target": "agent-002",
        "reason": "Best capability match",
        "confidence": 0.85,
        "cost_estimate": {"expected": 5.0, "currency": "credits"},
    }

def _make_commit() -> Dict[str, Any]:
    return {
        "commit_id": "commit-001",
        "proposal_ref": "proposal-001",
        "authority_ref": "authority-001",
        "constraint_results": ["pass"],
        "proof_refs": ["proof-001"],
        "timestamp": "2025-01-01T12:00:00Z",
        "accepted": True,
    }

# Map kind -> factory function
_FIXTURE_FACTORIES: Dict[str, callable] = {
    "intent": _make_intent,
    "capsule": _make_capsule,
    "capability": _make_capability,
    "agent": _make_agent,
    "instrument": _make_instrument,
    "contract": _make_contract,
    "proof": _make_proof,
    "event": _make_event,
    "memory": _make_memory,
    "route": _make_route,
    "commit": _make_commit,
}

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def canonical_fixture(kind: str, **overrides) -> Dict[str, Any]:
    """Return a valid canonical fixture dict for the given object kind.

    Args:
        kind: The object kind (e.g., "intent", "contract", "proof").
        **overrides: Key‑value pairs that will replace fields in the fixture.

    Returns:
        A dict that passes schema validation for the given kind.

    Raises:
        UnknownKindError: If the kind is not a known schema kind.
    """
    if kind not in known_schema_kinds():
        raise UnknownKindError(kind)
    factory = _FIXTURE_FACTORIES.get(kind)
    if factory is None:
        # This should not happen because _FIXTURE_FACTORIES is kept in sync.
        raise UnknownKindError(kind)
    fixture = factory()
    fixture.update(overrides)
    # Ensure the kind field is set (some schemas don't require a kind field
    # but the canonicalization in schemas adds one). We do not embed a
    # "kind" key in the fixture; the schema validation will add it.
    return fixture

def all_canonical_fixtures() -> Dict[str, Dict[str, Any]]:
    """Return a mapping from every canopy kind to its default fixture."""
    result: Dict[str, Dict[str, Any]] = {}
    for kind in known_schema_kinds():
        if kind in _FIXTURE_FACTORIES:
            result[kind] = _FIXTURE_FACTORIES[kind]()
    return result

def get_stateful_fixture(kind: str, state: str) -> Dict[str, Any]:
    """Return a fixture with a specific state, if the kind supports it.

    Supported kinds: "intent", "contract", "proof" (the state is stored
    in a private ``_state`` key for proofs because the schema does not
    include a ``state`` field).

    Args:
        kind: The object kind.
        state: The desired state value. Must be in
               ``VALID_STATES_BY_KIND[kind]``.

    Returns:
        A fixture dict with the state field set appropriately.

    Raises:
        ValueError: If the state is invalid or the kind does not support states.
        UnknownKindError: If the kind is unknown.
    """
    if kind not in VALID_STATES_BY_KIND:
        raise ValueError(f"No states defined for kind {kind!r}. "
                         f"Valid kinds: {list(VALID_STATES_BY_KIND)}")
    allowed = VALID_STATES_BY_KIND[kind]
    if state not in allowed:
        raise ValueError(f"Invalid state {state!r} for {kind!r}. "
                         f"Allowed states: {sorted(allowed)}")

    if kind == "intent":
        return canonical_fixture("intent", state=state)
    if kind == "contract":
        return canonical_fixture("contract", state=state)
    if kind == "proof":
        # Proof schema lacks a state field; store it in _state for
        # consumers that understand the proof model.
        return canonical_fixture("proof", _state=state)
    # Fallback (should not be reached).
    return canonical_fixture(kind)
