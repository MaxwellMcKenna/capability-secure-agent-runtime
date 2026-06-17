"""
AI-native conformance suite.

Defines a ConformanceCase dataclass and export functions for external
implementations to verify compliance with the AI-native primitive spec.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Primitive registry
# ---------------------------------------------------------------------------

PRIMITIVE_NAMES: List[str] = [
    "intent",
    "capsule",
    "capability",
    "contract",
    "branch",
    "verifier",
    "market",
    "ledger",
]

# Minimal expected behaviors per primitive.
EXPECTED_BEHAVIORS: Dict[str, List[str]] = {
    "intent": [
        "create_intent",
        "cancel_intent",
        "query_intent_status",
    ],
    "capsule": [
        "create_capsule",
        "read_capsule",
        "update_capsule",
        "delete_capsule",
        "transfer_capsule",
    ],
    "capability": [
        "grant_capability",
        "revoke_capability",
        "verify_capability",
    ],
    "contract": [
        "create_contract",
        "fulfill_contract",
        "dispute_contract",
        "query_contract",
    ],
    "branch": [
        "create_branch",
        "commit_branch",
        "merge_branch",
        "list_branches",
    ],
    "verifier": [
        "register_verifier",
        "run_verification",
        "list_verifiers",
    ],
    "market": [
        "list_asset",
        "place_bid",
        "accept_bid",
        "query_market",
    ],
    "ledger": [
        "append_event",
        "query_events",
        "verify_chain",
    ],
}


# ---------------------------------------------------------------------------
# ConformanceCase
# ---------------------------------------------------------------------------


@dataclass
class ConformanceCase:
    """A single conformance test case for an AI-native primitive.

    Attributes:
        primitive: The primitive name (must be in PRIMITIVE_NAMES).
        behavior: The behavior being tested (must be in EXPECTED_BEHAVIORS[primitive]).
        description: Human-readable description of the test.
        input_example: Example input (JSON-serializable).
        expected_output_example: Example expected output (JSON-serializable).
        required: If True, this case is mandatory for conformance.
    """

    primitive: str
    behavior: str
    description: str
    input_example: Any = None
    expected_output_example: Any = None
    required: bool = True

    def __post_init__(self) -> None:
        if self.primitive not in PRIMITIVE_NAMES:
            raise ValueError(
                f"Unknown primitive '{self.primitive}'. "
                f"Must be one of {PRIMITIVE_NAMES}"
            )
        valid_behaviors = EXPECTED_BEHAVIORS.get(self.primitive, [])
        if self.behavior not in valid_behaviors:
            raise ValueError(
                f"Unknown behavior '{self.behavior}' for primitive "
                f"'{self.primitive}'. Must be one of {valid_behaviors}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict representation."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Build default case set
# ---------------------------------------------------------------------------


def build_default_cases() -> List[ConformanceCase]:
    """Build a list of ConformanceCase instances covering all primitives."""
    cases: List[ConformanceCase] = []

    # intent
    cases.append(
        ConformanceCase(
            primitive="intent",
            behavior="create_intent",
            description="Create a new intent with a goal and optional parameters.",
            input_example={"goal": "process_order", "params": {"order_id": "abc"}},
            expected_output_example={"intent_id": "int-001", "status": "active"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="intent",
            behavior="cancel_intent",
            description="Cancel an existing intent by ID.",
            input_example={"intent_id": "int-001"},
            expected_output_example={"intent_id": "int-001", "status": "cancelled"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="intent",
            behavior="query_intent_status",
            description="Query the current status of an intent.",
            input_example={"intent_id": "int-001"},
            expected_output_example={"intent_id": "int-001", "status": "active"},
        )
    )

    # capsule
    cases.append(
        ConformanceCase(
            primitive="capsule",
            behavior="create_capsule",
            description="Create a new state capsule with initial data.",
            input_example={"data": {"key": "value"}, "owner": "agent-1"},
            expected_output_example={"capsule_id": "cap-001", "version": 1},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="capsule",
            behavior="read_capsule",
            description="Read the current state of a capsule.",
            input_example={"capsule_id": "cap-001"},
            expected_output_example={"capsule_id": "cap-001", "data": {"key": "value"}, "version": 1},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="capsule",
            behavior="update_capsule",
            description="Update the data in a capsule, incrementing version.",
            input_example={"capsule_id": "cap-001", "data": {"key": "new_value"}},
            expected_output_example={"capsule_id": "cap-001", "version": 2},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="capsule",
            behavior="delete_capsule",
            description="Delete a capsule by ID.",
            input_example={"capsule_id": "cap-001"},
            expected_output_example={"capsule_id": "cap-001", "deleted": True},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="capsule",
            behavior="transfer_capsule",
            description="Transfer ownership of a capsule to another agent.",
            input_example={"capsule_id": "cap-001", "new_owner": "agent-2"},
            expected_output_example={"capsule_id": "cap-001", "owner": "agent-2"},
        )
    )

    # capability
    cases.append(
        ConformanceCase(
            primitive="capability",
            behavior="grant_capability",
            description="Grant a capability to an agent.",
            input_example={"agent": "agent-2", "capability": "read_logs"},
            expected_output_example={"grant_id": "g-001", "status": "active"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="capability",
            behavior="revoke_capability",
            description="Revoke a previously granted capability.",
            input_example={"grant_id": "g-001"},
            expected_output_example={"grant_id": "g-001", "status": "revoked"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="capability",
            behavior="verify_capability",
            description="Verify whether an agent holds a specific capability.",
            input_example={"agent": "agent-2", "capability": "read_logs"},
            expected_output_example={"granted": True},
        )
    )

    # contract
    cases.append(
        ConformanceCase(
            primitive="contract",
            behavior="create_contract",
            description="Create a new contract between two agents.",
            input_example={"parties": ["agent-1", "agent-2"], "terms": {"task": "deliver_report"}},
            expected_output_example={"contract_id": "ct-001", "status": "pending"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="contract",
            behavior="fulfill_contract",
            description="Mark a contract as fulfilled by the responsible party.",
            input_example={"contract_id": "ct-001", "fulfilled_by": "agent-2"},
            expected_output_example={"contract_id": "ct-001", "status": "fulfilled"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="contract",
            behavior="dispute_contract",
            description="Raise a dispute on a contract.",
            input_example={"contract_id": "ct-001", "reason": "incomplete delivery"},
            expected_output_example={"contract_id": "ct-001", "status": "disputed"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="contract",
            behavior="query_contract",
            description="Query the current state of a contract.",
            input_example={"contract_id": "ct-001"},
            expected_output_example={"contract_id": "ct-001", "status": "pending"},
        )
    )

    # branch
    cases.append(
        ConformanceCase(
            primitive="branch",
            behavior="create_branch",
            description="Create a new branch from a base state.",
            input_example={"base": "main", "branch_name": "feature-x"},
            expected_output_example={"branch_id": "br-001", "name": "feature-x"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="branch",
            behavior="commit_branch",
            description="Commit changes on a branch.",
            input_example={"branch_id": "br-001", "changes": {"file": "new content"}},
            expected_output_example={"commit_id": "cm-001", "branch_id": "br-001"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="branch",
            behavior="merge_branch",
            description="Merge a branch into its base.",
            input_example={"branch_id": "br-001"},
            expected_output_example={"status": "merged", "branch_id": "br-001"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="branch",
            behavior="list_branches",
            description="List all branches.",
            input_example={},
            expected_output_example={"branches": [{"name": "main"}, {"name": "feature-x"}]},
        )
    )

    # verifier
    cases.append(
        ConformanceCase(
            primitive="verifier",
            behavior="register_verifier",
            description="Register a new verifier function.",
            input_example={"name": "check_schema", "version": "1.0"},
            expected_output_example={"verifier_id": "v-001", "status": "registered"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="verifier",
            behavior="run_verification",
            description="Run a registered verifier against data.",
            input_example={"verifier_id": "v-001", "data": {"field": "value"}},
            expected_output_example={"passed": True, "details": {}},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="verifier",
            behavior="list_verifiers",
            description="List all registered verifiers.",
            input_example={},
            expected_output_example={"verifiers": [{"name": "check_schema", "version": "1.0"}]},
        )
    )

    # market
    cases.append(
        ConformanceCase(
            primitive="market",
            behavior="list_asset",
            description="List an asset on the market.",
            input_example={"asset_id": "asset-001", "price": 100},
            expected_output_example={"listing_id": "l-001", "status": "active"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="market",
            behavior="place_bid",
            description="Place a bid on a listed asset.",
            input_example={"listing_id": "l-001", "bidder": "agent-2", "amount": 95},
            expected_output_example={"bid_id": "b-001", "status": "pending"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="market",
            behavior="accept_bid",
            description="Accept a bid on a listing.",
            input_example={"listing_id": "l-001", "bid_id": "b-001"},
            expected_output_example={"listing_id": "l-001", "status": "closed", "accepted_bid": "b-001"},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="market",
            behavior="query_market",
            description="Query active listings and bids.",
            input_example={"filter": {"status": "active"}},
            expected_output_example={"listings": [{"listing_id": "l-001", "price": 100}]},
        )
    )

    # ledger
    cases.append(
        ConformanceCase(
            primitive="ledger",
            behavior="append_event",
            description="Append a new event to the causal ledger.",
            input_example={"event_type": "order_placed", "data": {"order_id": "o-001"}},
            expected_output_example={"event_id": "e-001", "sequence": 1},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="ledger",
            behavior="query_events",
            description="Query events from the ledger by filter.",
            input_example={"filter": {"event_type": "order_placed"}},
            expected_output_example={"events": [{"event_id": "e-001", "event_type": "order_placed"}]},
        )
    )
    cases.append(
        ConformanceCase(
            primitive="ledger",
            behavior="verify_chain",
            description="Verify the integrity of the event chain.",
            input_example={},
            expected_output_example={"valid": True, "last_sequence": 1},
        )
    )

    return cases


# ---------------------------------------------------------------------------
# Export functions
# ---------------------------------------------------------------------------


def export_primitive_list() -> List[str]:
    """Return the list of required primitive names."""
    return list(PRIMITIVE_NAMES)


def export_expected_behaviors() -> Dict[str, List[str]]:
    """Return the dict of primitive -> expected behaviors."""
    return dict(EXPECTED_BEHAVIORS)


def export_cases_as_dicts() -> List[Dict[str, Any]]:
    """Return all default conformance cases as JSON-serializable dicts."""
    return [case.to_dict() for case in build_default_cases()]


def export_cases_as_json(indent: Optional[int] = 2) -> str:
    """Return all default conformance cases as a JSON string."""
    return json.dumps(export_cases_as_dicts(), indent=indent)


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------


def validate_conformance_spec(spec: Dict[str, Any]) -> List[str]:
    """Validate a conformance spec dict.

    Returns a list of error messages (empty if valid).
    """
    errors: List[str] = []
    primitives = spec.get("primitives", [])
    for p in PRIMITIVE_NAMES:
        if p not in primitives:
            errors.append(f"Missing primitive: {p}")
    behaviors = spec.get("behaviors", {})
    for p, expected_behaviors in EXPECTED_BEHAVIORS.items():
        actual = behaviors.get(p, [])
        for b in expected_behaviors:
            if b not in actual:
                errors.append(f"Missing behavior '{b}' for primitive '{p}'")
    return errors
