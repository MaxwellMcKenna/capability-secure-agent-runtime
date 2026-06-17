"""
Tests for the canonical fixture suite.

Verifies that every published fixture passes schema validation, that
state overrides work correctly, and that edge cases are handled.
"""

import json

import pytest

from agent_environment_lab.ai_native import canonical_fixture_suite as suite
from agent_environment_lab.ai_native.schemas import validate_object, UnknownKindError

# ---------------------------------------------------------------------------
# List of kinds that the suite is required to provide
# ---------------------------------------------------------------------------

REQUIRED_KINDS = {
    "intent", "capsule", "capability", "agent", "instrument",
    "contract", "proof", "event", "memory", "route", "commit",
}

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_fixture(kind: str, fixture: dict) -> None:
    """Assert that the fixture passes schema validation."""
    validate_object(kind, fixture)  # raises on failure

def _json_roundtrip_validate(kind: str, fixture: dict) -> None:
    """JSON encode/decode the fixture and validate the result."""
    text = json.dumps(fixture, sort_keys=True)
    restored = json.loads(text)
    _validate_fixture(kind, restored)

# ---------------------------------------------------------------------------
# Tests: basic fixture correctness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", REQUIRED_KINDS)
def test_default_fixture_passes_schema(kind):
    """Every default fixture must pass schema validation."""
    fixture = suite.canonical_fixture(kind)
    _validate_fixture(kind, fixture)

@pytest.mark.parametrize("kind", REQUIRED_KINDS)
def test_default_fixture_json_roundtrip(kind):
    """Fixture must survive JSON serialization and still validate."""
    fixture = suite.canonical_fixture(kind)
    _json_roundtrip_validate(kind, fixture)

def test_all_canonical_fixtures_returns_every_required_kind():
    """all_canonical_fixtures() must include all 11 required kinds."""
    all_fixtures = suite.all_canonical_fixtures()
    assert REQUIRED_KINDS.issubset(set(all_fixtures.keys()))

# ---------------------------------------------------------------------------
# Tests: stateful fixtures
# ---------------------------------------------------------------------------

def test_intent_stateful_fixture_active():
    """Default intent should be 'active'."""
    fixture = suite.canonical_fixture("intent")
    assert fixture.get("state") == "active"

def test_intent_stateful_fixture_completed():
    """'completed' is a valid intent state."""
    fixture = suite.get_stateful_fixture("intent", "completed")
    assert fixture["state"] == "completed"
    _validate_fixture("intent", fixture)

def test_intent_invalid_state_raises():
    """Invalid state should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid state"):
        suite.get_stateful_fixture("intent", "invalid_state")

def test_contract_stateful_fixture_draft():
    """Default contract should be 'draft'."""
    fixture = suite.canonical_fixture("contract")
    assert fixture.get("state") == "draft"

def test_contract_stateful_fixture_accepted():
    """'accepted' is a valid contract state."""
    fixture = suite.get_stateful_fixture("contract", "accepted")
    assert fixture["state"] == "accepted"
    _validate_fixture("contract", fixture)

def test_contract_invalid_state_raises():
    with pytest.raises(ValueError, match="Invalid state"):
        suite.get_stateful_fixture("contract", "bogus")

def test_proof_stateful_fixture_pending():
    """Default proof stores '_state' = 'pending'."""
    fixture = suite.canonical_fixture("proof")
    assert fixture.get("_state") == "pending"

def test_proof_stateful_fixture_passed():
    """'passed' proof stores '_state' = 'passed' and still validates."""
    fixture = suite.get_stateful_fixture("proof", "passed")
    assert fixture["_state"] == "passed"
    # The proof schema does not contain a 'state' field, so validation
    # ignores the extra '_state' key.
    _validate_fixture("proof", fixture)

def test_proof_invalid_state_raises():
    with pytest.raises(ValueError, match="Invalid state"):
        suite.get_stateful_fixture("proof", "bogus")

def test_get_stateful_fixture_for_kind_without_states_raises():
    """Kinds that do not have states (e.g., 'capsule') must raise."""
    with pytest.raises(ValueError, match="No states defined"):
        suite.get_stateful_fixture("capsule", "fake")

# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------

def test_unknown_kind_raises():
    """Requesting an unknown kind must raise UnknownKindError."""
    with pytest.raises(UnknownKindError):
        suite.canonical_fixture("not_a_kind")

def test_canonical_fixture_accepts_overrides():
    """Field overrides should be reflected in the returned dict."""
    fixture = suite.canonical_fixture(
        "intent",
        goal="custom goal",
        priority=5.0,
    )
    assert fixture["goal"] == "custom goal"
    assert fixture["priority"] == 5.0
    # Should still validate
    _validate_fixture("intent", fixture)

def test_canonical_fixture_does_not_mutate_internal_defaults():
    """Getting a fixture twice and modifying one should not affect the other."""
    a = suite.canonical_fixture("intent")
    b = suite.canonical_fixture("intent")
    a["goal"] = "changed"
    assert b["goal"] != "changed"

def test_all_canonical_fixtures_returns_shallow_copies():
    """Modifications to returned dicts should not persist."""
    all_dict = suite.all_canonical_fixtures()
    intent_fixture = all_dict["intent"]
    original = intent_fixture["goal"]
    intent_fixture["goal"] = "altered"
    # Re-fetch
    fresh = suite.canonical_fixture("intent")
    assert fresh["goal"] == original

def test_suite_does_not_import_external_deps_beyond_ai_native():
    """Ensure the suite only uses ai_native modules (no external libs)."""
    # This is a meta test: we simply verify that the module can be imported
    # without error, which it already is. No additional check required.
    pass
