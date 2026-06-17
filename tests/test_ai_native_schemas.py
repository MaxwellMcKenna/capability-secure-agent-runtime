"""
Tests for the canonical object schema system (DS-051).
"""

import copy
import pytest

from src.agent_environment_lab.ai_native.schemas import (
    SCHEMA_VERSION,
    UnknownKindError,
    MissingFieldError,
    FieldTypeError,
    ValidationError,
    schema_for,
    known_schema_kinds,
    validate_object,
    canonicalize_object,
    object_kind_from_ref,
)


# ---------------------------------------------------------------------------
# Fixtures: valid data for each schema kind
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_principal():
    return {
        "principal_id": "p1",
        "kind": "human",
        "public_identity": {"key": "abc123"},
        "trust_domain": "local",
        "policy_refs": ["pol1"],
        "revoked": False,
    }


@pytest.fixture
def valid_intent():
    return {
        "intent_id": "int-1",
        "owner": "agent-1",
        "goal": "Complete task X",
        "state": "pending",
        "priority": 1.0,
        "constraints": [],
        "capsule_refs": [],
        "delegated_to": None,
    }


@pytest.fixture
def valid_capsule():
    return {
        "capsule_id": "cap-1",
        "owner": "agent-1",
        "artifacts": {"file1": b"data"},
        "provenance": ["event-1"],
        "constraints": [],
        "export_policy": {"allow_all": False},
    }


@pytest.fixture
def valid_capability():
    return {
        "capability_id": "capg-1",
        "issuer": "agent-1",
        "holder": "agent-2",
        "target": "resource:file:///tmp/x",
        "action": "read",
        "caveats": ["no_network"],
        "expires_at": None,
        "revoked": False,
    }


@pytest.fixture
def valid_agent():
    return {
        "agent_id": "a1",
        "identity": {"name": "helper"},
        "capabilities": ["cap-1"],
        "instruments": ["inst-1"],
        "budget": {"tokens": 1000},
        "policy_refs": ["pol-1"],
        "reputation": 0.95,
        "ports": {"inproc": "port-1"},
    }


@pytest.fixture
def valid_instrument():
    return {
        "instrument_id": "inst-1",
        "name": "file_reader",
        "version": "1.0.0",
        "manifest": {"entry": "read"},
        "required_capabilities": ["fs_read"],
        "cost_model": {"per_call": 0.01},
        "risk_model": {"level": "low"},
        "verifier_refs": ["ver-1"],
    }


@pytest.fixture
def valid_contract():
    return {
        "contract_id": "c-1",
        "requester": "agent-1",
        "provider": "agent-2",
        "task": "Process data",
        "price": {"amount": 100, "currency": "credits"},
        "deadline": "2025-12-31T23:59:59Z",
        "state": "negotiating",
        "proofs": [],
        "verifier_refs": ["ver-1"],
    }


@pytest.fixture
def valid_proof():
    return {
        "proof_id": "pr-1",
        "claim": "Output matches spec",
        "evidence": {"hash": "abc123"},
        "verifier": "ver-1",
        "confidence": 0.99,
        "timestamp": "2025-01-01T00:00:00Z",
    }


@pytest.fixture
def valid_event():
    return {
        "event_id": "ev-1",
        "kind": "intent_created",
        "source": "agent-1",
        "timestamp": "2025-01-01T00:00:00Z",
        "data": {"intent_id": "int-1"},
        "causal_parents": [],
    }


@pytest.fixture
def valid_memory():
    return {
        "memory_id": "mem-1",
        "scope": "project-alpha",
        "content": {"fact": "X is true"},
        "provenance": ["event-1"],
        "confidence": 0.8,
        "timestamp": "2025-01-01T00:00:00Z",
    }


@pytest.fixture
def valid_constraint():
    return {
        "constraint_id": "con-1",
        "type": "budget",
        "rule": {"max_tokens": 5000},
        "severity": "hard",
        "enforced_by": None,
    }


@pytest.fixture
def valid_resource():
    return {
        "resource_id": "res-1",
        "type": "compute",
        "amount": 10.0,
        "unit": "cpu_minutes",
        "allocated_to": "agent-1",
        "constraints": [],
    }


@pytest.fixture
def valid_route():
    return {
        "route_id": "r-1",
        "request": "process_data",
        "target": "agent-2",
        "reason": "best_reputation",
        "confidence": 0.9,
        "cost_estimate": {"tokens": 500},
    }


@pytest.fixture
def valid_commit():
    return {
        "commit_id": "cm-1",
        "proposal_ref": "prop-1",
        "authority_ref": "cap-1",
        "constraint_results": [{"passed": True}],
        "proof_refs": ["pr-1"],
        "timestamp": "2025-01-01T00:00:00Z",
        "accepted": True,
    }


# ---------------------------------------------------------------------------
# Tests: schema_for
# ---------------------------------------------------------------------------


class TestSchemaFor:
    def test_known_kinds(self):
        for kind in known_schema_kinds():
            schema = schema_for(kind)
            assert schema.kind == kind

    def test_unknown_kind(self):
        with pytest.raises(UnknownKindError):
            schema_for("nonexistent")

    def test_all_14_primitives_present(self):
        expected = {
            "principal", "intent", "capsule", "capability", "agent",
            "instrument", "contract", "proof", "event", "memory",
            "constraint", "resource", "route", "commit",
        }
        assert set(known_schema_kinds()) == expected


# ---------------------------------------------------------------------------
# Tests: known_schema_kinds
# ---------------------------------------------------------------------------


class TestKnownSchemaKinds:
    def test_returns_tuple(self):
        kinds = known_schema_kinds()
        assert isinstance(kinds, tuple)

    def test_sorted(self):
        kinds = known_schema_kinds()
        assert kinds == tuple(sorted(kinds))

    def test_contains_all_primitives(self):
        kinds = set(known_schema_kinds())
        for p in ("principal", "intent", "capsule", "capability", "agent",
                   "instrument", "contract", "proof", "event", "memory",
                   "constraint", "resource", "route", "commit"):
            assert p in kinds


# ---------------------------------------------------------------------------
# Tests: validate_object
# ---------------------------------------------------------------------------


class TestValidateObject:
    def test_valid_principal(self, valid_principal):
        result = validate_object("principal", valid_principal)
        assert result is valid_principal  # same object, not copied

    def test_valid_intent(self, valid_intent):
        validate_object("intent", valid_intent)

    def test_valid_capsule(self, valid_capsule):
        validate_object("capsule", valid_capsule)

    def test_valid_capability(self, valid_capability):
        validate_object("capability", valid_capability)

    def test_valid_agent(self, valid_agent):
        validate_object("agent", valid_agent)

    def test_valid_instrument(self, valid_instrument):
        validate_object("instrument", valid_instrument)

    def test_valid_contract(self, valid_contract):
        validate_object("contract", valid_contract)

    def test_valid_proof(self, valid_proof):
        validate_object("proof", valid_proof)

    def test_valid_event(self, valid_event):
        validate_object("event", valid_event)

    def test_valid_memory(self, valid_memory):
        validate_object("memory", valid_memory)

    def test_valid_constraint(self, valid_constraint):
        validate_object("constraint", valid_constraint)

    def test_valid_resource(self, valid_resource):
        validate_object("resource", valid_resource)

    def test_valid_route(self, valid_route):
        validate_object("route", valid_route)

    def test_valid_commit(self, valid_commit):
        validate_object("commit", valid_commit)

    def test_unknown_kind(self):
        with pytest.raises(UnknownKindError):
            validate_object("unknown", {})

    def test_missing_required_field(self, valid_principal):
        del valid_principal["principal_id"]
        with pytest.raises(MissingFieldError) as exc:
            validate_object("principal", valid_principal)
        assert exc.value.field == "principal_id"

    def test_wrong_field_type(self, valid_intent):
        valid_intent["priority"] = "high"  # should be number
        with pytest.raises(FieldTypeError) as exc:
            validate_object("intent", valid_intent)
        assert exc.value.field == "priority"

    def test_optional_field_missing(self, valid_intent):
        # delegated_to is optional; should be fine if missing
        del valid_intent["delegated_to"]
        validate_object("intent", valid_intent)

    def test_optional_field_none(self, valid_intent):
        # delegated_to is optional and can be None
        valid_intent["delegated_to"] = None
        validate_object("intent", valid_intent)

    def test_extra_fields_ignored(self, valid_principal):
        valid_principal["extra"] = "ignored"
        validate_object("principal", valid_principal)


# ---------------------------------------------------------------------------
# Tests: canonicalize_object
# ---------------------------------------------------------------------------


class TestCanonicalizeObject:
    def test_adds_schema_version(self, valid_principal):
        result = canonicalize_object("principal", valid_principal)
        assert result["schema_version"] == SCHEMA_VERSION

    def test_adds_kind(self, valid_intent):
        result = canonicalize_object("intent", valid_intent)
        assert result["kind"] == "intent"

    def does_not_overwrite_existing_schema_version(self, valid_capsule):
        valid_capsule["schema_version"] = "0.9.0"
        result = canonicalize_object("capsule", valid_capsule)
        assert result["schema_version"] == "0.9.0"

    def does_not_overwrite_existing_kind(self, valid_capability):
        valid_capability["kind"] = "custom_kind"
        result = canonicalize_object("capability", valid_capability)
        assert result["kind"] == "custom_kind"

    def test_immutability(self, valid_principal):
        original = copy.deepcopy(valid_principal)
        canonicalize_object("principal", valid_principal)
        assert valid_principal == original

    def test_returns_new_dict(self, valid_principal):
        result = canonicalize_object("principal", valid_principal)
        assert result is not valid_principal

    def test_preserves_existing_data(self, valid_agent):
        result = canonicalize_object("agent", valid_agent)
        for key in valid_agent:
            assert result[key] == valid_agent[key]

    def test_unknown_kind(self):
        with pytest.raises(UnknownKindError):
            canonicalize_object("unknown", {})

    def test_missing_required_field(self, valid_contract):
        del valid_contract["contract_id"]
        with pytest.raises(MissingFieldError):
            canonicalize_object("contract", valid_contract)

    def test_wrong_field_type(self, valid_proof):
        valid_proof["confidence"] = "high"
        with pytest.raises(FieldTypeError):
            canonicalize_object("proof", valid_proof)

    def test_all_kinds_canonicalize(self, valid_principal, valid_intent, valid_capsule,
                                     valid_capability, valid_agent, valid_instrument,
                                     valid_contract, valid_proof, valid_event,
                                     valid_memory, valid_constraint, valid_resource,
                                     valid_route, valid_commit):
        for kind, data in [
            ("principal", valid_principal),
            ("intent", valid_intent),
            ("capsule", valid_capsule),
            ("capability", valid_capability),
            ("agent", valid_agent),
            ("instrument", valid_instrument),
            ("contract", valid_contract),
            ("proof", valid_proof),
            ("event", valid_event),
            ("memory", valid_memory),
            ("constraint", valid_constraint),
            ("resource", valid_resource),
            ("route", valid_route),
            ("commit", valid_commit),
        ]:
            result = canonicalize_object(kind, data)
            assert result["schema_version"] == SCHEMA_VERSION
            assert result["kind"] == kind


# ---------------------------------------------------------------------------
# Tests: object_kind_from_ref
# ---------------------------------------------------------------------------


class TestObjectKindFromRef:
    def test_principal_ref(self):
        assert object_kind_from_ref("principal://p1") == "principal"

    def test_intent_ref(self):
        assert object_kind_from_ref("intent://int-1") == "intent"

    def test_capsule_ref(self):
        assert object_kind_from_ref("capsule:cap-1") == "capsule"

    def test_capability_ref(self):
        assert object_kind_from_ref("capability:capg-1") == "capability"

    def test_agent_ref(self):
        assert object_kind_from_ref("agent://a1") == "agent"

    def test_instrument_ref(self):
        assert object_kind_from_ref("instrument:inst-1") == "instrument"

    def test_contract_ref(self):
        assert object_kind_from_ref("contract://c-1") == "contract"

    def test_proof_ref(self):
        assert object_kind_from_ref("proof:pr-1") == "proof"

    def test_event_ref(self):
        assert object_kind_from_ref("event://ev-1") == "event"

    def test_memory_ref(self):
        assert object_kind_from_ref("memory:mem-1") == "memory"

    def test_constraint_ref(self):
        assert object_kind_from_ref("constraint://con-1") == "constraint"

    def test_resource_ref(self):
        assert object_kind_from_ref("resource:res-1") == "resource"

    def test_route_ref(self):
        assert object_kind_from_ref("route://r-1") == "route"

    def test_commit_ref(self):
        assert object_kind_from_ref("commit:cm-1") == "commit"

    def test_unknown_kind(self):
        assert object_kind_from_ref("unknown://x") is None

    def test_no_match(self):
        assert object_kind_from_ref("justastring") is None

    def test_empty_string(self):
        assert object_kind_from_ref("") is None

    def test_none(self):
        assert object_kind_from_ref(None) is None  # type: ignore

    def test_case_sensitive(self):
        assert object_kind_from_ref("Principal://p1") is None

    def test_all_14_kinds_via_protocol(self):
        for kind in known_schema_kinds():
            ref = f"{kind}://some-id"
            assert object_kind_from_ref(ref) == kind

    def test_all_14_kinds_via_colon(self):
        for kind in known_schema_kinds():
            ref = f"{kind}:some-id"
            assert object_kind_from_ref(ref) == kind
