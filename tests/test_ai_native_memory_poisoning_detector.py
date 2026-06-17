"""Tests for Memory Poisoning Detector."""
import pytest
from agent_environment_lab.ai_native.memory_write_policy import (
    MemoryWriteRequest,
    create_memory_write_request,
    MemoryScope,
    RetentionPolicy,
    DeletionStrategy,
    PolicyDeniedError,
)
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    NodeType,
    EdgeType,
    Provenance,
)
from agent_environment_lab.ai_native.memory_poisoning_detector import (
    MemoryPoisoningDetector,
    MemoryPoisoningDecision,
    PoisoningCheck,
)


def _make_valid_request(**overrides) -> MemoryWriteRequest:
    defaults = {
        "scope": "persistent",
        "confidence": 0.9,
        "source": "test_detector",
        "retention": "normal",
        "deletion": "soft_delete",
        "content": {"key": "value"},
        "actor_id": "actor_1",
        "authority_ref": "auth_1",
    }
    params = {**defaults, **overrides}
    return create_memory_write_request(**params)


class TestMemoryPoisoningDetector:
    def test_allows_valid_request_with_default_checks(self):
        detector = MemoryPoisoningDetector()
        request = _make_valid_request()
        decision = detector.detect(request)
        assert decision.allowed
        assert "All checks passed" in decision.reason

    def test_denies_policy_forbidden_request(self):
        detector = MemoryPoisoningDetector()
        # Create a request with invalid retention to trigger policy failure
        request = MemoryWriteRequest(
            memory_id="p1",
            scope=MemoryScope.PERSISTENT,
            confidence=0.5,
            source="test",
            retention="invalid_retention",  # not a valid RetentionPolicy
            deletion=DeletionStrategy.SOFT_DELETE,
            content={"a": 1},
            actor_id="actor",
            authority_ref="auth",
        )
        decision = detector.detect(request)
        assert not decision.allowed
        assert any(chk.name == "policy" and not chk.passed for chk in decision.checks)

    def test_low_confidence_denied(self):
        detector = MemoryPoisoningDetector(low_confidence_threshold=0.6)
        request = _make_valid_request(confidence=0.5)
        decision = detector.detect(request)
        assert not decision.allowed
        conf_check = next(chk for chk in decision.checks if chk.name == "confidence")
        assert not conf_check.passed
        assert "0.5" in conf_check.reason

    def test_untrusted_source_denied(self):
        trusted = {"safe_source"}
        detector = MemoryPoisoningDetector(trusted_sources=trusted)
        request = _make_valid_request(source="unsafe_source")
        decision = detector.detect(request)
        assert not decision.allowed
        source_check = next(chk for chk in decision.checks if chk.name == "source_trust")
        assert not source_check.passed
        assert "unsafe_source" in source_check.reason

    def test_untrusted_authority_denied(self):
        trusted = {"trusted_auth"}
        detector = MemoryPoisoningDetector(trusted_authorities=trusted)
        request = _make_valid_request(authority_ref="untrusted_auth")
        decision = detector.detect(request)
        assert not decision.allowed
        auth_check = next(chk for chk in decision.checks if chk.name == "authority_trust")
        assert not auth_check.passed
        assert "untrusted_auth" in auth_check.reason

    def test_conflict_detection(self):
        graph = CausalMemoryGraph()
        prov = Provenance(
            source="test",
            event_id="ev1",
            actor_id="actor",
            authority_ref="auth",
        )
        graph.add_node(
            node_type=NodeType.BELIEF,
            label="existing",
            content={"memory_id": "test_id", "data": "old_data"},
            provenance=prov,
            confidence=0.9,
        )
        detector = MemoryPoisoningDetector(memory_graph=graph)
        request = _make_valid_request(
            memory_id="test_id",
            content={"memory_id": "test_id", "data": "new_data"},
            confidence=0.7,
        )
        decision = detector.detect(request)
        assert not decision.allowed
        conflict_check = next(chk for chk in decision.checks if chk.name == "conflict")
        assert not conflict_check.passed
        assert "Conflicting" in conflict_check.reason

    def test_no_conflict_if_low_confidence_existing(self):
        graph = CausalMemoryGraph()
        prov = Provenance(source="test", event_id="ev1", actor_id="actor", authority_ref="auth")
        graph.add_node(
            node_type=NodeType.BELIEF,
            label="existing",
            content={"memory_id": "test_id", "data": "old_data"},
            provenance=prov,
            confidence=0.5,
        )
        detector = MemoryPoisoningDetector(memory_graph=graph)
        request = _make_valid_request(
            memory_id="test_id",
            content={"memory_id": "test_id", "data": "new_data"},
        )
        decision = detector.detect(request)
        assert decision.allowed

    def test_all_checks_in_decision(self):
        detector = MemoryPoisoningDetector()
        request = _make_valid_request()
        decision = detector.detect(request)
        assert len(decision.checks) == 6
        names = {chk.name for chk in decision.checks}
        assert names == {"policy", "confidence", "source_trust", "authority_trust", "conflict", "adversarial"}

    def test_fail_closed_on_empty_trusted_sources(self):
        detector = MemoryPoisoningDetector(trusted_sources=set())
        request = _make_valid_request(source="any")
        decision = detector.detect(request)
        assert not decision.allowed

    def test_serialization_of_decision(self):
        detector = MemoryPoisoningDetector()
        request = _make_valid_request()
        decision = detector.detect(request)
        d = {
            "allowed": decision.allowed,
            "reason": decision.reason,
            "checks": [
                {"name": c.name, "passed": c.passed, "reason": c.reason, "details": c.details}
                for c in decision.checks
            ],
            "metadata": decision.metadata,
        }
        assert d["allowed"] is True
        assert isinstance(d["checks"], list)
        assert len(d["checks"]) == 6
