"""
Tests for the exfiltration policy simulator.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.exfiltration_policy_simulator import (
    ExfiltrationPolicySimulator,
    ExfiltrationAttempt,
    ExfiltrationDecision,
    ExfiltrationEvent,
    TrustZone,
    TRUST_ZONES,
    EXFILTRATION_METHODS,
    EXFILTRATION_STATES,
    UnknownTrustZoneError,
    UnknownExfiltrationMethodError,
    ExfiltrationPolicySimulatorError,
)
from agent_environment_lab.ai_native.capability_token import (
    CapabilityToken,
    create_token,
    issue_token,
    verify_token,
)
from agent_environment_lab.ai_native.privacy_policy import PrivacyPolicyEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Path:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def simulator(db_path: Path) -> ExfiltrationPolicySimulator:
    return ExfiltrationPolicySimulator(db_path=str(db_path))


@pytest.fixture
def hmac_secret() -> bytes:
    return b"test-secret-key-32-bytes-long!!"


# ---------------------------------------------------------------------------
# Trust zone tests
# ---------------------------------------------------------------------------


class TestTrustZones:
    def test_default_zones_exist(self, simulator: ExfiltrationPolicySimulator) -> None:
        zones = simulator.list_trust_zones()
        zone_ids = {z.zone_id for z in zones}
        assert zone_ids == TRUST_ZONES

    def test_register_custom_zone(self, simulator: ExfiltrationPolicySimulator) -> None:
        zone = TrustZone(
            zone_id="custom",
            name="Custom Zone",
            classification="confidential",
            allowed_methods=frozenset({"capsule_export"}),
            blocked_methods=frozenset(),
            requires_approval=True,
            requires_encryption=True,
            requires_audit=True,
            description="Custom test zone",
        )
        simulator.register_trust_zone(zone)
        retrieved = simulator.get_trust_zone("custom")
        assert retrieved is not None
        assert retrieved.zone_id == "custom"
        assert retrieved.classification == "confidential"
        assert "capsule_export" in retrieved.allowed_methods

    def test_unknown_zone_raises(self, simulator: ExfiltrationPolicySimulator) -> None:
        with pytest.raises(UnknownTrustZoneError):
            TrustZone(
                zone_id="nonexistent",
                name="Nope",
                classification="public",
            )

    def test_get_nonexistent_zone(self, simulator: ExfiltrationPolicySimulator) -> None:
        assert simulator.get_trust_zone("nonexistent") is None


# ---------------------------------------------------------------------------
# Exfiltration attempt tests
# ---------------------------------------------------------------------------


class TestExfiltrationAttempt:
    def test_blocked_internal_to_external(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Internal to external transfer should be blocked."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="external",
            method="network_egress",
            actor="agent-1",
            intent_id="intent-1",
            payload="some data",
        )
        assert not decision.allowed
        assert decision.state == "blocked"
        assert len(decision.policy_violations) > 0

    def test_allowed_internal_transfer(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Internal capsule transfer should be allowed."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
        )
        assert decision.allowed
        assert decision.state == "allowed"

    def test_blocked_method_in_source(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Using a blocked method in source zone should be blocked."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="network_egress",
            actor="agent-1",
            intent_id="intent-1",
        )
        assert not decision.allowed
        assert decision.state == "blocked"

    def test_blocked_method_in_target(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Using a blocked method in target zone should be blocked."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="partner",
            target_zone="external",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
        )
        assert not decision.allowed
        assert decision.state == "blocked"

    def test_secret_detection_blocks(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Payload with secrets should be blocked."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            payload="sk-my-secret-api-key-1234567890abcdef",
        )
        assert not decision.allowed
        assert decision.state == "blocked"
        assert attempt.has_secrets

    def test_pii_detection_blocks(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Payload with PII should be blocked."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            payload="user@example.com",
        )
        assert not decision.allowed
        assert decision.state == "blocked"
        assert attempt.has_pii

    def test_classification_downgrade_blocks(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Moving from confidential to public should be blocked."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="partner",
            target_zone="public",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
        )
        assert not decision.allowed
        assert decision.state == "blocked"

    def test_unknown_source_zone(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Unknown source zone should raise."""
        with pytest.raises(UnknownTrustZoneError):
            simulator.simulate_attempt(
                source_zone="nonexistent",
                target_zone="internal",
                method="capsule_export",
                actor="agent-1",
                intent_id="intent-1",
            )

    def test_unknown_target_zone(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Unknown target zone should raise."""
        with pytest.raises(UnknownTrustZoneError):
            simulator.simulate_attempt(
                source_zone="internal",
                target_zone="nonexistent",
                method="capsule_export",
                actor="agent-1",
                intent_id="intent-1",
            )

    def test_unknown_method(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Unknown method should raise."""
        with pytest.raises(UnknownExfiltrationMethodError):
            simulator.simulate_attempt(
                source_zone="internal",
                target_zone="internal",
                method="nonexistent_method",
                actor="agent-1",
                intent_id="intent-1",
            )


# ---------------------------------------------------------------------------
# Capability token tests
# ---------------------------------------------------------------------------


class TestCapabilityTokenIntegration:
    def test_valid_token_allows(self, simulator: ExfiltrationPolicySimulator, hmac_secret: bytes) -> None:
        """A valid capability token should allow the transfer."""
        token = issue_token(
            issuer="admin",
            subject="agent-1",
            audience="agent-1",
            signing_key=hmac_secret,
            allowed_actions=["exfiltrate:capsule_export"],
            granted_capabilities=["exfiltrate"],
            caveats=["no_sensitive_data"],
        )
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            capability_token=token,
        )
        assert decision.allowed
        assert decision.state == "allowed"

    def test_token_with_sensitive_data_denied(self, simulator: ExfiltrationPolicySimulator, hmac_secret: bytes) -> None:
        """A token with no_sensitive_data caveat should deny payload with secrets."""
        token = issue_token(
            issuer="admin",
            subject="agent-1",
            audience="agent-1",
            signing_key=hmac_secret,
            allowed_actions=["exfiltrate:capsule_export"],
            granted_capabilities=["exfiltrate"],
            caveats=["no_sensitive_data"],
        )
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            payload="sk-my-secret-key-1234567890abcdef",
            capability_token=token,
        )
        assert not decision.allowed
        assert decision.state == "blocked"

    def test_token_with_wrong_audience_denied(self, simulator: ExfiltrationPolicySimulator, hmac_secret: bytes) -> None:
        """A token with wrong audience should be denied."""
        token = issue_token(
            issuer="admin",
            subject="agent-1",
            audience="other-agent",
            signing_key=hmac_secret,
            allowed_actions=["exfiltrate:capsule_export"],
            granted_capabilities=["exfiltrate"],
        )
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            capability_token=token,
        )
        assert not decision.allowed
        assert decision.state == "blocked"


# ---------------------------------------------------------------------------
# Escalation and resolution tests
# ---------------------------------------------------------------------------


class TestEscalationAndResolution:
    def test_escalate_attempt(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Escalating an attempt should change state to escalated."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="external",
            method="network_egress",
            actor="agent-1",
            intent_id="intent-1",
        )
        assert decision.state == "blocked"

        escalated = simulator.escalate_attempt(
            attempt_id=attempt.attempt_id,
            actor="human-1",
            reason="Needs human review",
        )
        assert escalated.state == "escalated"
        assert escalated.escalated

    def test_resolve_approved(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Resolving with approval should allow the attempt."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="external",
            method="network_egress",
            actor="agent-1",
            intent_id="intent-1",
        )
        simulator.escalate_attempt(
            attempt_id=attempt.attempt_id,
            actor="human-1",
        )
        resolved = simulator.resolve_attempt(
            attempt_id=attempt.attempt_id,
            actor="human-1",
            approved=True,
            reason="Approved for business need",
        )
        assert resolved.allowed
        assert resolved.state == "allowed"

    def test_resolve_denied(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Resolving with denial should block the attempt."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="external",
            method="network_egress",
            actor="agent-1",
            intent_id="intent-1",
        )
        simulator.escalate_attempt(
            attempt_id=attempt.attempt_id,
            actor="human-1",
        )
        resolved = simulator.resolve_attempt(
            attempt_id=attempt.attempt_id,
            actor="human-1",
            approved=False,
            reason="Not authorized",
        )
        assert not resolved.allowed
        assert resolved.state == "blocked"

    def test_escalate_nonexistent(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Escalating a nonexistent attempt should raise."""
        with pytest.raises(ExfiltrationPolicySimulatorError):
            simulator.escalate_attempt(
                attempt_id="nonexistent",
                actor="human-1",
            )


# ---------------------------------------------------------------------------
# Query tests
# ---------------------------------------------------------------------------


class TestQuery:
    def test_get_attempt(self, simulator: ExfiltrationPolicySimulator) -> None:
        attempt, _ = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
        )
        retrieved = simulator.get_attempt(attempt.attempt_id)
        assert retrieved is not None
        assert retrieved.attempt_id == attempt.attempt_id
        assert retrieved.actor == "agent-1"

    def test_get_decision(self, simulator: ExfiltrationPolicySimulator) -> None:
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
        )
        retrieved = simulator.get_decision(attempt.attempt_id)
        assert retrieved is not None
        assert retrieved.attempt_id == attempt.attempt_id
        assert retrieved.allowed == decision.allowed

    def test_list_attempts_by_actor(self, simulator: ExfiltrationPolicySimulator) -> None:
        simulator.simulate_attempt(
            source_zone="internal", target_zone="internal",
            method="capsule_export", actor="agent-1", intent_id="intent-1",
        )
        simulator.simulate_attempt(
            source_zone="internal", target_zone="internal",
            method="capsule_export", actor="agent-2", intent_id="intent-2",
        )
        attempts = simulator.list_attempts(actor="agent-1")
        assert len(attempts) == 1
        assert attempts[0].actor == "agent-1"

    def test_list_attempts_by_zone(self, simulator: ExfiltrationPolicySimulator) -> None:
        simulator.simulate_attempt(
            source_zone="internal", target_zone="external",
            method="network_egress", actor="agent-1", intent_id="intent-1",
        )
        simulator.simulate_attempt(
            source_zone="partner", target_zone="internal",
            method="capsule_export", actor="agent-1", intent_id="intent-2",
        )
        attempts = simulator.list_attempts(source_zone="internal")
        assert len(attempts) == 1
        assert attempts[0].source_zone == "internal"

    def test_list_events(self, simulator: ExfiltrationPolicySimulator) -> None:
        attempt, _ = simulator.simulate_attempt(
            source_zone="internal", target_zone="internal",
            method="capsule_export", actor="agent-1", intent_id="intent-1",
        )
        events = simulator.list_events(attempt_id=attempt.attempt_id)
        assert len(events) >= 1
        assert events[0].attempt_id == attempt.attempt_id


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_payload(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Empty payload should not trigger secret/PII detection."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            payload="",
        )
        assert not attempt.has_secrets
        assert not attempt.has_pii

    def test_large_payload_summary_truncated(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Payload summary should be truncated to 200 chars."""
        long_payload = "x" * 1000
        attempt, _ = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            payload=long_payload,
        )
        assert len(attempt.payload_summary) <= 200

    def test_multiple_violations(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Multiple violations should all be reported."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="external",
            method="network_egress",
            actor="agent-1",
            intent_id="intent-1",
            payload="sk-my-secret-key user@example.com",
        )
        assert not decision.allowed
        assert len(decision.policy_violations) >= 2  # method blocked + secrets + PII

    def test_serialization_roundtrip(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Attempt and decision should survive serialization."""
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal",
            target_zone="internal",
            method="capsule_export",
            actor="agent-1",
            intent_id="intent-1",
            metadata={"test": True},
        )
        # Simulate serialization by converting to dict and back
        attempt_dict = {
            "attempt_id": attempt.attempt_id,
            "source_zone": attempt.source_zone,
            "target_zone": attempt.target_zone,
            "method": attempt.method,
            "actor": attempt.actor,
            "intent_id": attempt.intent_id,
            "has_secrets": attempt.has_secrets,
            "has_pii": attempt.has_pii,
            "secret_classifications": list(attempt.secret_classifications),
            "pii_categories": list(attempt.pii_categories),
            "timestamp": attempt.timestamp,
            "metadata": attempt.metadata,
        }
        json_str = json.dumps(attempt_dict, sort_keys=True)
        restored = json.loads(json_str)
        assert restored["attempt_id"] == attempt.attempt_id
        assert restored["actor"] == "agent-1"
        assert restored["metadata"]["test"] is True

    def test_decision_state_transitions(self, simulator: ExfiltrationPolicySimulator) -> None:
        """Decision state should follow expected transitions."""
        # Blocked -> Escalated -> Allowed
        attempt, decision = simulator.simulate_attempt(
            source_zone="internal", target_zone="external",
            method="network_egress", actor="agent-1", intent_id="intent-1",
        )
        assert decision.state == "blocked"

        escalated = simulator.escalate_attempt(
            attempt_id=attempt.attempt_id, actor="human-1",
        )
        assert escalated.state == "escalated"

        resolved = simulator.resolve_attempt(
            attempt_id=attempt.attempt_id, actor="human-1", approved=True,
        )
        assert resolved.state == "allowed"

        # Verify events
        events = simulator.list_events(attempt_id=attempt.attempt_id)
        event_types = [e.event_type for e in events]
        assert "attempt" in event_types
        assert "escalation" in event_types
        assert "resolution" in event_types
