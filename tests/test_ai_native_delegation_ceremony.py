"""
Tests for the delegation ceremony module.

Covers:
- Proposal with valid and invalid inputs
- Acceptance and child grant issuance
- Revocation and child grant revocation
- Cancellation and rejection
- Expiry detection
- State transition validation
- Serialization round-trip
- Policy enforcement (delegator must hold capability)
- Edge cases: unknown ceremony, invalid state transitions
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.delegation_ceremony import (
    DelegationCeremony,
    DelegationCeremonyRecord,
    DelegationCaveat,
    DelegationProof,
    DelegationCeremonyError,
    InvalidCeremonyStateError,
    InvalidDelegationKindError,
    UnknownCeremonyError,
    PolicyDeniedError,
    VALID_CEREMONY_STATES,
    VALID_DELEGATION_KINDS,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def ledger_db_path() -> str:
    """Create a temporary ledger database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def wallet(db_path: str) -> CapabilityWallet:
    """Create a CapabilityWallet for testing."""
    return CapabilityWallet(db_path)


@pytest.fixture
def ledger(ledger_db_path: str) -> CausalLedger:
    """Create a CausalLedger for testing."""
    return CausalLedger(ledger_db_path)


@pytest.fixture
def ceremony(wallet: CapabilityWallet, ledger: CausalLedger) -> DelegationCeremony:
    """Create a DelegationCeremony for testing."""
    return DelegationCeremony(wallet, ledger)


@pytest.fixture
def delegator_grant(wallet: CapabilityWallet) -> str:
    """Create a grant for the delegator and return its grant_id."""
    grant = wallet.issue_for_intent(
        intent_id="intent-001",
        subject="alice",
        adapter="*",
        allowed_actions=["*"],
        granted_capabilities=["delegate", "execute"],
        ttl_seconds=3600,
        metadata={"role": "admin"},
    )
    return grant.grant_id


@pytest.fixture
def delegator_capability_ref(wallet: CapabilityWallet, delegator_grant: str) -> str:
    """Get the capability ref for the delegator's grant."""
    grant = wallet.require(delegator_grant)
    return make_object_ref("capability", grant.token_id)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _now_plus(seconds: int) -> str:
    """Return an ISO timestamp seconds from now."""
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Tests: Proposal
# ---------------------------------------------------------------------------


class TestPropose:
    """Tests for DelegationCeremony.propose()."""

    def test_propose_valid(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Propose a valid delegation ceremony."""
        record = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            caveats=[
                DelegationCaveat(caveat_type="max_actions", value="10", description="Max 10 actions"),
                DelegationCaveat(caveat_type="no_irreversible", value="true", description="No irreversible actions"),
            ],
            expires_at=_now_plus(3600),
            metadata={"purpose": "test delegation"},
        )

        assert record.ceremony_id is not None
        assert record.delegator_id == "alice"
        assert record.delegatee_id == "bob"
        assert record.delegation_kind == "human_to_agent"
        assert record.intent_id == "intent-001"
        assert record.capability_ref == delegator_capability_ref
        assert record.state == "proposed"
        assert len(record.caveats) == 2
        assert record.expires_at is not None
        assert record.metadata.get("purpose") == "test delegation"
        assert record.parent_ceremony_id is None

    def test_propose_with_parent(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Propose a delegation with a parent ceremony ID."""
        parent = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        child = ceremony.propose(
            delegator_id="bob",
            delegatee_id="charlie",
            delegation_kind="agent_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            parent_ceremony_id=parent.ceremony_id,
        )
        assert child.parent_ceremony_id == parent.ceremony_id

    def test_propose_invalid_kind(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Propose with an invalid delegation kind raises error."""
        with pytest.raises(InvalidDelegationKindError):
            ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="invalid_kind",
                intent_id="intent-001",
                capability_ref=delegator_capability_ref,
            )

    def test_propose_invalid_capability_ref(self, ceremony: DelegationCeremony) -> None:
        """Propose with an invalid capability ref raises error."""
        with pytest.raises(DelegationCeremonyError):
            ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="human_to_agent",
                intent_id="intent-001",
                capability_ref="ai://intent/unknown",
            )

    def test_propose_unknown_capability(self, ceremony: DelegationCeremony) -> None:
        """Propose with a capability not in the wallet raises error."""
        ref = make_object_ref("capability", "nonexistent-token")
        with pytest.raises(DelegationCeremonyError):
            ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="human_to_agent",
                intent_id="intent-001",
                capability_ref=ref,
            )

    def test_propose_wrong_subject(self, ceremony: DelegationCeremony, wallet: CapabilityWallet) -> None:
        """Propose where delegator is not the grant subject raises PolicyDeniedError."""
        grant = wallet.issue_for_intent(
            intent_id="intent-001",
            subject="not-alice",
            adapter="*",
            allowed_actions=["*"],
            ttl_seconds=3600,
        )
        ref = make_object_ref("capability", grant.token_id)
        with pytest.raises(PolicyDeniedError):
            ceremony.propose(
                delegator_id="alice",
                delegatee_id="bob",
                delegation_kind="human_to_agent",
                intent_id="intent-001",
                capability_ref=ref,
            )

    def test_propose_with_proofs(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Propose with proofs."""
        proof = DelegationProof(
            proof_type="human_approval",
            proof_id="approval-001",
            evidence={"approved_by": "admin"},
            verifier="human_verifier",
            confidence=1.0,
        )
        record = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            proofs=[proof],
        )
        assert len(record.proofs) == 1
        assert record.proofs[0].proof_id == "approval-001"


# ---------------------------------------------------------------------------
# Tests: Acceptance
# ---------------------------------------------------------------------------


class TestAccept:
    """Tests for DelegationCeremony.accept()."""

    def test_accept_valid(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Accept a proposed delegation."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            caveats=[
                DelegationCaveat(caveat_type="max_actions", value="5", description="Max 5 actions"),
            ],
            expires_at=_now_plus(3600),
        )

        accepted = ceremony.accept(proposed.ceremony_id)

        assert accepted.state == "active"
        assert accepted.updated_at > accepted.created_at
        assert "child_grant_id" in accepted.metadata
        assert "child_token_id" in accepted.metadata

        # Verify the child grant exists in the wallet
        child_grant_id = accepted.metadata["child_grant_id"]
        child_grant = ceremony._wallet.get(child_grant_id)
        assert child_grant is not None
        assert child_grant.status == "active"
        assert child_grant.subject == "alice"  # subject inherited from parent

    def test_accept_with_additional_proofs(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Accept with additional proofs."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        proof = DelegationProof(
            proof_type="policy_check",
            proof_id="policy-001",
            evidence={"policy": "allow_all"},
            verifier="policy_engine",
        )
        accepted = ceremony.accept(proposed.ceremony_id, proofs=[proof])
        assert len(accepted.proofs) == 1

    def test_accept_not_proposed(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Accept a ceremony not in 'proposed' state raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.cancel(proposed.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.accept(proposed.ceremony_id)

    def test_accept_unknown_ceremony(self, ceremony: DelegationCeremony) -> None:
        """Accept an unknown ceremony raises error."""
        with pytest.raises(UnknownCeremonyError):
            ceremony.accept("nonexistent-ceremony")


# ---------------------------------------------------------------------------
# Tests: Revocation
# ---------------------------------------------------------------------------


class TestRevoke:
    """Tests for DelegationCeremony.revoke()."""

    def test_revoke_valid(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Revoke an active delegation."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        accepted = ceremony.accept(proposed.ceremony_id)

        revoked = ceremony.revoke(accepted.ceremony_id, reason="No longer needed")

        assert revoked.state == "revoked"
        assert revoked.metadata.get("revocation_reason") == "No longer needed"

        # Verify the child grant is revoked
        child_grant_id = accepted.metadata["child_grant_id"]
        child_grant = ceremony._wallet.get(child_grant_id)
        assert child_grant is not None
        assert child_grant.status == "revoked"

    def test_revoke_not_active(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Revoke a ceremony not in 'active' state raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.revoke(proposed.ceremony_id)

    def test_revoke_unknown_ceremony(self, ceremony: DelegationCeremony) -> None:
        """Revoke an unknown ceremony raises error."""
        with pytest.raises(UnknownCeremonyError):
            ceremony.revoke("nonexistent-ceremony")


# ---------------------------------------------------------------------------
# Tests: Cancellation
# ---------------------------------------------------------------------------


class TestCancel:
    """Tests for DelegationCeremony.cancel()."""

    def test_cancel_valid(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Cancel a proposed delegation."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )

        cancelled = ceremony.cancel(proposed.ceremony_id, reason="Changed my mind")

        assert cancelled.state == "cancelled"
        assert cancelled.metadata.get("cancellation_reason") == "Changed my mind"

    def test_cancel_not_proposed(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Cancel a ceremony not in 'proposed' state raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.accept(proposed.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.cancel(proposed.ceremony_id)


# ---------------------------------------------------------------------------
# Tests: Rejection
# ---------------------------------------------------------------------------


class TestReject:
    """Tests for DelegationCeremony.reject()."""

    def test_reject_valid(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Reject a proposed delegation."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )

        rejected = ceremony.reject(proposed.ceremony_id, reason="Not authorized")

        assert rejected.state == "rejected"
        assert rejected.metadata.get("rejection_reason") == "Not authorized"

    def test_reject_not_proposed(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Reject a ceremony not in 'proposed' state raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.accept(proposed.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.reject(proposed.ceremony_id)


# ---------------------------------------------------------------------------
# Tests: Expiry
# ---------------------------------------------------------------------------


class TestExpiry:
    """Tests for DelegationCeremony.check_expiry()."""

    def test_expiry_detection(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Check that an active ceremony with past expiry transitions to expired."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            expires_at=_now_plus(-10),  # already expired
        )
        accepted = ceremony.accept(proposed.ceremony_id)

        result = ceremony.check_expiry(accepted.ceremony_id)
        assert result.state == "expired"

    def test_expiry_not_reached(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Check that an active ceremony with future expiry stays active."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            expires_at=_now_plus(3600),
        )
        accepted = ceremony.accept(proposed.ceremony_id)

        result = ceremony.check_expiry(accepted.ceremony_id)
        assert result.state == "active"

    def test_expiry_no_expires_at(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Check that a ceremony without expiry stays active."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        accepted = ceremony.accept(proposed.ceremony_id)

        result = ceremony.check_expiry(accepted.ceremony_id)
        assert result.state == "active"


# ---------------------------------------------------------------------------
# Tests: Query
# ---------------------------------------------------------------------------


class TestQuery:
    """Tests for DelegationCeremony query methods."""

    def test_get(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Retrieve a ceremony by ID."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        retrieved = ceremony.get(proposed.ceremony_id)
        assert retrieved is not None
        assert retrieved.ceremony_id == proposed.ceremony_id

    def test_get_unknown(self, ceremony: DelegationCeremony) -> None:
        """Retrieve an unknown ceremony returns None."""
        assert ceremony.get("nonexistent") is None

    def test_list_all(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """List all ceremonies."""
        ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.propose(
            delegator_id="alice",
            delegatee_id="charlie",
            delegation_kind="human_to_agent",
            intent_id="intent-002",
            capability_ref=delegator_capability_ref,
        )
        all_ceremonies = ceremony.list()
        assert len(all_ceremonies) == 2

    def test_list_filter_by_delegator(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """List ceremonies filtered by delegator."""
        ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.propose(
            delegator_id="bob",
            delegatee_id="charlie",
            delegation_kind="agent_to_agent",
            intent_id="intent-002",
            capability_ref=delegator_capability_ref,
        )
        alice_ceremonies = ceremony.list(delegator_id="alice")
        assert len(alice_ceremonies) == 1
        assert alice_ceremonies[0].delegatee_id == "bob"

    def test_list_filter_by_state(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """List ceremonies filtered by state."""
        p1 = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        p2 = ceremony.propose(
            delegator_id="alice",
            delegatee_id="charlie",
            delegation_kind="human_to_agent",
            intent_id="intent-002",
            capability_ref=delegator_capability_ref,
        )
        ceremony.cancel(p1.ceremony_id)

        proposed = ceremony.list(state="proposed")
        assert len(proposed) == 1
        assert proposed[0].ceremony_id == p2.ceremony_id

        cancelled = ceremony.list(state="cancelled")
        assert len(cancelled) == 1
        assert cancelled[0].ceremony_id == p1.ceremony_id


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for DelegationCeremony serialization."""

    def test_to_dict(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Serialize a ceremony to dict."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            caveats=[
                DelegationCaveat(caveat_type="max_actions", value="10", description="Max 10"),
            ],
            metadata={"key": "value"},
        )
        data = ceremony.to_dict(proposed.ceremony_id)
        assert data["ceremony_id"] == proposed.ceremony_id
        assert data["delegator_id"] == "alice"
        assert data["delegatee_id"] == "bob"
        assert data["state"] == "proposed"
        assert len(data["caveats"]) == 1
        assert data["caveats"][0]["caveat_type"] == "max_actions"
        assert data["metadata"]["key"] == "value"

    def test_from_dict(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Deserialize a ceremony from dict."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        data = ceremony.to_dict(proposed.ceremony_id)
        data["state"] = "active"
        data["metadata"]["restored"] = True

        restored = ceremony.from_dict(data)
        assert restored.ceremony_id == proposed.ceremony_id
        assert restored.state == "active"
        assert restored.metadata["restored"] is True

        # Verify it's now in the in-memory store
        retrieved = ceremony.get(proposed.ceremony_id)
        assert retrieved is not None
        assert retrieved.state == "active"


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in delegation ceremony."""

    def test_double_accept_fails(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Accepting an already accepted ceremony raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.accept(proposed.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.accept(proposed.ceremony_id)

    def test_double_revoke_fails(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Revoking an already revoked ceremony raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        accepted = ceremony.accept(proposed.ceremony_id)
        ceremony.revoke(accepted.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.revoke(accepted.ceremony_id)

    def test_cancel_after_accept_fails(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Cancelling an accepted ceremony raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.accept(proposed.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.cancel(proposed.ceremony_id)

    def test_reject_after_accept_fails(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Rejecting an accepted ceremony raises error."""
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
        )
        ceremony.accept(proposed.ceremony_id)
        with pytest.raises(InvalidCeremonyStateError):
            ceremony.reject(proposed.ceremony_id)

    def test_all_valid_states(self) -> None:
        """Verify all valid ceremony states are defined."""
        assert "proposed" in VALID_CEREMONY_STATES
        assert "active" in VALID_CEREMONY_STATES
        assert "revoked" in VALID_CEREMONY_STATES
        assert "expired" in VALID_CEREMONY_STATES
        assert "cancelled" in VALID_CEREMONY_STATES
        assert "rejected" in VALID_CEREMONY_STATES

    def test_all_valid_delegation_kinds(self) -> None:
        """Verify all valid delegation kinds are defined."""
        assert "human_to_agent" in VALID_DELEGATION_KINDS
        assert "agent_to_agent" in VALID_DELEGATION_KINDS
        assert "human_to_human" in VALID_DELEGATION_KINDS
        assert "agent_to_human" in VALID_DELEGATION_KINDS

    def test_ceremony_with_all_caveat_types(self, ceremony: DelegationCeremony, delegator_capability_ref: str) -> None:
        """Propose a ceremony with all caveat types."""
        caveats = [
            DelegationCaveat(caveat_type="max_actions", value="10", description="Max 10"),
            DelegationCaveat(caveat_type="no_irreversible", value="true", description="No irreversible"),
            DelegationCaveat(caveat_type="deny_action", value="delete", description="No delete"),
            DelegationCaveat(caveat_type="expires", value=_now_plus(3600), description="Expires in 1h"),
            DelegationCaveat(caveat_type="no_external_communication", value="true", description="No external"),
            DelegationCaveat(caveat_type="no_sensitive_export", value="true", description="No sensitive export"),
            DelegationCaveat(caveat_type="no_financial", value="true", description="No financial"),
            DelegationCaveat(caveat_type="no_schedule_change", value="true", description="No schedule change"),
            DelegationCaveat(caveat_type="require_param", value="identity_verified=true", description="Require verified"),
            DelegationCaveat(caveat_type="target_node", value="node-001", description="Target node"),
        ]
        proposed = ceremony.propose(
            delegator_id="alice",
            delegatee_id="bob",
            delegation_kind="human_to_agent",
            intent_id="intent-001",
            capability_ref=delegator_capability_ref,
            caveats=caveats,
        )
        assert len(proposed.caveats) == 10

    def test_close(self, ceremony: DelegationCeremony) -> None:
        """Close the ceremony manager."""
        ceremony.close()
        # After close, the ceremonies dict should be empty
        assert len(ceremony._ceremonies) == 0
