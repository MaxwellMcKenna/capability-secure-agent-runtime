"""
Tests for the dispute process v2 module.

Covers evidence bundles, verifier witnesses, partial settlement, appeal,
state transitions, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.dispute_process import (
    Appeal,
    AppealError,
    AppealState,
    DisputeProcessEngine,
    DisputeProcessError,
    DisputeProcessRecord,
    DisputeProcessState,
    EvidenceBundle,
    EvidenceBundleError,
    InvalidStateTransitionError,
    PartialSettlement,
    PartialSettlementError,
    VerifierWitness,
)
from agent_environment_lab.ai_native.dispute import DisputeOutcome
from agent_environment_lab.ai_native.proof_model import Evidence, Witness, VerifierResult
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def engine(db_path: str) -> Generator[DisputeProcessEngine, None, None]:
    """Create a DisputeProcessEngine with a temporary database."""
    eng = DisputeProcessEngine(db_path)
    yield eng
    eng.close()


@pytest.fixture
def engine_with_verifier(db_path: str) -> Generator[DisputeProcessEngine, None, None]:
    """Create a DisputeProcessEngine with a VerifierMesh."""
    mesh = VerifierMesh(db_path.replace(".db", "_verifier.db"))
    # Register a simple static check verifier
    mesh.register(VerifierSpec(
        name="always_pass",
        verifier_type="static_check",
        check_data="truthy",
    ))
    mesh.register(VerifierSpec(
        name="always_fail",
        verifier_type="static_check",
        check_data="",
    ))
    eng = DisputeProcessEngine(db_path, verifier_mesh=mesh)
    yield eng
    eng.close()
    mesh.close()


@pytest.fixture
def sample_dispute(engine: DisputeProcessEngine) -> DisputeProcessRecord:
    """Create a sample dispute for testing."""
    return engine.open_dispute(
        ref="contract-001",
        claimant="agent-alpha",
        respondent="agent-beta",
        claim="Work was not completed as specified",
    )


# ---------------------------------------------------------------------------
# Test: Open dispute
# ---------------------------------------------------------------------------


class TestOpenDispute:
    def test_open_dispute_success(self, engine: DisputeProcessEngine) -> None:
        record = engine.open_dispute(
            ref="ref-1",
            claimant="alice",
            respondent="bob",
            claim="Bob failed to deliver",
        )
        assert record.dispute_id
        assert record.ref == "ref-1"
        assert record.claimant == "alice"
        assert record.respondent == "bob"
        assert record.claim == "Bob failed to deliver"
        assert record.state == DisputeProcessState.OPEN.value
        assert record.created_at
        assert record.updated_at

    def test_open_dispute_with_metadata(self, engine: DisputeProcessEngine) -> None:
        record = engine.open_dispute(
            ref="ref-2",
            claimant="alice",
            respondent="bob",
            claim="Dispute with metadata",
            metadata={"source": "market", "contract_id": "c-123"},
        )
        assert record.metadata["source"] == "market"
        assert record.metadata["contract_id"] == "c-123"

    def test_get_dispute_not_found(self, engine: DisputeProcessEngine) -> None:
        assert engine.get_dispute("nonexistent") is None

    def test_require_dispute_not_found(self, engine: DisputeProcessEngine) -> None:
        with pytest.raises(KeyError, match="not found"):
            engine.require_dispute("nonexistent")

    def test_list_disputes_empty(self, engine: DisputeProcessEngine) -> None:
        assert engine.list_disputes() == []

    def test_list_disputes_filter_by_state(self, engine: DisputeProcessEngine) -> None:
        engine.open_dispute(ref="r1", claimant="a", respondent="b", claim="c1")
        engine.open_dispute(ref="r2", claimant="a", respondent="b", claim="c2")
        open_disputes = engine.list_disputes(state=DisputeProcessState.OPEN.value)
        assert len(open_disputes) == 2
        closed_disputes = engine.list_disputes(state=DisputeProcessState.CLOSED.value)
        assert len(closed_disputes) == 0


# ---------------------------------------------------------------------------
# Test: State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_full_lifecycle(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id

        # OPEN -> EVIDENCE_GATHERING
        r = engine.start_evidence_gathering(did)
        assert r.state == DisputeProcessState.EVIDENCE_GATHERING.value

        # EVIDENCE_GATHERING -> VERIFIER_REVIEW
        r = engine.start_verifier_review(did)
        assert r.state == DisputeProcessState.VERIFIER_REVIEW.value

        # VERIFIER_REVIEW -> RESOLUTION_PENDING
        r = engine.mark_resolution_pending(did)
        assert r.state == DisputeProcessState.RESOLUTION_PENDING.value

        # RESOLUTION_PENDING -> RESOLVED
        r = engine.resolve_dispute(did, outcome=DisputeOutcome.CLAIMANT_WINS.value, reason="Evidence supports claimant")
        assert r.state == DisputeProcessState.RESOLVED.value
        assert r.outcome == DisputeOutcome.CLAIMANT_WINS.value
        assert r.resolution is not None
        assert r.resolution["outcome"] == DisputeOutcome.CLAIMANT_WINS.value
        assert r.resolution["reason"] == "Evidence supports claimant"

        # RESOLVED -> CLOSED
        r = engine.close_dispute(did)
        assert r.state == DisputeProcessState.CLOSED.value

    def test_invalid_transition(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        # Cannot go from OPEN directly to RESOLVED
        with pytest.raises(InvalidStateTransitionError):
            engine.resolve_dispute(did, outcome=DisputeOutcome.CLAIMANT_WINS.value, reason="test")

    def test_close_from_any_state(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        r = engine.close_dispute(did)
        assert r.state == DisputeProcessState.CLOSED.value

    def test_cannot_close_twice(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.close_dispute(did)
        with pytest.raises(InvalidStateTransitionError):
            engine.close_dispute(did)

    def test_resolve_with_invalid_outcome(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        with pytest.raises(ValueError, match="Invalid outcome"):
            engine.resolve_dispute(did, outcome="invalid_outcome", reason="test")


# ---------------------------------------------------------------------------
# Test: Evidence bundles
# ---------------------------------------------------------------------------


class TestEvidenceBundles:
    def test_submit_evidence_bundle(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        evidence1 = Evidence(description="Screenshot of work", data={"url": "https://example.com/screenshot.png"})
        evidence2 = Evidence(description="Log file", data={"hash": "abc123"})

        bundle = engine.submit_evidence_bundle(
            dispute_id=did,
            submitted_by=sample_dispute.claimant,
            items=[evidence1, evidence2],
            metadata={"source": "manual"},
        )
        assert bundle.bundle_id
        assert bundle.dispute_id == did
        assert bundle.submitted_by == sample_dispute.claimant
        assert len(bundle.items) == 2
        assert bundle.items[0]["description"] == "Screenshot of work"
        assert bundle.items[1]["description"] == "Log file"

    def test_get_evidence_bundles(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.submit_evidence_bundle(did, submitted_by="alice", items=[Evidence(description="Item 1")])
        engine.submit_evidence_bundle(did, submitted_by="bob", items=[Evidence(description="Item 2")])

        bundles = engine.get_evidence_bundles(did)
        assert len(bundles) == 2
        assert bundles[0].submitted_by == "alice"
        assert bundles[1].submitted_by == "bob"

    def test_submit_evidence_in_closed_state(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.close_dispute(did)
        with pytest.raises(EvidenceBundleError, match="Cannot submit evidence"):
            engine.submit_evidence_bundle(did, submitted_by="alice")

    def test_evidence_bundle_serialization(self) -> None:
        evidence = Evidence(description="Test evidence", data={"key": "value"})
        bundle = EvidenceBundle(
            dispute_id="d-1",
            submitted_by="alice",
            items=[asdict(evidence)],
        )
        d = bundle.to_dict()
        restored = EvidenceBundle.from_dict(d)
        assert restored.bundle_id == bundle.bundle_id
        assert restored.dispute_id == "d-1"
        assert len(restored.items) == 1
        assert restored.items[0]["description"] == "Test evidence"


# ---------------------------------------------------------------------------
# Test: Verifier witnesses
# ---------------------------------------------------------------------------


class TestVerifierWitnesses:
    def test_add_verifier_witness_with_mesh(self, engine_with_verifier: DisputeProcessEngine) -> None:
        record = engine_with_verifier.open_dispute(ref="r1", claimant="a", respondent="b", claim="c")
        did = record.dispute_id
        engine_with_verifier.start_evidence_gathering(did)

        # Find the always_pass verifier
        mesh = engine_with_verifier._verifier_mesh
        assert mesh is not None
        verifiers = mesh.list()
        pass_verifier = [v for v in verifiers if v.name == "always_pass"][0]

        witness = engine_with_verifier.add_verifier_witness(
            dispute_id=did,
            verifier_id=pass_verifier.verifier_id,
            testimony="Verifier confirms the evidence is valid",
        )
        assert witness.witness_id
        assert witness.verifier_id == pass_verifier.verifier_id
        assert witness.verifier_name == "always_pass"
        assert witness.result is not None
        assert witness.result["passed"] is True
        assert witness.testimony == "Verifier confirms the evidence is valid"

    def test_add_verifier_witness_fail(self, engine_with_verifier: DisputeProcessEngine) -> None:
        record = engine_with_verifier.open_dispute(ref="r2", claimant="a", respondent="b", claim="c")
        did = record.dispute_id
        engine_with_verifier.start_evidence_gathering(did)

        mesh = engine_with_verifier._verifier_mesh
        assert mesh is not None
        fail_verifier = [v for v in mesh.list() if v.name == "always_fail"][0]

        witness = engine_with_verifier.add_verifier_witness(
            dispute_id=did,
            verifier_id=fail_verifier.verifier_id,
        )
        assert witness.result is not None
        assert witness.result["passed"] is False

    def test_add_verifier_witness_without_mesh(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        # Without a mesh, the verifier won't be found, but the witness is still added
        witness = engine.add_verifier_witness(
            dispute_id=did,
            verifier_id="nonexistent-verifier",
            testimony="Manual testimony",
        )
        assert witness.verifier_id == "nonexistent-verifier"
        assert witness.verifier_name == ""  # Not found
        assert witness.result is None  # No mesh to run

    def test_get_verifier_witnesses(self, engine_with_verifier: DisputeProcessEngine) -> None:
        record = engine_with_verifier.open_dispute(ref="r3", claimant="a", respondent="b", claim="c")
        did = record.dispute_id
        engine_with_verifier.start_evidence_gathering(did)

        mesh = engine_with_verifier._verifier_mesh
        assert mesh is not None
        pass_verifier = [v for v in mesh.list() if v.name == "always_pass"][0]

        engine_with_verifier.add_verifier_witness(did, verifier_id=pass_verifier.verifier_id)
        witnesses = engine_with_verifier.get_verifier_witnesses(did)
        assert len(witnesses) == 1
        assert witnesses[0].verifier_name == "always_pass"


# ---------------------------------------------------------------------------
# Test: Partial settlement
# ---------------------------------------------------------------------------


class TestPartialSettlement:
    def test_add_partial_settlement(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)

        settlement = engine.add_partial_settlement(
            dispute_id=did,
            amount=50.0,
            currency="FCT",
            recipient=sample_dispute.claimant,
            reason="Partial payment for completed portion",
        )
        assert settlement.settlement_id
        assert settlement.amount == 50.0
        assert settlement.currency == "FCT"
        assert settlement.recipient == sample_dispute.claimant

        # Check state transitioned to PARTIALLY_SETTLED
        record = engine.require_dispute(did)
        assert record.state == DisputeProcessState.PARTIALLY_SETTLED.value

    def test_multiple_partial_settlements(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)

        engine.add_partial_settlement(did, amount=30.0, recipient="alice", reason="First")
        engine.add_partial_settlement(did, amount=20.0, recipient="bob", reason="Second")

        settlements = engine.get_partial_settlements(did)
        assert len(settlements) == 2
        assert engine.total_settled_amount(did) == 50.0

    def test_partial_settlement_invalid_state(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        # Cannot add partial settlement in OPEN state
        with pytest.raises(PartialSettlementError, match="Cannot add partial settlement"):
            engine.add_partial_settlement(did, amount=10.0, recipient="alice")

    def test_partial_settlement_negative_amount(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        with pytest.raises(PartialSettlementError, match="Amount must be positive"):
            engine.add_partial_settlement(did, amount=-10.0, recipient="alice")


# ---------------------------------------------------------------------------
# Test: Appeal
# ---------------------------------------------------------------------------


class TestAppeal:
    def test_file_appeal(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")

        appeal = engine.file_appeal(
            dispute_id=did,
            appellant=sample_dispute.claimant,
            reason="Evidence was not properly considered",
            evidence=[Evidence(description="New evidence", data={"key": "value"})],
        )
        assert appeal.appeal_id
        assert appeal.appellant == sample_dispute.claimant
        assert appeal.reason == "Evidence was not properly considered"
        assert len(appeal.evidence) == 1
        assert appeal.state == AppealState.PENDING.value

        # Check state transitioned to APPEALED
        record = engine.require_dispute(did)
        assert record.state == DisputeProcessState.APPEALED.value

    def test_decide_appeal_upheld(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        appeal = engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")

        decided = engine.decide_appeal(did, appeal.appeal_id, decision=AppealState.UPHELD.value, decided_by="arbitrator")
        assert decided.state == AppealState.UPHELD.value
        assert decided.decision == AppealState.UPHELD.value
        assert decided.decided_by == "arbitrator"
        assert decided.decided_at

    def test_decide_appeal_overturned(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        appeal = engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")

        decided = engine.decide_appeal(did, appeal.appeal_id, decision=AppealState.OVERTURNED.value, decided_by="arbitrator")
        assert decided.state == AppealState.OVERTURNED.value

    def test_decide_appeal_dismissed(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        appeal = engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")

        decided = engine.decide_appeal(did, appeal.appeal_id, decision=AppealState.DISMISSED.value, decided_by="arbitrator")
        assert decided.state == AppealState.DISMISSED.value

    def test_file_appeal_invalid_state(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        # Cannot file appeal in OPEN state
        with pytest.raises(AppealError, match="Cannot file appeal"):
            engine.file_appeal(did, appellant="alice", reason="test")

    def test_decide_appeal_not_found(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")

        with pytest.raises(AppealError, match="not found"):
            engine.decide_appeal(did, "nonexistent-appeal", decision=AppealState.UPHELD.value, decided_by="arbitrator")

    def test_decide_appeal_invalid_decision(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        appeal = engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")

        with pytest.raises(AppealError, match="Invalid appeal decision"):
            engine.decide_appeal(did, appeal.appeal_id, decision="invalid", decided_by="arbitrator")


# ---------------------------------------------------------------------------
# Test: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_dispute_process_record_serialization(self) -> None:
        record = DisputeProcessRecord(
            ref="test-ref",
            claimant="alice",
            respondent="bob",
            claim="test claim",
            metadata={"key": "value"},
        )
        d = record.to_dict()
        restored = DisputeProcessRecord.from_dict(d)
        assert restored.ref == "test-ref"
        assert restored.claimant == "alice"
        assert restored.respondent == "bob"
        assert restored.claim == "test claim"
        assert restored.metadata["key"] == "value"
        assert restored.dispute_id == record.dispute_id

    def test_appeal_serialization(self) -> None:
        appeal = Appeal(
            dispute_id="d-1",
            appellant="alice",
            reason="Appeal reason",
            evidence=[{"description": "Evidence 1"}],
        )
        d = appeal.to_dict()
        restored = Appeal.from_dict(d)
        assert restored.appeal_id == appeal.appeal_id
        assert restored.dispute_id == "d-1"
        assert restored.appellant == "alice"
        assert len(restored.evidence) == 1

    def test_partial_settlement_serialization(self) -> None:
        settlement = PartialSettlement(
            dispute_id="d-1",
            amount=100.0,
            currency="FCT",
            recipient="alice",
            reason="Partial payment",
        )
        d = settlement.to_dict()
        restored = PartialSettlement.from_dict(d)
        assert restored.settlement_id == settlement.settlement_id
        assert restored.amount == 100.0
        assert restored.recipient == "alice"


# ---------------------------------------------------------------------------
# Test: Events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_are_recorded(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.CLAIMANT_WINS.value, reason="Evidence supports claimant")
        engine.close_dispute(did)

        events = engine.get_events(did)
        event_types = [e["event_type"] for e in events]
        assert "dispute.opened" in event_types
        assert "dispute.evidence_gathering_started" in event_types
        assert "dispute.verifier_review_started" in event_types
        assert "dispute.resolution_pending" in event_types
        assert "dispute.resolved" in event_types
        assert "dispute.closed" in event_types

    def test_evidence_bundle_event(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.submit_evidence_bundle(did, submitted_by="alice")
        events = engine.get_events(did)
        assert any(e["event_type"] == "evidence_bundle.submitted" for e in events)

    def test_partial_settlement_event(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.add_partial_settlement(did, amount=25.0, recipient="alice")
        events = engine.get_events(did)
        assert any(e["event_type"] == "partial_settlement.added" for e in events)

    def test_appeal_event(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")
        events = engine.get_events(did)
        assert any(e["event_type"] == "appeal.filed" for e in events)


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_dispute_with_empty_ref(self, engine: DisputeProcessEngine) -> None:
        record = engine.open_dispute(ref="", claimant="a", respondent="b", claim="c")
        assert record.ref == ""

    def test_dispute_with_long_claim(self, engine: DisputeProcessEngine) -> None:
        long_claim = "A" * 10000
        record = engine.open_dispute(ref="r1", claimant="a", respondent="b", claim=long_claim)
        assert record.claim == long_claim

    def test_multiple_appeals(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")

        appeal1 = engine.file_appeal(did, appellant=sample_dispute.claimant, reason="First appeal")
        appeal2 = engine.file_appeal(did, appellant=sample_dispute.respondent, reason="Second appeal")

        appeals = engine.get_appeals(did)
        assert len(appeals) == 2
        assert appeals[0].appeal_id == appeal1.appeal_id
        assert appeals[1].appeal_id == appeal2.appeal_id

    def test_resolve_after_partial_settlement(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.add_partial_settlement(did, amount=50.0, recipient="alice")

        # Can still resolve after partial settlement
        r = engine.resolve_dispute(did, outcome=DisputeOutcome.SPLIT.value, reason="Split decision")
        assert r.state == DisputeProcessState.RESOLVED.value
        assert r.outcome == DisputeOutcome.SPLIT.value

    def test_resolve_after_appeal(self, engine: DisputeProcessEngine, sample_dispute: DisputeProcessRecord) -> None:
        did = sample_dispute.dispute_id
        engine.start_evidence_gathering(did)
        engine.start_verifier_review(did)
        engine.mark_resolution_pending(did)
        engine.resolve_dispute(did, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="Not enough evidence")
        engine.file_appeal(did, appellant=sample_dispute.claimant, reason="Appeal reason")

        # Can still resolve after appeal
        r = engine.resolve_dispute(did, outcome=DisputeOutcome.CLAIMANT_WINS.value, reason="Appeal granted")
        assert r.state == DisputeProcessState.RESOLVED.value
        assert r.outcome == DisputeOutcome.CLAIMANT_WINS.value

    def test_verifier_witness_serialization(self) -> None:
        witness = VerifierWitness(
            dispute_id="d-1",
            verifier_id="v-1",
            verifier_name="test_verifier",
            result={"passed": True, "stdout": "OK"},
            testimony="Testimony text",
        )
        d = witness.to_dict()
        restored = VerifierWitness.from_dict(d)
        assert restored.witness_id == witness.witness_id
        assert restored.verifier_name == "test_verifier"
        assert restored.result["passed"] is True
        assert restored.testimony == "Testimony text"


# ---------------------------------------------------------------------------
# Helper: asdict for Evidence
# ---------------------------------------------------------------------------


def asdict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass instance to a dict."""
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: getattr(obj, f.name) for f in obj.__dataclass_fields__.values()}
    return dict(obj)
