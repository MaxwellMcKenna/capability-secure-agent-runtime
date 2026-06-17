"""Tests for the dispute module."""

import pytest
from src.agent_environment_lab.ai_native.dispute import (
    DisputeCase,
    DisputeResolution,
    DisputeOutcome,
    DisputeResolver,
)


class TestDisputeLifecycle:
    """Test the full lifecycle of a dispute case."""

    def test_open_case(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-001",
            claimant="alice",
            respondent="bob",
            claim="bob owes alice 10 credits",
            evidence=["contract.pdf"],
        )
        assert case.ref == "ref-001"
        assert case.claimant == "alice"
        assert case.respondent == "bob"
        assert case.claim == "bob owes alice 10 credits"
        assert case.evidence == ["contract.pdf"]
        assert not case.resolved
        assert case.case_id is not None

    def test_add_evidence(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-002",
            claimant="alice",
            respondent="bob",
            claim="dispute over payment",
        )
        resolver.add_evidence(case.case_id, "email_thread.txt")
        updated = resolver.get_case(case.case_id)
        assert updated is not None
        assert "email_thread.txt" in updated.evidence

    def test_resolve_case(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-003",
            claimant="alice",
            respondent="bob",
            claim="breach of contract",
        )
        resolution = resolver.resolve(
            case.case_id,
            outcome=DisputeOutcome.CLAIMANT_WINS.value,
            reason="evidence supports claimant",
            release_to="alice",
        )
        assert resolution.case_id == case.case_id
        assert resolution.outcome == "claimant_wins"
        assert resolution.release_to == "alice"
        updated = resolver.get_case(case.case_id)
        assert updated is not None
        assert updated.resolved

    def test_resolve_twice_raises(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-004",
            claimant="alice",
            respondent="bob",
            claim="test",
        )
        resolver.resolve(case.case_id, outcome=DisputeOutcome.SPLIT.value, reason="split")
        with pytest.raises(ValueError, match="already resolved"):
            resolver.resolve(case.case_id, outcome=DisputeOutcome.UNRESOLVED.value, reason="again")

    def test_evidence_persistence(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-005",
            claimant="alice",
            respondent="bob",
            claim="test persistence",
        )
        resolver.add_evidence(case.case_id, "doc1")
        resolver.add_evidence(case.case_id, "doc2")
        updated = resolver.get_case(case.case_id)
        assert updated is not None
        assert len(updated.evidence) == 2
        assert "doc1" in updated.evidence
        assert "doc2" in updated.evidence

    def test_get_resolution(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-006",
            claimant="alice",
            respondent="bob",
            claim="test resolution retrieval",
        )
        resolver.resolve(case.case_id, outcome=DisputeOutcome.RESPONDENT_WINS.value, reason="no evidence")
        resolution = resolver.get_resolution(case.case_id)
        assert resolution is not None
        assert resolution.outcome == "respondent_wins"
        assert resolution.reason == "no evidence"

    def test_get_nonexistent_case(self):
        resolver = DisputeResolver()
        case = resolver.get_case("nonexistent")
        assert case is None

    def test_get_nonexistent_resolution(self):
        resolver = DisputeResolver()
        resolution = resolver.get_resolution("nonexistent")
        assert resolution is None

    def test_add_evidence_to_nonexistent_case(self):
        resolver = DisputeResolver()
        with pytest.raises(ValueError, match="not found"):
            resolver.add_evidence("nonexistent", "evidence")

    def test_add_evidence_to_resolved_case(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-007",
            claimant="alice",
            respondent="bob",
            claim="test",
        )
        resolver.resolve(case.case_id, outcome=DisputeOutcome.UNRESOLVED.value, reason="inconclusive")
        with pytest.raises(ValueError, match="already resolved"):
            resolver.add_evidence(case.case_id, "new_evidence")

    def test_invalid_outcome(self):
        resolver = DisputeResolver()
        case = resolver.open_case(
            ref="ref-008",
            claimant="alice",
            respondent="bob",
            claim="test",
        )
        with pytest.raises(ValueError, match="Invalid outcome"):
            resolver.resolve(case.case_id, outcome="invalid_outcome", reason="test")
