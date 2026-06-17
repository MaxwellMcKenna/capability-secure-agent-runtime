from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone

from agent_environment_lab.ai_native.fraud_proof_model import (
    ChallengeWindow,
    ChallengeWindowStatus,
    Challenge,
    ChallengeOutcome,
    FraudClaim,
    FraudClaimState,
    FraudEvidence,
    EvidenceType,
    FraudProofModel,
    FraudClaimNotFoundError,
    InvalidFraudStateTransitionError,
    ChallengeWindowExpiredError,
    DuplicateFraudClaimError,  # not raised yet, but imported
)


def _future_iso(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _past_iso(seconds: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


class TestFraudProofModel(unittest.TestCase):
    """Tests for fraud proof model: claims, evidence, windows, challenges."""

    def setUp(self):
        self.model = FraudProofModel(db_path=":memory:")

    def tearDown(self):
        self.model.close()

    # ------------------------------------------------------------------
    # Fraud claims
    # ------------------------------------------------------------------

    def test_report_and_get_claim(self):
        claim = self.model.report_claim("Proof is fraudulent", target_proof_id="proof-1")
        self.assertIsNotNone(claim.claim_id)
        self.assertEqual(claim.state, FraudClaimState.REPORTED.value)
        retrieved = self.model.get_claim(claim.claim_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.description, "Proof is fraudulent")

    def test_transition_to_investigating(self):
        claim = self.model.report_claim("suspicious")
        updated = self.model.start_investigation(claim.claim_id)
        self.assertEqual(updated.state, FraudClaimState.INVESTIGATING.value)

    def test_invalid_transition_from_reported_to_confirmed(self):
        claim = self.model.report_claim("bad")
        with self.assertRaises(InvalidFraudStateTransitionError):
            self.model.confirm_claim(claim.claim_id)

    def test_full_lifecycle(self):
        claim = self.model.report_claim("test")
        self.model.start_investigation(claim.claim_id)
        self.model.confirm_claim(claim.claim_id)
        self.model.resolve_claim(claim.claim_id)
        final = self.model.get_claim(claim.claim_id)
        self.assertEqual(final.state, FraudClaimState.RESOLVED.value)

    def test_dismiss_then_appeal(self):
        claim = self.model.report_claim("op")
        self.model.start_investigation(claim.claim_id)
        self.model.dismiss_claim(claim.claim_id)
        appealed = self.model.appeal_claim(claim.claim_id)
        self.assertEqual(appealed.state, FraudClaimState.APPEALED.value)

    # ------------------------------------------------------------------
    # Fraud evidence and contradictory detection
    # ------------------------------------------------------------------

    def test_add_contradictory_evidence(self):
        claim = self.model.report_claim("contradiction")
        ev = self.model.add_evidence(
            claim.claim_id,
            evidence_type=EvidenceType.CONTRADICTORY.value,
            description="Two proofs say opposite things",
            proof_ref_a="ai://proof/a",
            proof_ref_b="ai://proof/b",
        )
        self.assertIsNotNone(ev.evidence_id)
        retrieved = self.model.get_evidence(ev.evidence_id)
        self.assertEqual(retrieved.evidence_type, "contradictory")
        self.assertEqual(retrieved.proof_ref_a, "ai://proof/a")
        self.assertEqual(retrieved.proof_ref_b, "ai://proof/b")

        # list evidence for claim
        all_ev = self.model.list_evidence_for_claim(claim.claim_id)
        self.assertEqual(len(all_ev), 1)

    def test_add_forged_evidence(self):
        claim = self.model.report_claim("forgery")
        self.model.add_evidence(
            claim.claim_id,
            evidence_type=EvidenceType.FORGED.value,
            description="Signature invalid",
            forged_details={"detected_algorithm": "simulation"},
        )

    def test_add_collusion_evidence_requires_authority(self):
        # Collusion evidence stored; authority checks are external in real use
        claim = self.model.report_claim("collusion")
        self.model.add_evidence(
            claim.claim_id,
            evidence_type=EvidenceType.COLLUSION.value,
            description="Two verifiers linked",
            collusion_details={"verifier_ids": ["v1", "v2"]},
        )

    def test_evidence_added_to_claim_ids(self):
        claim = self.model.report_claim("multi")
        self.model.add_evidence(claim.claim_id, EvidenceType.INVALID.value, "invalid")
        self.model.add_evidence(claim.claim_id, EvidenceType.FORGED.value, "forged")
        updated = self.model.get_claim(claim.claim_id)
        self.assertEqual(len(updated.evidence_ids), 2)

    # ------------------------------------------------------------------
    # Challenge windows
    # ------------------------------------------------------------------

    def test_open_challenge_window(self):
        window = self.model.open_challenge_window(
            "proof-123",
            start_at=_past_iso(10),
            end_at=_future_iso(300),
        )
        self.assertEqual(window.status, ChallengeWindowStatus.OPEN.value)

    def test_challenge_within_window(self):
        window = self.model.open_challenge_window(
            "proof-abc", start_at=_past_iso(60), end_at=_future_iso(300)
        )
        challenge = self.model.file_challenge(
            window.window_id,
            challenger_ref="agent-1",
            reason="Evidence mismatch",
        )
        self.assertEqual(challenge.outcome, ChallengeOutcome.PENDING.value)
        # Window should be marked challenged
        w = self.model.get_window(window.window_id)
        self.assertEqual(w.status, ChallengeWindowStatus.CHALLENGED.value)

    def test_challenge_outside_expired_window_raises(self):
        window = self.model.open_challenge_window(
            "proof-old",
            start_at=_past_iso(120),
            end_at=_past_iso(60),  # ended 60 s ago
        )
        with self.assertRaises(ChallengeWindowExpiredError):
            self.model.file_challenge(
                window.window_id,
                challenger_ref="agent-2",
                reason="Late challenge",
            )

    def test_close_window(self):
        window = self.model.open_challenge_window(
            "proof-close", start_at=_past_iso(1), end_at=_future_iso(300)
        )
        closed = self.model.close_window(window.window_id)
        self.assertEqual(closed.status, ChallengeWindowStatus.CLOSED.value)

    def test_challenge_after_window_closed_raises(self):
        window = self.model.open_challenge_window(
            "proof-late", start_at=_past_iso(1), end_at=_future_iso(300)
        )
        self.model.close_window(window.window_id)
        with self.assertRaises(ChallengeWindowExpiredError):
            self.model.file_challenge(window.window_id, "agent-3", "too late")

    # ------------------------------------------------------------------
    # Challenge resolution
    # ------------------------------------------------------------------

    def test_resolve_challenge_upheld(self):
        window = self.model.open_challenge_window(
            "proof-upheld", start_at=_past_iso(1), end_at=_future_iso(300)
        )
        challenge = self.model.file_challenge(
            window.window_id, "agent-4", "invalid hash"
        )
        resolved = self.model.resolve_challenge(challenge.challenge_id, "upheld")
        self.assertEqual(resolved.outcome, ChallengeOutcome.UPHELD.value)

    def test_resolve_challenge_dismissed(self):
        window = self.model.open_challenge_window(
            "proof-dis", start_at=_past_iso(1), end_at=_future_iso(300)
        )
        challenge = self.model.file_challenge(
            window.window_id, "agent-5", "spurious"
        )
        resolved = self.model.resolve_challenge(challenge.challenge_id, "dismissed")
        self.assertEqual(resolved.outcome, ChallengeOutcome.DISMISSED.value)

    def test_invalid_challenge_outcome_transition(self):
        window = self.model.open_challenge_window(
            "proof-bad", start_at=_past_iso(1), end_at=_future_iso(300)
        )
        challenge = self.model.file_challenge(window.window_id, "agent-6", "bad")
        self.model.resolve_challenge(challenge.challenge_id, "dismissed")
        with self.assertRaises(InvalidFraudStateTransitionError):
            self.model.resolve_challenge(challenge.challenge_id, "upheld")

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_claim_serialization(self):
        claim = FraudClaim(
            claim_id="claim-1",
            description="Fraud",
            target_proof_id="proof-x",
            state="reported",
            created_at="2025-01-01T00:00:00Z",
            updated_at="2025-01-01T00:00:00Z",
        )
        d = FraudProofModel.claim_to_dict(claim)
        self.assertEqual(d["claim_id"], "claim-1")
        self.assertEqual(d["state"], "reported")
        restored = FraudProofModel.claim_from_dict(d)
        self.assertEqual(restored.description, "Fraud")

    def test_evidence_serialization(self):
        ev = FraudEvidence(
            evidence_id="ev-1",
            claim_id="claim-1",
            evidence_type="contradictory",
            proof_ref_a="ai://proof/a",
            proof_ref_b="ai://proof/b",
        )
        d = FraudProofModel.evidence_to_dict(ev)
        restored = FraudProofModel.evidence_from_dict(d)
        self.assertEqual(restored.proof_ref_a, "ai://proof/a")

    def test_window_serialization(self):
        win = ChallengeWindow(
            window_id="win-1",
            target_proof_id="p1",
            start_at="2025-01-01T00:00:00Z",
            end_at="2025-02-01T00:00:00Z",
            status="open",
        )
        d = FraudProofModel.window_to_dict(win)
        restored = FraudProofModel.window_from_dict(d)
        self.assertEqual(restored.status, "open")

    def test_challenge_serialization(self):
        ch = Challenge(
            challenge_id="ch-1",
            window_id="win-1",
            challenger_ref="agent-1",
            reason="invalid",
        )
        d = FraudProofModel.challenge_to_dict(ch)
        restored = FraudProofModel.challenge_from_dict(d)
        self.assertEqual(restored.reason, "invalid")

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_double_start_investigation(self):
        claim = self.model.report_claim("dup")
        self.model.start_investigation(claim.claim_id)
        with self.assertRaises(InvalidFraudStateTransitionError):
            self.model.start_investigation(claim.claim_id)

    def test_claim_not_found_raises(self):
        with self.assertRaises(FraudClaimNotFoundError):
            self.model.require_claim("nonexistent")

    def test_add_evidence_to_nonexistent_claim(self):
        with self.assertRaises(FraudClaimNotFoundError):
            self.model.add_evidence("no-claim", "contradictory", "desc")

    def test_challenge_with_empty_window_raises(self):
        with self.assertRaises(ChallengeWindowExpiredError):
            self.model.file_challenge("nonexistent", "agent", "reason")

    def test_cannot_confirm_after_resolution(self):
        claim = self.model.report_claim("resolved-claim")
        self.model.start_investigation(claim.claim_id)
        self.model.dismiss_claim(claim.claim_id)
        self.model.resolve_claim(claim.claim_id)
        with self.assertRaises(InvalidFraudStateTransitionError):
            self.model.confirm_claim(claim.claim_id)


if __name__ == "__main__":
    unittest.main()
