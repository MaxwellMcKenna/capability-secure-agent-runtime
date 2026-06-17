"""
Tests validating Ralph review assertions for wave 40 Old‑World Dissolution Adapters.

Covers:
- Acceptance suite passes (full adapter integration).
- AffordanceRiskClassifier correctly scores risky operations (gravity preservation).
- Adapter operations fail closed when authority/policy/proof inputs are missing.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent_environment_lab.ai_native.old_world_dissolution_acceptance_suite import (
    OldWorldDissolutionAcceptanceSuite,
    AcceptanceScenario,
)
from agent_environment_lab.ai_native.adapter_risk_classifier import (
    AffordanceRiskClassifier,
    OldworldAffordance,
    InvalidStateTransitionError,
    ProofRejectedError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
from agent_environment_lab.ai_native.old_world_evidence_capture import OldWorldEvidenceCapture
from agent_environment_lab.ai_native.credential_minimization_layer import CredentialMinimizer


# ----------------------------------------------------------------------
# 1. Full acceptance suite must pass
# ----------------------------------------------------------------------

def test_acceptance_suite_all_pass():
    """Ralph review guarantees that the acceptance suite passes in a clean environment."""
    with tempfile.TemporaryDirectory() as tmpdir:
        suite = OldWorldDissolutionAcceptanceSuite(work_dir=tmpdir)
        try:
            scenarios = suite.run_all()
            failures = [s for s in scenarios if not s.passed]
            if failures:
                msg = "Acceptance suite failures:\n" + "\n".join(
                    f"{f.name}: {f.error}" for f in failures
                )
                pytest.fail(msg)
            # Ensure all expected scenarios are present
            expected_names = {
                "affordance_extraction",
                "file_projection",
                "api_gateway",
                "browser_quarantine",
                "workflow_decomposition",
                "credential_minimisation",
                "evidence_capture",
                "risk_classification",
            }
            actual_names = {s.name for s in scenarios}
            assert expected_names == actual_names, f"Missing scenarios: {expected_names - actual_names}"
        finally:
            suite.shutdown()


# ----------------------------------------------------------------------
# 2. Risk classifier must score high‑gravity operations correctly
# ----------------------------------------------------------------------

def test_risk_classifier_high_gravity_scores_high():
    """An affordance with high authority, irreversible, critical privacy, etc.
    must result in an overall risk > 0.8."""
    classifier = AffordanceRiskClassifier()
    affordance = OldworldAffordance(
        affordance_id="high-gravity-op",
        kind="command",
        description="Delete production database",
        authority_level="critical",
        reversible=False,
        privacy_sensitivity="critical",
        cost_model={"estimated_cost": 5000},
        nondeterminism="highly_variable",
        proof_difficulty="hard",
    )
    profile = classifier.classify(affordance)
    assert profile.overall_risk >= 0.8, (
        f"Expected overall_risk >= 0.8 for high‑gravity operation, got {profile.overall_risk}"
    )
    assert profile.risk_level == "critical"


def test_risk_classifier_low_gravity_scores_low():
    """A safe, reversible operation should score below 0.4."""
    classifier = AffordanceRiskClassifier()
    affordance = OldworldAffordance(
        affordance_id="low-gravity-op",
        kind="filesystem",
        description="Read a log file",
        authority_level="low",
        reversible=True,
        privacy_sensitivity="low",
        cost_model={"estimated_cost": 0.1},
        nondeterminism="deterministic",
        proof_difficulty="easy",
    )
    profile = classifier.classify(affordance)
    assert profile.overall_risk < 0.4, (
        f"Expected overall_risk < 0.4 for low‑gravity operation, got {profile.overall_risk}"
    )
    assert profile.risk_level in ("low", "medium")  # medium possible because privacy=low gives 0.25, etc.


# ----------------------------------------------------------------------
# 3. Adapters fail closed without required capabilities/proofs
# ----------------------------------------------------------------------

def test_evidence_capture_fails_without_filesystem_read_grant():
    """File hash capture must fail when the wallet grant does not allow filesystem:read."""
    with tempfile.TemporaryDirectory() as tmpdir:
        wallet = CapabilityWallet(os.path.join(tmpdir, "wallet.db"))
        ledger = CausalLedger(db_path=os.path.join(tmpdir, "ledger.db"))
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
        capturer = OldWorldEvidenceCapture(gateway=gateway)

        # Grant with no capabilities
        grant = wallet.issue_for_intent(
            intent_id="test-intent",
            subject="tester",
            allowed_actions=[],  # no filesystem:read
        )

        # Create a dummy file to attempt reading
        test_file = Path(tmpdir) / "target.txt"
        test_file.write_text("secret")

        proof = capturer.capture_file_hash(
            path=str(test_file),
            grant_id=grant.grant_id,
            intent_id="test-intent",
            actor_id="tester",
        )
        # Since the grant cannot authorise filesystem:read, the operation should fail
        # and the proof state must be "failed"
        assert proof.state == "failed", f"Expected proof to be in failed state, got {proof.state}"


def test_credential_minimisation_fails_revoke_when_already_revoked():
    """Revoking an already revoked credential binding must raise ValueError."""
    with tempfile.TemporaryDirectory() as tmpdir:
        wallet = CapabilityWallet(os.path.join(tmpdir, "wallet.db"))
        ledger = CausalLedger(db_path=os.path.join(tmpdir, "ledger.db"))
        minimizer = CredentialMinimizer(wallet=wallet, ledger=ledger)

        bound = minimizer.bind(
            intent_id="test-intent",
            credential_type="token",
            credential_identifier="revoke-twice",
            allowed_actions=["api:call"],
            ttl_seconds=60,
        )
        minimizer.revoke_binding(bound.grant_id)

        with pytest.raises(ValueError, match="not active"):
            minimizer.revoke_binding(bound.grant_id)


def test_risk_classifier_rejects_approval_with_failing_verifier():
    """Approval must be denied when the verifier rejects the proof."""
    def always_fail(_profile, _proof):
        return False

    classifier = AffordanceRiskClassifier(verifier=always_fail)
    affordance = OldworldAffordance(
        affordance_id="reject-me",
        kind="git",
        description="push --force",
        authority_level="high",
        reversible=False,
        privacy_sensitivity="medium",
        cost_model={},
    )
    profile = classifier.classify(affordance)
    with pytest.raises(ProofRejectedError):
        classifier.approve(profile.classification_id, proof={"should": "fail"})


def test_risk_classifier_rejects_approval_when_already_approved():
    """Double approval must raise InvalidStateTransitionError."""
    classifier = AffordanceRiskClassifier()
    affordance = OldworldAffordance(
        affordance_id="double-approve",
        kind="device",
        description="read clock",
        authority_level="low",
        reversible=True,
        privacy_sensitivity="none",
    )
    profile = classifier.classify(affordance)
    # First approval succeeds (no verifier)
    classifier.approve(profile.classification_id, proof={})
    with pytest.raises(InvalidStateTransitionError):
        classifier.approve(profile.classification_id, proof={})


# ----------------------------------------------------------------------
# 4. Serialisation round‑trip for acceptance scenarios
# ----------------------------------------------------------------------

def test_acceptance_scenario_serialisation():
    """AcceptanceScenario can be serialised to/from dict/JSON."""
    original = AcceptanceScenario(
        name="s1",
        passed=True,
        details={"key": [1, 2, 3]},
    )
    d = original.to_dict()
    restored = AcceptanceScenario.from_dict(d)
    assert restored == original  # correct because dataclass equality works

    json_str = json.dumps(d, sort_keys=True)
    d2 = json.loads(json_str)
    restored2 = AcceptanceScenario.from_dict(d2)
    assert restored2 == original


# ----------------------------------------------------------------------
# 5. Edge case: risk classifier clamps extreme values
# ----------------------------------------------------------------------

def test_risk_profile_clamps_values_between_zero_and_one():
    """AffordanceRiskProfile must clamp all risk values to [0, 1]."""
    from agent_environment_lab.ai_native.adapter_risk_classifier import AffordanceRiskProfile

    profile = AffordanceRiskProfile(
        classification_id="clamp-test",
        affordance_id="any",
        authority_risk=999,
        reversibility_risk=-0.5,
        privacy_risk=1.5,
        cost_risk=None,   # should be 0.0 after constructor? cost_risk is float, so default 0.0
        nondeterminism_risk=2,
        proof_risk=-1,
        overall_risk=1.5,
    )
    # The constructor uses max(0.0, min(1.0, value)) for each numeric attr.
    assert profile.authority_risk == 1.0
    assert profile.reversibility_risk == 0.0
    assert profile.privacy_risk == 1.0
    assert profile.cost_risk == 0.0
    assert profile.nondeterminism_risk == 1.0
    assert profile.proof_risk == 0.0
    assert profile.overall_risk == 1.0


# ----------------------------------------------------------------------
# Run with pytest
# ----------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__])
