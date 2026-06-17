"""Tests for private deployment stickiness model."""

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.private_deployment_stickiness_model import (
    StickinessInputs,
    StickinessResult,
    PrivateDeploymentStickinessModel,
    AuthorityDeniedError,
)


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def model(wallet: CapabilityWallet, ledger: CausalLedger) -> PrivateDeploymentStickinessModel:
    return PrivateDeploymentStickinessModel(wallet=wallet, ledger=ledger)


@pytest.fixture
def valid_grant(wallet: CapabilityWallet) -> str:
    """Issue a grant that allows stickiness:compute on a test deployment."""
    grant = wallet.issue_for_intent(
        intent_id="test-deployment",
        subject="tester",
        allowed_actions=["stickiness:compute"],
        ttl_seconds=3600,
    )
    return grant.grant_id


@pytest.fixture
def no_stickiness_grant(wallet: CapabilityWallet) -> str:
    """Issue a grant that does NOT allow stickiness:compute."""
    grant = wallet.issue_for_intent(
        intent_id="test-deployment",
        subject="tester",
        allowed_actions=["some:other_action"],
        ttl_seconds=3600,
    )
    return grant.grant_id


@pytest.fixture
def sample_inputs() -> StickinessInputs:
    """A moderate deployment that should produce a non-zero stickiness."""
    return StickinessInputs(
        local_state_size=200,
        policy_count=25,
        reputation_score=0.65,
        work_pack_count=80,
        compliance_evidence_count=50,
        private_mesh_history_count=300,
    )


# ---------------------------------------------------------------------------
# Success
# ---------------------------------------------------------------------------


def test_compute_with_valid_grant(
    model: PrivateDeploymentStickinessModel,
    valid_grant: str,
    sample_inputs: StickinessInputs,
) -> None:
    result = model.compute_stickiness("dep-1", valid_grant, sample_inputs)
    assert 0.0 < result.stickiness_score <= 1.0
    assert "local_state" in result.breakdown
    assert result.deployment_id == "dep-1"


def test_result_dictionaries_roundtrip() -> None:
    original = StickinessResult(
        deployment_id="dep-x",
        stickiness_score=0.75,
        breakdown={"a": 0.3, "b": 0.45},
        computed_at="2025-01-01T00:00:00Z",
        metadata={"source": "test"},
    )
    d = original.to_dict()
    restored = StickinessResult.from_dict(d)
    assert restored.deployment_id == original.deployment_id
    assert restored.stickiness_score == original.stickiness_score
    assert restored.breakdown == original.breakdown
    assert restored.computed_at == original.computed_at
    assert restored.metadata == original.metadata


def test_deterministic_repeat(
    model: PrivateDeploymentStickinessModel,
    valid_grant: str,
    sample_inputs: StickinessInputs,
) -> None:
    r1 = model.compute_stickiness("dep-d", valid_grant, sample_inputs)
    r2 = model.compute_stickiness("dep-d", valid_grant, sample_inputs)
    assert r1.stickiness_score == r2.stickiness_score
    assert r1.breakdown == r2.breakdown


def test_score_in_range_for_extreme_inputs(
    model: PrivateDeploymentStickinessModel,
    valid_grant: str,
) -> None:
    # All zeros -> should be 0.0
    zero_inputs = StickinessInputs(
        local_state_size=0,
        policy_count=0,
        reputation_score=0.0,
        work_pack_count=0,
        compliance_evidence_count=0,
        private_mesh_history_count=0,
    )
    result = model.compute_stickiness("zero-deployment", valid_grant, zero_inputs)
    assert result.stickiness_score == 0.0

    # Maximal inputs -> should be 1.0 (with default weights)
    max_inputs = StickinessInputs(
        local_state_size=10_000,
        policy_count=10_000,
        reputation_score=1.0,
        work_pack_count=10_000,
        compliance_evidence_count=10_000,
        private_mesh_history_count=10_000,
    )
    result = model.compute_stickiness("max-deployment", valid_grant, max_inputs)
    assert result.stickiness_score == 1.0


# ---------------------------------------------------------------------------
# Denial / failure
# ---------------------------------------------------------------------------


def test_missing_grant_raises(
    model: PrivateDeploymentStickinessModel,
    sample_inputs: StickinessInputs,
) -> None:
    with pytest.raises(AuthorityDeniedError, match="not found"):
        model.compute_stickiness("dep-2", "nonexistent-grant", sample_inputs)


def test_wrong_action_grant_denied(
    model: PrivateDeploymentStickinessModel,
    no_stickiness_grant: str,
    sample_inputs: StickinessInputs,
) -> None:
    with pytest.raises(AuthorityDeniedError, match="denied"):
        model.compute_stickiness("dep-3", no_stickiness_grant, sample_inputs)


def test_invalid_weights_rejected(
    model: PrivateDeploymentStickinessModel,
    valid_grant: str,
    sample_inputs: StickinessInputs,
) -> None:
    # Negative weight
    with pytest.raises(ValueError, match="negative"):
        model.compute_stickiness("dep-4", valid_grant, sample_inputs, weights={"local_state": -0.1})

    # Sum > 1.0
    with pytest.raises(ValueError, match="exceeds"):
        model.compute_stickiness("dep-5", valid_grant, sample_inputs, weights={"local_state": 0.6, "policies": 0.5})


def test_negative_input_value_raises() -> None:
    with pytest.raises(ValueError, match=">= 0"):
        StickinessInputs(
            local_state_size=-1,
            policy_count=0,
            reputation_score=0.0,
            work_pack_count=0,
            compliance_evidence_count=0,
            private_mesh_history_count=0,
        )


# ---------------------------------------------------------------------------
# Edge case: serialization after ledger event
# ---------------------------------------------------------------------------


def test_ledger_records_computation(
    model: PrivateDeploymentStickinessModel,
    valid_grant: str,
    sample_inputs: StickinessInputs,
    ledger: CausalLedger,
) -> None:
    model.compute_stickiness("dep-ledger", valid_grant, sample_inputs)
    events = list(ledger.replay())
    stickiness_events = [e for e in events if e.event_type == "stickiness.computed"]
    assert len(stickiness_events) == 1
    assert stickiness_events[0].object_ref == "ai://deployment/dep-ledger"
    assert stickiness_events[0].passed is True
