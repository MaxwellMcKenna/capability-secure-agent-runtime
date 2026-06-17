"""Tests for policy_safe_candidate_synthesis module."""

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.constraint_field import ConstraintContext
from agent_environment_lab.ai_native.policy_safe_candidate_synthesis import (
    CandidateChangeCategory,
    CandidatePayload,
    CandidateSynthesisError,
    CandidateSynthesisState,
    GovernanceDeniedError,
    InvalidCandidateStateError,
    PolicyCheckFailedError,
    PolicySafeCandidate,
    PolicySafeCandidateSynthesizer,
    SynthesisAuthorization,
    VerifierCheckFailedError,
    create_instrument_candidate,
    create_memory_candidate,
    create_policy_candidate,
)
from agent_environment_lab.ai_native.self_improvement_governance import (
    ApprovalRequirement,
    ChangeType,
    RiskLevel,
    SelfImprovementGovernance,
)
from agent_environment_lab.ai_native.verifier_mesh import (
    VerifierMesh,
    VerifierRun,
    VerifierSpec,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def governance():
    """An in-memory governance instance with permissive defaults for testing."""
    gov = SelfImprovementGovernance(db_path=":memory:")
    gov.set_policy(
        change_type=ChangeType.INSTRUMENT_PROMOTION.value,
        risk_level=RiskLevel.LOW.value,
        approval_requirement=ApprovalRequirement.NONE.value,
    )
    gov.set_policy(
        change_type=ChangeType.POLICY_CHANGE.value,
        risk_level=RiskLevel.LOW.value,
        approval_requirement=ApprovalRequirement.NONE.value,
    )
    gov.set_policy(
        change_type=ChangeType.MEMORY_WRITE.value,
        risk_level=RiskLevel.LOW.value,
        approval_requirement=ApprovalRequirement.NONE.value,
    )
    return gov


@pytest.fixture
def ledger():
    """An in-memory causal ledger."""
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def verifier_mesh():
    """A verifier mesh with a pass-through verifier registered."""
    mesh = VerifierMesh(db_path=":memory:")
    spec = VerifierSpec(
        verifier_id="pass-verifier",
        verifier_type="command",
        command=["echo", "pass"],
        timeout=5,
    )
    mesh.register(spec)
    return mesh


@pytest.fixture
def auth():
    """A standard synthesis authorization."""
    return SynthesisAuthorization(
        authority_ref="ai://principal/test-principal",
        proof_ref="ai://proof/test-proof",
        capability_ref="ai://capability/test-cap",
    )


@pytest.fixture
def instrument_payload():
    """A standard instrument candidate payload."""
    return create_instrument_candidate(
        name="Test Instrument",
        description="A test instrument for policy-safe synthesis",
        manifest={
            "instrument_id": "test-instrument-1",
            "name": "Test Instrument",
            "version": "0.1.0",
            "description": "Test",
        },
        target_id="ai://instrument/test-instrument-1",
    )


@pytest.fixture
def synthesizer(governance, ledger, verifier_mesh):
    """A PolicySafeCandidateSynthesizer wired to the fixtures."""
    return PolicySafeCandidateSynthesizer(
        governance=governance,
        verifier_mesh=verifier_mesh,
        ledger=ledger,
    )


# ---------------------------------------------------------------------------
# CandidatePayload
# ---------------------------------------------------------------------------


class TestCandidatePayload:
    def test_valid_instrument_payload(self):
        payload = CandidatePayload(
            change_category=CandidateChangeCategory.INSTRUMENT.value,
            change_type="instrument_promotion",
            name="Test",
            description="A test payload",
        )
        assert payload.change_category == "instrument"
        assert payload.name == "Test"

    def test_invalid_category_raises(self):
        with pytest.raises(ValueError, match="Invalid change_category"):
            CandidatePayload(
                change_category="invalid_category",
                change_type="test",
                name="Test",
                description="Test",
            )

    def test_missing_name_raises(self):
        with pytest.raises(ValueError, match="name is required"):
            CandidatePayload(
                change_category=CandidateChangeCategory.INSTRUMENT.value,
                change_type="test",
                name="",
                description="Test",
            )

    def test_missing_description_raises(self):
        with pytest.raises(ValueError, match="description is required"):
            CandidatePayload(
                change_category=CandidateChangeCategory.INSTRUMENT.value,
                change_type="test",
                name="Test",
                description="",
            )


# ---------------------------------------------------------------------------
# SynthesisAuthorization
# ---------------------------------------------------------------------------


class TestSynthesisAuthorization:
    def test_valid_authorization(self):
        auth = SynthesisAuthorization(authority_ref="ai://principal/test")
        assert auth.authority_ref == "ai://principal/test"

    def test_missing_authority_ref_raises(self):
        with pytest.raises(ValueError, match="authority_ref is required"):
            SynthesisAuthorization(authority_ref="")

    def test_invalid_proof_ref_raises(self):
        with pytest.raises(ValueError, match="proof_ref is not a valid"):
            SynthesisAuthorization(
                authority_ref="ai://principal/test",
                proof_ref="not-a-valid-ref",
            )

    def test_invalid_capability_ref_raises(self):
        with pytest.raises(ValueError, match="capability_ref is not a valid"):
            SynthesisAuthorization(
                authority_ref="ai://principal/test",
                capability_ref="bad-ref",
            )

    def test_invalid_verifier_attestation_ref_raises(self):
        with pytest.raises(
            ValueError, match="verifier_attestation_ref is not a valid"
        ):
            SynthesisAuthorization(
                authority_ref="ai://principal/test",
                verifier_attestation_ref="invalid",
            )


# ---------------------------------------------------------------------------
# PolicySafeCandidate
# ---------------------------------------------------------------------------


class TestPolicySafeCandidate:
    def test_initial_state_is_draft(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="test-1", payload=instrument_payload
        )
        assert candidate.state == CandidateSynthesisState.DRAFT

    def test_valid_transition_draft_to_governance_check(
        self, instrument_payload
    ):
        candidate = PolicySafeCandidate(
            candidate_id="test-1", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)
        assert candidate.state == CandidateSynthesisState.GOVERNANCE_CHECK

    def test_invalid_transition_raises(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="test-1", payload=instrument_payload
        )
        with pytest.raises(InvalidCandidateStateError, match="Cannot transition"):
            candidate.transition_to(CandidateSynthesisState.APPROVED)

    def test_terminal_state_cannot_transition(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="test-1", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.REJECTED)
        with pytest.raises(InvalidCandidateStateError, match="Cannot transition"):
            candidate.transition_to(CandidateSynthesisState.APPROVED)

    def test_quarantine_sets_quarantined_at(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="test-1", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)
        candidate.transition_to(CandidateSynthesisState.APPROVED)
        candidate.transition_to(CandidateSynthesisState.QUARANTINED)
        assert candidate.quarantined_at is not None
        assert candidate.state == CandidateSynthesisState.QUARANTINED

    def test_serialization_roundtrip(self, instrument_payload, auth):
        candidate = PolicySafeCandidate(
            candidate_id="test-1",
            payload=instrument_payload,
            authorization=auth,
        )
        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)

        data = candidate.to_dict()
        restored = PolicySafeCandidate.from_dict(data)

        assert restored.candidate_id == candidate.candidate_id
        assert restored.state == candidate.state
        assert restored.payload.name == candidate.payload.name
        assert restored.payload.change_category == candidate.payload.change_category
        assert restored.authorization.authority_ref == auth.authority_ref

    def test_serialization_with_none_fields(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="minimal", payload=instrument_payload
        )
        data = candidate.to_dict()
        restored = PolicySafeCandidate.from_dict(data)
        assert restored.governance_decision is None
        assert restored.verifier_runs == []
        assert restored.constraint_decisions == []
        assert restored.authorization is None


# ---------------------------------------------------------------------------
# Synthesizer – success paths
# ---------------------------------------------------------------------------


class TestSynthesizerSuccess:
    def test_synthesis_no_verifiers(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED
        assert candidate.governance_decision is not None
        assert candidate.governance_decision.allowed is True
        assert candidate.quarantined_at is not None

    def test_synthesis_with_verifiers(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = synthesizer.synthesize(
            payload=instrument_payload,
            authorization=auth,
            verifier_ids=["pass-verifier"],
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED
        assert len(candidate.verifier_runs) == 1
        assert candidate.verifier_runs[0].passed is True

    def test_synthesis_with_constraints(
        self, synthesizer, instrument_payload, auth
    ):
        context = ConstraintContext(
            cost=5.0,
            risk_score=0.3,
            capabilities={"read", "write"},
            metadata={
                "max_cost": 10.0,
                "max_risk": 1.0,
                "required_capabilities": ["read"],
            },
        )
        candidate = synthesizer.synthesize(
            payload=instrument_payload,
            authorization=auth,
            constraint_context=context,
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED
        assert len(candidate.constraint_decisions) > 0

    def test_ledger_integration(
        self, governance, verifier_mesh, instrument_payload, auth
    ):
        """Synthesis succeeds without error when a ledger is configured."""
        ledger = CausalLedger(db_path=":memory:")
        synth = PolicySafeCandidateSynthesizer(
            governance=governance,
            verifier_mesh=verifier_mesh,
            ledger=ledger,
        )
        candidate = synth.synthesize(
            payload=instrument_payload, authorization=auth
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED

    def test_empty_verifier_list_skipped(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = synthesizer.synthesize(
            payload=instrument_payload,
            authorization=auth,
            verifier_ids=[],
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED
        assert len(candidate.verifier_runs) == 0


# ---------------------------------------------------------------------------
# Synthesizer – denial / failure paths
# ---------------------------------------------------------------------------


class TestSynthesizerDenial:
    def test_governance_denial(
        self, governance, verifier_mesh, ledger, instrument_payload, auth
    ):
        governance.set_policy(
            change_type=ChangeType.INSTRUMENT_PROMOTION.value,
            risk_level=RiskLevel.CRITICAL.value,
            approval_requirement=ApprovalRequirement.HUMAN_APPROVAL.value,
        )
        synth = PolicySafeCandidateSynthesizer(
            governance=governance,
            verifier_mesh=verifier_mesh,
            ledger=ledger,
        )
        with pytest.raises(
            GovernanceDeniedError, match="requires explicit human approval"
        ):
            synth.synthesize(
                payload=instrument_payload, authorization=auth
            )

    def test_verifier_failure(
        self, governance, ledger, instrument_payload, auth
    ):
        mesh = VerifierMesh(db_path=":memory:")
        spec = VerifierSpec(
            verifier_id="fail-verifier",
            verifier_type="command",
            command=["false"],
            timeout=5,
        )
        mesh.register(spec)

        synth = PolicySafeCandidateSynthesizer(
            governance=governance, verifier_mesh=mesh, ledger=ledger
        )
        with pytest.raises(
            VerifierCheckFailedError, match="fail-verifier"
        ):
            synth.synthesize(
                payload=instrument_payload,
                authorization=auth,
                verifier_ids=["fail-verifier"],
            )

    def test_constraint_cost_failure(
        self, synthesizer, instrument_payload, auth
    ):
        context = ConstraintContext(
            cost=100.0,
            risk_score=0.3,
            capabilities=set(),
            metadata={"max_cost": 10.0},
        )
        with pytest.raises(PolicyCheckFailedError, match="max_cost"):
            synthesizer.synthesize(
                payload=instrument_payload,
                authorization=auth,
                constraint_context=context,
            )

    def test_constraint_risk_failure(
        self, synthesizer, instrument_payload, auth
    ):
        context = ConstraintContext(
            cost=0.0,
            risk_score=2.0,
            capabilities=set(),
            metadata={"max_risk": 1.0},
        )
        with pytest.raises(PolicyCheckFailedError, match="deny_risk_above"):
            synthesizer.synthesize(
                payload=instrument_payload,
                authorization=auth,
                constraint_context=context,
            )

    def test_constraint_capability_failure(
        self, synthesizer, instrument_payload, auth
    ):
        context = ConstraintContext(
            cost=5.0,
            risk_score=0.3,
            capabilities={"read"},
            metadata={
                "max_cost": 10.0,
                "max_risk": 1.0,
                "required_capabilities": ["read", "write"],
            },
        )
        with pytest.raises(
            PolicyCheckFailedError, match="require_capability"
        ):
            synthesizer.synthesize(
                payload=instrument_payload,
                authorization=auth,
                constraint_context=context,
            )

    def test_no_verifier_mesh_raises(
        self, governance, ledger, instrument_payload, auth
    ):
        synth = PolicySafeCandidateSynthesizer(
            governance=governance, verifier_mesh=None, ledger=ledger
        )
        with pytest.raises(
            CandidateSynthesisError, match="no VerifierMesh"
        ):
            synth.synthesize(
                payload=instrument_payload,
                authorization=auth,
                verifier_ids=["some-verifier"],
            )


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------


class TestPromotion:
    def test_promote_quarantined(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED

        promoted = synthesizer.promote(candidate.candidate_id, auth)
        assert promoted.state == CandidateSynthesisState.PROMOTED

    def test_cannot_promote_draft(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = PolicySafeCandidate(
            candidate_id="draft-candidate",
            payload=instrument_payload,
            authorization=auth,
        )
        synthesizer._candidates[candidate.candidate_id] = candidate

        with pytest.raises(
            InvalidCandidateStateError, match="not 'quarantined'"
        ):
            synthesizer.promote(candidate.candidate_id, auth)

    def test_cannot_promote_rejected(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = PolicySafeCandidate(
            candidate_id="rejected-candidate",
            payload=instrument_payload,
            state=CandidateSynthesisState.REJECTED,
            authorization=auth,
        )
        synthesizer._candidates[candidate.candidate_id] = candidate

        with pytest.raises(
            InvalidCandidateStateError, match="not 'quarantined'"
        ):
            synthesizer.promote(candidate.candidate_id, auth)

    def test_promote_requires_authorization(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        with pytest.raises(ValueError, match="authority_ref is required"):
            synthesizer.promote(
                candidate.candidate_id,
                SynthesisAuthorization(authority_ref=""),
            )

    def test_promote_nonexistent_raises(self, synthesizer, auth):
        with pytest.raises(KeyError, match="not found"):
            synthesizer.promote("nonexistent", auth)


# ---------------------------------------------------------------------------
# Candidate management
# ---------------------------------------------------------------------------


class TestCandidateManagement:
    def test_list_all(self, synthesizer, instrument_payload, auth):
        synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        assert len(synthesizer.list_all()) == 1

    def test_list_quarantined(
        self, synthesizer, instrument_payload, auth
    ):
        synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        quarantined = synthesizer.list_quarantined()
        assert len(quarantined) == 1

    def test_count_by_state(
        self, synthesizer, instrument_payload, auth
    ):
        synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        count = synthesizer.count_by_state(
            CandidateSynthesisState.QUARANTINED
        )
        assert count == 1

    def test_reject_candidate(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = PolicySafeCandidate(
            candidate_id="to-reject",
            payload=instrument_payload,
            authorization=auth,
        )
        synthesizer._candidates[candidate.candidate_id] = candidate

        rejected = synthesizer.reject(candidate.candidate_id, "Not needed")
        assert rejected.state == CandidateSynthesisState.REJECTED
        assert rejected.error_message == "Not needed"

    def test_cannot_reject_terminal(
        self, synthesizer, instrument_payload, auth
    ):
        candidate = synthesizer.synthesize(
            payload=instrument_payload, authorization=auth
        )
        promoted = synthesizer.promote(candidate.candidate_id, auth)
        with pytest.raises(
            InvalidCandidateStateError, match="terminal state"
        ):
            synthesizer.reject(promoted.candidate_id, "Too late")

    def test_get_nonexistent_raises(self, synthesizer):
        with pytest.raises(KeyError, match="not found"):
            synthesizer.get("nonexistent-id")


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------


class TestConvenienceFactories:
    def test_create_instrument_candidate(self):
        payload = create_instrument_candidate(
            name="TestInstrument",
            description="Test description",
            manifest={"key": "value"},
            target_id="ai://instrument/test",
        )
        assert payload.change_category == CandidateChangeCategory.INSTRUMENT.value
        assert payload.name == "TestInstrument"
        assert payload.manifest == {"key": "value"}
        assert payload.target_id == "ai://instrument/test"

    def test_create_policy_candidate(self):
        payload = create_policy_candidate(
            name="TestPolicy",
            description="A policy change",
            policy_definition={"rule": "deny_all"},
        )
        assert payload.change_category == CandidateChangeCategory.POLICY.value
        assert payload.policy_definition == {"rule": "deny_all"}

    def test_create_memory_candidate(self):
        payload = create_memory_candidate(
            name="TestMemory",
            description="A memory write",
            proposed_changes={"content": "new data"},
        )
        assert payload.change_category == CandidateChangeCategory.MEMORY.value
        assert payload.proposed_changes == {"content": "new data"}


# ---------------------------------------------------------------------------
# Edge cases and full-pipeline
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_policy_candidate_synthesis(self, synthesizer, auth):
        payload = create_policy_candidate(
            name="Policy Update",
            description="Update governance policy",
            policy_definition={
                "target": "governance_policies",
                "action": "update",
            },
        )
        candidate = synthesizer.synthesize(
            payload=payload, authorization=auth
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED
        assert candidate.payload.change_category == "policy"

    def test_memory_candidate_synthesis(self, synthesizer, auth):
        payload = create_memory_candidate(
            name="Memory Update",
            description="Write new memory entry",
            proposed_changes={"content": "new insight"},
        )
        candidate = synthesizer.synthesize(
            payload=payload, authorization=auth
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED

    def test_full_pipeline_all_checks(
        self, synthesizer, instrument_payload, auth
    ):
        context = ConstraintContext(
            cost=5.0,
            risk_score=0.3,
            capabilities={"read", "write"},
            metadata={
                "max_cost": 10.0,
                "max_risk": 1.0,
                "required_capabilities": ["read"],
            },
        )
        candidate = synthesizer.synthesize(
            payload=instrument_payload,
            authorization=auth,
            verifier_ids=["pass-verifier"],
            constraint_context=context,
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED
        assert candidate.governance_decision is not None
        assert len(candidate.verifier_runs) == 1
        assert len(candidate.constraint_decisions) >= 1

    def test_constraint_risk_pass(self, synthesizer, instrument_payload, auth):
        context = ConstraintContext(
            cost=0.0,
            risk_score=0.5,
            capabilities=set(),
            metadata={"max_risk": 1.0},
        )
        candidate = synthesizer.synthesize(
            payload=instrument_payload,
            authorization=auth,
            constraint_context=context,
        )
        assert candidate.state == CandidateSynthesisState.QUARANTINED


# ---------------------------------------------------------------------------
# State machine walkthrough
# ---------------------------------------------------------------------------


class TestStateMachine:
    def test_full_valid_path(self, instrument_payload, auth):
        candidate = PolicySafeCandidate(
            candidate_id="walkthrough", payload=instrument_payload
        )
        assert candidate.state == CandidateSynthesisState.DRAFT

        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)
        candidate.transition_to(CandidateSynthesisState.VERIFIER_CHECK)
        candidate.transition_to(CandidateSynthesisState.CONSTRAINT_CHECK)
        candidate.transition_to(CandidateSynthesisState.APPROVED)
        candidate.transition_to(CandidateSynthesisState.QUARANTINED)
        candidate.transition_to(CandidateSynthesisState.PROMOTED)
        assert candidate.state == CandidateSynthesisState.PROMOTED

    def test_draft_to_rejected_valid(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="quick-reject", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.REJECTED)
        assert candidate.state == CandidateSynthesisState.REJECTED

    def test_draft_to_failed_valid(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="quick-fail", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.FAILED)
        assert candidate.state == CandidateSynthesisState.FAILED

    def test_quarantined_to_rejected_valid(
        self, instrument_payload, auth
    ):
        candidate = PolicySafeCandidate(
            candidate_id="quarantine-reject", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)
        candidate.transition_to(CandidateSynthesisState.APPROVED)
        candidate.transition_to(CandidateSynthesisState.QUARANTINED)

        candidate.transition_to(CandidateSynthesisState.REJECTED)
        assert candidate.state == CandidateSynthesisState.REJECTED

    def test_approved_to_promoted_invalid(self, instrument_payload):
        candidate = PolicySafeCandidate(
            candidate_id="skip-quarantine", payload=instrument_payload
        )
        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)
        candidate.transition_to(CandidateSynthesisState.APPROVED)

        with pytest.raises(
            InvalidCandidateStateError, match="Cannot transition"
        ):
            candidate.transition_to(CandidateSynthesisState.PROMOTED)
