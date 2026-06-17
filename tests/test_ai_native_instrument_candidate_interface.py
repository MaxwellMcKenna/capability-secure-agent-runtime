import pytest
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.instrument_candidate_interface import (
    CandidateState,
    CandidateInstrument,
    CandidateInstrumentStore,
    promote_candidate,
    CandidateError,
    PromoteDeniedError,
    InvalidCandidateStateError,
    candidate_to_dict,
    candidate_from_dict,
)
from agent_environment_lab.ai_native.self_improvement_governance import (
    SelfImprovementGovernance,
)


def make_manifest(name="test-instrument", verifier="test-verifier", capabilities=()):
    return InstrumentManifest(
        instrument_id="test-id",
        name=name,
        version="1.0.0",
        description="test",
        required_capabilities=capabilities,
        verifier=verifier,
        cost_model="free",
        risk="low",
        provenance="test",
    )


@pytest.fixture
def store():
    return CandidateInstrumentStore()


@pytest.fixture
def governance():
    return SelfImprovementGovernance()


@pytest.fixture
def registry(tmp_path):
    db_path = tmp_path / "test_registry.db"
    reg = InstrumentRegistry(db_path)
    return reg


class TestCandidateInstrumentStateTransitions:
    def test_valid_transitions(self):
        candidate = CandidateInstrument(
            candidate_id="c1",
            manifest=make_manifest(),
            state=CandidateState.PROPOSED,
        )
        candidate.transition_to(CandidateState.EVALUATING)
        assert candidate.state == CandidateState.EVALUATING
        candidate.transition_to(CandidateState.ACCEPTED)
        assert candidate.state == CandidateState.ACCEPTED
        candidate.transition_to(CandidateState.PROMOTED)
        assert candidate.state == CandidateState.PROMOTED

    def test_invalid_transition_raises(self):
        candidate = CandidateInstrument(
            candidate_id="c2",
            manifest=make_manifest(),
            state=CandidateState.PROPOSED,
        )
        with pytest.raises(InvalidCandidateStateError) as excinfo:
            candidate.transition_to(CandidateState.PROMOTED)
        assert "PROPOSED -> promoted" in str(excinfo.value)

        candidate = CandidateInstrument(
            candidate_id="c3",
            manifest=make_manifest(),
            state=CandidateState.REJECTED,
        )
        with pytest.raises(InvalidCandidateStateError):
            candidate.transition_to(CandidateState.ACCEPTED)


class TestCandidateStore:
    def test_propose_and_get(self, store):
        manifest = make_manifest()
        candidate = store.propose(manifest)
        assert candidate.state == CandidateState.PROPOSED
        retrieved = store.get(candidate.candidate_id)
        assert retrieved is candidate

    def test_list_all_and_by_state(self, store):
        manifest1 = make_manifest(name="a")
        manifest2 = make_manifest(name="b")
        c1 = store.propose(manifest1)
        c2 = store.propose(manifest2)
        store.start_evaluation(c1.candidate_id)
        store.accept(c1.candidate_id)
        assert len(store.list_all()) == 2
        accepted = store.list_by_state(CandidateState.ACCEPTED)
        assert len(accepted) == 1
        assert accepted[0].candidate_id == c1.candidate_id
        proposed = store.list_by_state(CandidateState.PROPOSED)
        assert len(proposed) == 1
        assert proposed[0].candidate_id == c2.candidate_id

    def test_remove(self, store):
        manifest = make_manifest()
        candidate = store.propose(manifest)
        store.remove(candidate.candidate_id)
        with pytest.raises(KeyError):
            store.get(candidate.candidate_id)

    def test_evaluation_lifecycle(self, store):
        manifest = make_manifest()
        c = store.propose(manifest)
        with pytest.raises(InvalidCandidateStateError):
            store.accept(c.candidate_id)
        store.start_evaluation(c.candidate_id)
        assert c.state == CandidateState.EVALUATING
        store.accept(c.candidate_id, score=0.9, notes="good")
        assert c.state == CandidateState.ACCEPTED
        assert c.score == 0.9
        with pytest.raises(InvalidCandidateStateError):
            store.accept(c.candidate_id)


class TestPromotion:
    def test_successful_promotion(self, tmp_path, store, governance):
        db_path = tmp_path / "reg2.db"
        reg = InstrumentRegistry(db_path)
        manifest = make_manifest(verifier="non-empty")
        candidate = store.propose(manifest)
        store.start_evaluation(candidate.candidate_id)
        store.accept(candidate.candidate_id)
        promote_candidate(
            candidate,
            reg,
            governance,
            power_check={"authority_ref": "test-auth"},
        )
        assert candidate.state == CandidateState.PROMOTED
        registered = reg.get(manifest.instrument_id)
        assert registered is not None
        assert registered.instrument_id == manifest.instrument_id

    def test_promote_denied_if_not_accepted(self, store, governance, registry):
        manifest = make_manifest()
        candidate = store.propose(manifest)
        with pytest.raises(PromoteDeniedError) as excinfo:
            promote_candidate(
                candidate,
                registry,
                governance,
                power_check={"authority_ref": "test"},
            )
        assert "ACCEPTED" in str(excinfo.value)

    def test_promote_denied_if_governance_forbids(self, store, governance, registry):
        governance.set_policy(
            change_type="instrument_promotion",
            risk_level="high",
            approval_requirement="human_approval",
            description="deny",
        )
        manifest = make_manifest()
        candidate = store.propose(manifest)
        store.start_evaluation(candidate.candidate_id)
        store.accept(candidate.candidate_id)
        with pytest.raises(PromoteDeniedError) as excinfo:
            promote_candidate(
                candidate,
                registry,
                governance,
                power_check={"authority_ref": "test"},
            )
        assert "denied" in str(excinfo.value).lower()

    def test_promote_denied_missing_authority(self, store, governance, registry):
        manifest = make_manifest()
        candidate = store.propose(manifest)
        store.start_evaluation(candidate.candidate_id)
        store.accept(candidate.candidate_id)
        with pytest.raises(PromoteDeniedError) as excinfo:
            promote_candidate(
                candidate,
                registry,
                governance,
                power_check={},
            )
        assert "authority_ref is required" in str(excinfo.value)

    def test_double_promotion_fails(self, tmp_path, store, governance):
        db_path = tmp_path / "reg3.db"
        reg = InstrumentRegistry(db_path)
        manifest = make_manifest(verifier="non-empty")
        candidate = store.propose(manifest)
        store.start_evaluation(candidate.candidate_id)
        store.accept(candidate.candidate_id)
        promote_candidate(candidate, reg, governance, power_check={"authority_ref": "test-auth"})
        with pytest.raises(PromoteDeniedError) as excinfo:
            promote_candidate(candidate, reg, governance, power_check={"authority_ref": "test-auth"})
        assert "ACCEPTED" in str(excinfo.value)

    def test_promotion_fails_if_register_fails(self, store, governance, registry):
        manifest = make_manifest(verifier="")
        candidate = store.propose(manifest)
        store.start_evaluation(candidate.candidate_id)
        store.accept(candidate.candidate_id)
        with pytest.raises(CandidateError) as excinfo:
            promote_candidate(
                candidate, registry, governance, power_check={"authority_ref": "test-auth"}
            )
        assert "Registration failed" in str(excinfo.value)


class TestSerialization:
    def test_candidate_to_from_dict_roundtrip(self):
        manifest = make_manifest(verifier="non-empty")
        candidate = CandidateInstrument(
            candidate_id="abc",
            manifest=manifest,
            state=CandidateState.EVALUATING,
            score=0.75,
            evaluation_notes="promising",
            created_at="2025-01-01T00:00:00Z",
            updated_at="2025-01-02T00:00:00Z",
            metadata={"tag": "test"},
        )
        data = candidate_to_dict(candidate)
        rebuilt = candidate_from_dict(data)
        assert rebuilt.candidate_id == candidate.candidate_id
        assert rebuilt.manifest.instrument_id == manifest.instrument_id
        assert rebuilt.manifest.name == manifest.name
        assert rebuilt.state == CandidateState.EVALUATING
        assert rebuilt.score == 0.75
        assert rebuilt.evaluation_notes == "promising"
        assert rebuilt.metadata == {"tag": "test"}

    def test_serialization_with_defaults(self):
        manifest = make_manifest()
        candidate = CandidateInstrument(
            candidate_id="def",
            manifest=manifest,
        )
        data = candidate_to_dict(candidate)
        rebuilt = candidate_from_dict(data)
        assert rebuilt.state == CandidateState.PROPOSED
        assert rebuilt.score == 0.0
        assert rebuilt.evaluation_notes == ""
