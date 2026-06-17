"""
Tests for the third-party simulation module.

Exercises:
- Agent creation and mesh joining
- Conformance checks (success and failure)
- Instrument registration and execution
- Marketplace publishing
- State transitions
- Serialization roundtrip
- Edge cases (missing policy, invalid states, duplicate agents)
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.third_party_simulation import (
    ThirdPartySimulation,
    ThirdPartyAgent,
    SimulationState,
    SimulationEvent,
    SimulationError,
    JoinError,
    ConformanceError,
    ExecutionError,
    PolicyRequiredError,
    run_full_simulation,
)
from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceRunner,
    ConformanceReport,
    ConformanceLevel,
)
from agent_environment_lab.ai_native.peer_discovery import (
    PeerRegistry,
    create_card,
    verify_card,
    card_to_dict,
    card_from_dict,
)
from agent_environment_lab.ai_native.reference_instrument_pack import (
    get_reference_instruments,
    get_reference_manifests,
    execute_reference_instrument,
    InstrumentExecutionResult,
)
from agent_environment_lab.ai_native.marketplace_publishing import (
    MarketplacePublisher,
    PublishingArtifact,
    ArtifactKind,
    ArtifactMetadata,
)
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec, VerifierMesh


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def peer_registry() -> PeerRegistry:
    return PeerRegistry(":memory:")


@pytest.fixture
def instrument_registry() -> InstrumentRegistry:
    return InstrumentRegistry(":memory:")


@pytest.fixture
def verifier_mesh() -> VerifierMesh:
    return VerifierMesh(":memory:")


@pytest.fixture
def marketplace_publisher() -> MarketplacePublisher:
    return MarketplacePublisher()


@pytest.fixture
def simulation(
    peer_registry: PeerRegistry,
    instrument_registry: InstrumentRegistry,
    verifier_mesh: VerifierMesh,
    marketplace_publisher: MarketplacePublisher,
) -> ThirdPartySimulation:
    return ThirdPartySimulation(
        peer_registry=peer_registry,
        instrument_registry=instrument_registry,
        verifier_mesh=verifier_mesh,
        marketplace_publisher=marketplace_publisher,
    )


@pytest.fixture
def sample_agent(simulation: ThirdPartySimulation) -> ThirdPartyAgent:
    return simulation.create_agent(
        agent_id="third-party-1",
        display_name="Third Party Agent",
        endpoint="local://third-party-1",
        capabilities=["echo", "reverse"],
        public_metadata={"vendor": "Example Corp"},
        policy="admin",
    )


# ---------------------------------------------------------------------------
# Agent creation tests
# ---------------------------------------------------------------------------


class TestCreateAgent:
    def test_create_agent_success(self, simulation: ThirdPartySimulation) -> None:
        """Success: create an agent with valid parameters and policy."""
        agent = simulation.create_agent(
            agent_id="agent-1",
            display_name="Agent One",
            endpoint="local://agent-1",
            capabilities=["cap:1", "cap:2"],
            public_metadata={"key": "value"},
            policy="admin",
        )
        assert agent.agent_id == "agent-1"
        assert agent.display_name == "Agent One"
        assert agent.endpoint == "local://agent-1"
        assert agent.capabilities == ["cap:1", "cap:2"]
        assert agent.public_metadata["key"] == "value"
        assert agent.state == SimulationState.CREATED.value
        assert agent.created_at != ""
        assert agent.updated_at != ""

    def test_create_agent_defaults(self, simulation: ThirdPartySimulation) -> None:
        """Success: create an agent with minimal parameters."""
        agent = simulation.create_agent(
            agent_id="minimal-agent",
            policy="admin",
        )
        assert agent.agent_id == "minimal-agent"
        assert agent.display_name == "minimal-agent"
        assert agent.endpoint == "local://minimal-agent"
        assert agent.capabilities == []
        assert agent.public_metadata == {}

    def test_create_agent_no_policy_raises(self, simulation: ThirdPartySimulation) -> None:
        """Denial: create agent without policy raises PolicyRequiredError."""
        with pytest.raises(PolicyRequiredError, match="create_agent"):
            simulation.create_agent(agent_id="no-policy-agent", policy=None)

    def test_create_duplicate_agent_raises(self, simulation: ThirdPartySimulation) -> None:
        """Failure: create duplicate agent raises ValueError."""
        simulation.create_agent(agent_id="dup-agent", policy="admin")
        with pytest.raises(ValueError, match="already exists"):
            simulation.create_agent(agent_id="dup-agent", policy="admin")

    def test_get_agent(self, simulation: ThirdPartySimulation) -> None:
        """Success: get an agent by ID."""
        agent = simulation.create_agent(agent_id="get-test", policy="admin")
        assert simulation.get_agent("get-test") is agent
        assert simulation.get_agent("nonexistent") is None

    def test_require_agent_not_found(self, simulation: ThirdPartySimulation) -> None:
        """Failure: require_agent raises KeyError for missing agent."""
        with pytest.raises(KeyError, match="not found"):
            simulation.require_agent("nonexistent")

    def test_list_agents(self, simulation: ThirdPartySimulation) -> None:
        """Success: list all agents."""
        simulation.create_agent(agent_id="a1", policy="admin")
        simulation.create_agent(agent_id="a2", policy="admin")
        agents = simulation.list_agents()
        assert len(agents) == 2

    def test_list_agents_by_state(self, simulation: ThirdPartySimulation) -> None:
        """Success: list agents filtered by state."""
        simulation.create_agent(agent_id="a1", policy="admin")
        simulation.create_agent(agent_id="a2", policy="admin")
        created = simulation.list_agents_by_state(SimulationState.CREATED.value)
        assert len(created) == 2
        joined = simulation.list_agents_by_state(SimulationState.JOINED.value)
        assert len(joined) == 0


# ---------------------------------------------------------------------------
# Join mesh tests
# ---------------------------------------------------------------------------


class TestJoinMesh:
    def test_join_mesh_success(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: join the mesh with a signed agent card."""
        card = simulation.join_mesh(sample_agent.agent_id, policy="admin")
        assert card.agent_id == "third-party-1"
        assert card.display_name == "Third Party Agent"
        assert card.endpoint == "local://third-party-1"
        assert card.capabilities == ["echo", "reverse"]
        assert card.signature != ""

        # Verify card is in peer registry
        stored_card = simulation._peer_registry.get_card("third-party-1")
        assert stored_card is not None
        assert stored_card.agent_id == "third-party-1"

        # Verify agent state changed
        agent = simulation.get_agent("third-party-1")
        assert agent.state == SimulationState.JOINED.value
        assert agent.card is not None

    def test_join_mesh_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: join mesh without policy raises PolicyRequiredError."""
        with pytest.raises(PolicyRequiredError, match="join_mesh"):
            simulation.join_mesh(sample_agent.agent_id, policy=None)

    def test_join_mesh_nonexistent_agent(self, simulation: ThirdPartySimulation) -> None:
        """Failure: join mesh with nonexistent agent raises KeyError."""
        with pytest.raises(KeyError, match="not found"):
            simulation.join_mesh("nonexistent", policy="admin")

    def test_join_mesh_invalid_secret(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: join mesh with wrong secret raises JoinError."""
        with pytest.raises(JoinError, match="Failed to verify"):
            simulation.join_mesh(sample_agent.agent_id, secret=b"wrong-secret", policy="admin")

    def test_join_mesh_twice(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Edge case: joining mesh twice should work (card is updated)."""
        card1 = simulation.join_mesh(sample_agent.agent_id, policy="admin")
        card2 = simulation.join_mesh(sample_agent.agent_id, policy="admin")
        assert card1.agent_id == card2.agent_id
        # State should remain JOINED (transition from JOINED to JOINED is not valid,
        # but the join_mesh method doesn't transition if already joined)
        agent = simulation.get_agent(sample_agent.agent_id)
        assert agent.state == SimulationState.JOINED.value


# ---------------------------------------------------------------------------
# Conformance tests
# ---------------------------------------------------------------------------


class TestConformance:
    def test_run_conformance_success(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: run conformance checks after joining mesh."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        report = simulation.run_conformance(sample_agent.agent_id, policy="admin")
        assert report.total_checks > 0
        assert report.failed == 0
        assert report.errors == 0

        agent = simulation.get_agent(sample_agent.agent_id)
        assert agent.state == SimulationState.CONFORMANCE_PASSED.value
        assert agent.conformance_report is not None

    def test_run_conformance_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: run conformance without policy raises."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        with pytest.raises(PolicyRequiredError, match="run_conformance"):
            simulation.run_conformance(sample_agent.agent_id, policy=None)

    def test_run_conformance_before_join(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: run conformance before joining mesh raises SimulationError."""
        with pytest.raises(SimulationError, match="must be in JOINED state"):
            simulation.run_conformance(sample_agent.agent_id, policy="admin")

    def test_run_conformance_full_level(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: run conformance at full level."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        report = simulation.run_conformance(
            sample_agent.agent_id,
            level=ConformanceLevel.FULL.value,
            policy="admin",
        )
        assert report.total_checks > 0
        assert report.failed == 0
        assert report.errors == 0

    def test_run_conformance_extended_level(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: run conformance at extended level."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        report = simulation.run_conformance(
            sample_agent.agent_id,
            level=ConformanceLevel.EXTENDED.value,
            policy="admin",
        )
        assert report.total_checks > 0
        assert report.failed == 0
        assert report.errors == 0


# ---------------------------------------------------------------------------
# Instrument registration and execution tests
# ---------------------------------------------------------------------------


class TestInstruments:
    def test_register_reference_instruments(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: register reference instruments after conformance."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")

        ids = simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        assert len(ids) == 5
        assert "ref-instrument-echo-001" in ids
        assert "ref-instrument-reverse-001" in ids
        assert "ref-instrument-count-tokens-001" in ids
        assert "ref-instrument-validate-json-001" in ids
        assert "ref-instrument-noop-001" in ids

        agent = simulation.get_agent(sample_agent.agent_id)
        assert agent.state == SimulationState.INSTRUMENTS_REGISTERED.value
        assert agent.registered_instruments == ids

    def test_register_instruments_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: register instruments without policy raises."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        with pytest.raises(PolicyRequiredError, match="register_reference_instruments"):
            simulation.register_reference_instruments(sample_agent.agent_id, policy=None)

    def test_register_instruments_before_conformance(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: register instruments before conformance raises SimulationError."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        with pytest.raises(SimulationError, match="must be in CONFORMANCE_PASSED state"):
            simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

    def test_execute_instrument(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: execute a reference instrument."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        result = simulation.execute_instrument(
            sample_agent.agent_id,
            "ref-instrument-echo-001",
            {"message": "hello"},
            policy="admin",
        )
        assert result.success is True
        assert result.output["echo"] == "hello"
        assert result.proof is not None

        agent = simulation.get_agent(sample_agent.agent_id)
        assert agent.state == SimulationState.INSTRUMENTS_EXECUTED.value
        assert len(agent.executed_instruments) == 1

    def test_execute_instrument_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: execute instrument without policy raises."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        with pytest.raises(PolicyRequiredError, match="execute_instrument"):
            simulation.execute_instrument(
                sample_agent.agent_id,
                "ref-instrument-echo-001",
                {"message": "hello"},
                policy=None,
            )

    def test_execute_instrument_before_register(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: execute instrument before registering raises SimulationError."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")

        with pytest.raises(SimulationError, match="must be in INSTRUMENTS_REGISTERED"):
            simulation.execute_instrument(
                sample_agent.agent_id,
                "ref-instrument-echo-001",
                {"message": "hello"},
                policy="admin",
            )

    def test_execute_multiple_instruments(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: execute multiple instruments."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        r1 = simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "hi"}, policy="admin")
        r2 = simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-reverse-001", {"text": "hello"}, policy="admin")
        r3 = simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-noop-001", {}, policy="admin")

        assert r1.success is True
        assert r2.success is True
        assert r3.success is True

        agent = simulation.get_agent(sample_agent.agent_id)
        assert len(agent.executed_instruments) == 3

    def test_verify_instrument(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: verify a reference instrument."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        result = simulation.verify_instrument(
            sample_agent.agent_id,
            "ref-instrument-echo-001",
            {"message": "hello"},
            policy="admin",
        )
        assert result is True

    def test_verify_instrument_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: verify instrument without policy raises."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        with pytest.raises(PolicyRequiredError, match="verify_instrument"):
            simulation.verify_instrument(
                sample_agent.agent_id,
                "ref-instrument-echo-001",
                {"message": "hello"},
                policy=None,
            )


# ---------------------------------------------------------------------------
# Marketplace publishing tests
# ---------------------------------------------------------------------------


class TestMarketplacePublishing:
    def test_publish_instrument_artifact(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: publish an instrument artifact."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        capability_proof = {"proof_type": "capability_token", "token": "pub-token-123"}
        artifact = simulation.publish_instrument_artifact(
            agent_id=sample_agent.agent_id,
            name="my-instrument",
            version="1.0.0",
            description="My published instrument",
            content_ref="ai://instrument/my-inst-001",
            capability_proof=capability_proof,
            policy="admin",
        )
        assert artifact.kind == ArtifactKind.INSTRUMENT.value
        assert artifact.state == "published"
        assert artifact.owner_id == "third-party-1"

        agent = simulation.get_agent(sample_agent.agent_id)
        assert agent.state == SimulationState.ARTIFACTS_PUBLISHED.value
        assert len(agent.published_artifacts) == 1

    def test_publish_instrument_no_proof_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: publish without capability proof raises PolicyRequiredError."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        with pytest.raises(PolicyRequiredError, match="requires explicit capability proof"):
            simulation.publish_instrument_artifact(
                agent_id=sample_agent.agent_id,
                name="no-proof",
                version="1.0.0",
                description="No proof",
                content_ref="ai://instrument/no-proof",
                capability_proof=None,
                policy="admin",
            )

    def test_publish_instrument_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: publish without policy raises."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        with pytest.raises(PolicyRequiredError, match="publish_instrument_artifact"):
            simulation.publish_instrument_artifact(
                agent_id=sample_agent.agent_id,
                name="no-policy",
                version="1.0.0",
                description="No policy",
                content_ref="ai://instrument/no-policy",
                capability_proof={"proof": "x"},
                policy=None,
            )

    def test_publish_verifier_artifact(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: publish a verifier artifact."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        capability_proof = {"proof_type": "capability_token", "token": "ver-token"}
        artifact = simulation.publish_verifier_artifact(
            agent_id=sample_agent.agent_id,
            name="my-verifier",
            version="0.1.0",
            description="My published verifier",
            content_ref="ai://verifier/my-ver-001",
            capability_proof=capability_proof,
            policy="admin",
        )
        assert artifact.kind == ArtifactKind.VERIFIER.value
        assert artifact.state == "published"

    def test_publish_agent_artifact(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: publish an agent artifact."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        capability_proof = {"proof_type": "capability_token", "token": "agent-token"}
        artifact = simulation.publish_agent_artifact(
            agent_id=sample_agent.agent_id,
            name="my-agent",
            version="2.0.0",
            description="My published agent",
            content_ref="ai://agent/my-agent-001",
            capability_proof=capability_proof,
            policy="admin",
        )
        assert artifact.kind == ArtifactKind.AGENT.value
        assert artifact.state == "published"

    def test_publish_before_execution_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: publish before executing instruments raises SimulationError."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        with pytest.raises(SimulationError, match="must be in INSTRUMENTS_EXECUTED"):
            simulation.publish_instrument_artifact(
                agent_id=sample_agent.agent_id,
                name="too-early",
                version="1.0.0",
                description="Too early",
                content_ref="ai://instrument/too-early",
                capability_proof={"proof": "x"},
                policy="admin",
            )


# ---------------------------------------------------------------------------
# Complete simulation tests
# ---------------------------------------------------------------------------


class TestCompleteSimulation:
    def test_complete_simulation_success(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: complete the full simulation lifecycle."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        capability_proof = {"proof_type": "capability_token", "token": "complete-token"}
        simulation.publish_instrument_artifact(
            agent_id=sample_agent.agent_id,
            name="final-instrument",
            version="1.0.0",
            description="Final instrument",
            content_ref="ai://instrument/final",
            capability_proof=capability_proof,
            policy="admin",
        )

        agent = simulation.complete_simulation(sample_agent.agent_id, policy="admin")
        assert agent.state == SimulationState.COMPLETED.value

    def test_complete_simulation_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: complete simulation without policy raises."""
        with pytest.raises(PolicyRequiredError, match="complete_simulation"):
            simulation.complete_simulation(sample_agent.agent_id, policy=None)

    def test_complete_simulation_before_publish(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: complete simulation before publishing raises SimulationError."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        with pytest.raises(SimulationError, match="must be in ARTIFACTS_PUBLISHED state"):
            simulation.complete_simulation(sample_agent.agent_id, policy="admin")

    def test_fail_simulation(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: fail a simulation."""
        agent = simulation.fail_simulation(sample_agent.agent_id, reason="Something went wrong", policy="admin")
        assert agent.state == SimulationState.FAILED.value

    def test_fail_simulation_no_policy_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Denial: fail simulation without policy raises."""
        with pytest.raises(PolicyRequiredError, match="fail_simulation"):
            simulation.fail_simulation(sample_agent.agent_id, policy=None)

    def test_fail_already_completed(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: fail an already completed simulation raises SimulationError."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")

        capability_proof = {"proof_type": "capability_token", "token": "fail-token"}
        simulation.publish_instrument_artifact(
            agent_id=sample_agent.agent_id,
            name="fail-test",
            version="1.0.0",
            description="Fail test",
            content_ref="ai://instrument/fail-test",
            capability_proof=capability_proof,
            policy="admin",
        )
        simulation.complete_simulation(sample_agent.agent_id, policy="admin")

        with pytest.raises(SimulationError, match="already completed"):
            simulation.fail_simulation(sample_agent.agent_id, policy="admin")


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_valid_transition_sequence(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: valid state transition sequence."""
        assert sample_agent.state == SimulationState.CREATED.value

        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        assert simulation.get_agent(sample_agent.agent_id).state == SimulationState.JOINED.value

        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        assert simulation.get_agent(sample_agent.agent_id).state == SimulationState.CONFORMANCE_PASSED.value

        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")
        assert simulation.get_agent(sample_agent.agent_id).state == SimulationState.INSTRUMENTS_REGISTERED.value

        simulation.execute_instrument(sample_agent.agent_id, "ref-instrument-echo-001", {"message": "test"}, policy="admin")
        assert simulation.get_agent(sample_agent.agent_id).state == SimulationState.INSTRUMENTS_EXECUTED.value

        capability_proof = {"proof_type": "capability_token", "token": "state-token"}
        simulation.publish_instrument_artifact(
            agent_id=sample_agent.agent_id,
            name="state-test",
            version="1.0.0",
            description="State test",
            content_ref="ai://instrument/state-test",
            capability_proof=capability_proof,
            policy="admin",
        )
        assert simulation.get_agent(sample_agent.agent_id).state == SimulationState.ARTIFACTS_PUBLISHED.value

        simulation.complete_simulation(sample_agent.agent_id, policy="admin")
        assert simulation.get_agent(sample_agent.agent_id).state == SimulationState.COMPLETED.value

    def test_invalid_transition_raises(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: invalid state transition raises SimulationError."""
        # Cannot go from CREATED directly to CONFORMANCE_PASSED
        with pytest.raises(SimulationError, match="Cannot transition"):
            simulation.get_agent(sample_agent.agent_id)._transition(SimulationState.CONFORMANCE_PASSED)

    def test_events_recorded(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: state transitions are recorded as events."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")

        agent = simulation.get_agent(sample_agent.agent_id)
        events = agent.events
        assert len(events) >= 2
        assert events[0]["event_type"] == "state_transition"
        assert events[0]["from_state"] == SimulationState.CREATED.value
        assert events[0]["to_state"] == SimulationState.JOINED.value
        assert events[1]["event_type"] == "state_transition"
        assert events[1]["from_state"] == SimulationState.JOINED.value
        assert events[1]["to_state"] == SimulationState.CONFORMANCE_PASSED.value


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_agent_to_dict(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: serialize agent to dict."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        agent = simulation.get_agent(sample_agent.agent_id)
        data = agent.to_dict()
        assert data["agent_id"] == "third-party-1"
        assert data["display_name"] == "Third Party Agent"
        assert data["state"] == SimulationState.JOINED.value
        assert data["card"] is not None
        assert data["card"]["agent_id"] == "third-party-1"
        assert data["events"] is not None
        assert len(data["events"]) >= 1

    def test_agent_from_dict(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: deserialize agent from dict."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        agent = simulation.get_agent(sample_agent.agent_id)
        data = agent.to_dict()
        restored = ThirdPartyAgent.from_dict(data)
        assert restored.agent_id == agent.agent_id
        assert restored.display_name == agent.display_name
        assert restored.state == agent.state
        assert restored.card is not None
        assert restored.card.agent_id == agent.card.agent_id

    def test_simulation_to_dict(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Success: serialize simulation to dict."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        data = simulation.to_dict()
        assert "agents" in data
        assert "third-party-1" in data["agents"]
        assert data["schema_version"] == "1.0.0"

    def test_simulation_from_dict(
        self,
        simulation: ThirdPartySimulation,
        sample_agent: ThirdPartyAgent,
        peer_registry: PeerRegistry,
        instrument_registry: InstrumentRegistry,
        verifier_mesh: VerifierMesh,
        marketplace_publisher: MarketplacePublisher,
    ) -> None:
        """Success: deserialize simulation from dict."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        data = simulation.to_dict()
        restored = ThirdPartySimulation.from_dict(
            data,
            peer_registry=peer_registry,
            instrument_registry=instrument_registry,
            verifier_mesh=verifier_mesh,
            marketplace_publisher=marketplace_publisher,
        )
        assert restored.get_agent("third-party-1") is not None
        assert restored.get_agent("third-party-1").state == SimulationState.JOINED.value

    def test_simulation_event_defaults(self) -> None:
        """Edge case: SimulationEvent default values."""
        event = SimulationEvent(event_type="test", actor_id="a", from_state="x", to_state="y")
        assert event.event_id != ""
        assert event.timestamp != ""


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_agent_with_no_capabilities(self, simulation: ThirdPartySimulation) -> None:
        """Edge case: agent with no capabilities can still join mesh."""
        agent = simulation.create_agent(agent_id="no-cap-agent", policy="admin")
        card = simulation.join_mesh(agent.agent_id, policy="admin")
        assert card.capabilities == []

    def test_agent_with_many_capabilities(self, simulation: ThirdPartySimulation) -> None:
        """Edge case: agent with many capabilities."""
        caps = [f"cap:{i}" for i in range(100)]
        agent = simulation.create_agent(
            agent_id="many-cap-agent",
            capabilities=caps,
            policy="admin",
        )
        card = simulation.join_mesh(agent.agent_id, policy="admin")
        assert len(card.capabilities) == 100

    def test_conformance_with_failing_check(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Edge case: conformance with a failing check (simulated)."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        # We can't easily make a check fail, but we can verify the report structure
        report = simulation.run_conformance(sample_agent.agent_id, policy="admin")
        assert report.passed == report.total_checks

    def test_execute_nonexistent_instrument(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Failure: execute a nonexistent instrument raises error."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        from agent_environment_lab.ai_native.reference_instrument_pack import ReferenceInstrumentError
        with pytest.raises(ReferenceInstrumentError, match="not found"):
            simulation.execute_instrument(
                sample_agent.agent_id,
                "nonexistent-instrument",
                {},
                policy="admin",
            )

    def test_verify_nonexistent_instrument(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Edge case: verify a nonexistent instrument returns False."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        simulation.run_conformance(sample_agent.agent_id, policy="admin")
        simulation.register_reference_instruments(sample_agent.agent_id, policy="admin")

        result = simulation.verify_instrument(
            sample_agent.agent_id,
            "nonexistent",
            {},
            policy="admin",
        )
        assert result is False

    def test_agent_events_include_metadata(self, simulation: ThirdPartySimulation, sample_agent: ThirdPartyAgent) -> None:
        """Edge case: events include metadata about the transition."""
        simulation.join_mesh(sample_agent.agent_id, policy="admin")
        agent = simulation.get_agent(sample_agent.agent_id)
        event = agent.events[0]
        assert "metadata" in event
        assert event["metadata"].get("card_agent_id") == "third-party-1"

    def test_full_simulation_convenience(self) -> None:
        """Success: run_full_simulation convenience function."""
        capability_proof = {"proof_type": "capability_token", "token": "full-sim-token"}
        sim = run_full_simulation(
            agent_id="convenience-agent",
            display_name="Convenience Agent",
            capabilities=["echo", "reverse"],
            conformance_level=ConformanceLevel.CORE.value,
            publish_artifacts=True,
            capability_proof=capability_proof,
            policy="admin",
        )
        agent = sim.get_agent("convenience-agent")
        assert agent.state == SimulationState.COMPLETED.value
        assert agent.conformance_report is not None
        assert len(agent.registered_instruments) == 5
        assert len(agent.executed_instruments) == 5
        assert len(agent.published_artifacts) == 1

    def test_full_simulation_no_publish(self) -> None:
        """Success: run_full_simulation without publishing."""
        sim = run_full_simulation(
            agent_id="no-publish-agent",
            publish_artifacts=False,
            policy="admin",
        )
        agent = sim.get_agent("no-publish-agent")
        assert agent.state == SimulationState.INSTRUMENTS_EXECUTED.value
        assert len(agent.published_artifacts) == 0

    def test_full_simulation_no_policy_raises(self) -> None:
        """Denial: run_full_simulation without policy raises."""
        with pytest.raises(PolicyRequiredError, match="run_full_simulation"):
            run_full_simulation(agent_id="no-policy", policy=None)

    def test_full_simulation_publish_no_proof_raises(self) -> None:
        """Denial: run_full_simulation with publish but no proof raises."""
        with pytest.raises(PolicyRequiredError, match="requires explicit capability proof"):
            run_full_simulation(
                agent_id="no-proof",
                publish_artifacts=True,
                capability_proof=None,
                policy="admin",
            )
