"""
Third-party simulation: simulate non-repo agents joining the mesh and passing conformance.

This module provides a simulation framework for third-party agents to:
- Join the mesh with a signed agent card
- Pass conformance checks against the public protocol specifications
- Execute reference instruments and verifiers
- Publish artifacts to the marketplace

All state transitions are explicitly modeled for later inspection, replay, or verification.
Where authority, money, side effects, memory, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceRunner,
    ConformanceReport,
    ConformanceLevel,
    run_conformance,
)
from agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    PeerRegistry,
    create_card,
    verify_card,
    card_to_dict,
    card_from_dict,
)
from agent_environment_lab.ai_native.reference_instrument_pack import (
    get_reference_instruments,
    get_reference_manifests,
    get_reference_verifier_specs,
    register_reference_instruments,
    execute_reference_instrument,
    verify_reference_instrument,
    build_reference_pack,
    ReferenceInstrument,
    InstrumentExecutionResult,
)
from agent_environment_lab.ai_native.reference_verifier import (
    ReferenceVerifier,
    VerificationResult,
    VerificationPolicyInput,
    verify_reference,
    verify_references,
    is_valid_reference,
)
from agent_environment_lab.ai_native.marketplace_publishing import (
    MarketplacePublisher,
    PublishingArtifact,
    ArtifactKind,
    ArtifactMetadata,
    PolicyCheck,
    ReviewDecision,
    create_instrument_artifact,
    create_verifier_artifact,
    create_agent_artifact,
    full_publish_flow,
)
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec, VerifierMesh


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIMULATION_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SimulationError(Exception):
    """Base exception for simulation errors."""
    pass


class JoinError(SimulationError):
    """Raised when a third-party agent fails to join the mesh."""
    pass


class ConformanceError(SimulationError):
    """Raised when conformance checks fail."""
    pass


class ExecutionError(SimulationError):
    """Raised when instrument execution fails."""
    pass


class PolicyRequiredError(SimulationError):
    """Raised when an explicit policy/capability/proof input is required but missing."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SimulationState(Enum):
    """Possible states of a third-party simulation."""
    CREATED = "created"
    JOINED = "joined"
    CONFORMANCE_PASSED = "conformance_passed"
    CONFORMANCE_FAILED = "conformance_failed"
    INSTRUMENTS_REGISTERED = "instruments_registered"
    INSTRUMENTS_EXECUTED = "instruments_executed"
    ARTIFACTS_PUBLISHED = "artifacts_published"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[SimulationState, set[SimulationState]] = {
    SimulationState.CREATED: {SimulationState.JOINED, SimulationState.FAILED},
    SimulationState.JOINED: {SimulationState.CONFORMANCE_PASSED, SimulationState.CONFORMANCE_FAILED, SimulationState.FAILED},
    SimulationState.CONFORMANCE_PASSED: {SimulationState.INSTRUMENTS_REGISTERED, SimulationState.FAILED},
    SimulationState.CONFORMANCE_FAILED: {SimulationState.JOINED, SimulationState.FAILED},
    SimulationState.INSTRUMENTS_REGISTERED: {SimulationState.INSTRUMENTS_EXECUTED, SimulationState.FAILED},
    SimulationState.INSTRUMENTS_EXECUTED: {SimulationState.ARTIFACTS_PUBLISHED, SimulationState.FAILED},
    SimulationState.ARTIFACTS_PUBLISHED: {SimulationState.COMPLETED, SimulationState.FAILED},
    SimulationState.COMPLETED: set(),
    SimulationState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SimulationEvent:
    """An event in the simulation lifecycle."""
    event_id: str = ""
    event_type: str = ""
    actor_id: str = ""
    from_state: str = ""
    to_state: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class ThirdPartyAgent:
    """Represents a third-party agent joining the mesh."""
    agent_id: str
    display_name: str
    endpoint: str
    capabilities: list[str] = field(default_factory=list)
    public_metadata: dict[str, Any] = field(default_factory=dict)
    card: Optional[AgentCard] = None
    state: str = SimulationState.CREATED.value
    events: list[dict[str, Any]] = field(default_factory=list)
    conformance_report: Optional[ConformanceReport] = None
    registered_instruments: list[str] = field(default_factory=list)
    executed_instruments: list[InstrumentExecutionResult] = field(default_factory=list)
    published_artifacts: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def _transition(self, new_state: SimulationState, metadata: Optional[dict[str, Any]] = None) -> None:
        current = SimulationState(self.state)
        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise SimulationError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )
        from_state = self.state
        self.state = new_state.value
        self.updated_at = _now_iso()
        self._add_event(
            event_type="state_transition",
            actor_id=self.agent_id,
            from_state=from_state,
            to_state=self.state,
            metadata=metadata or {},
        )

    def _add_event(
        self,
        event_type: str,
        actor_id: str,
        from_state: str,
        to_state: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        event = SimulationEvent(
            event_type=event_type,
            actor_id=actor_id,
            from_state=from_state,
            to_state=to_state,
            metadata=metadata or {},
        )
        self.events.append(asdict(event))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "endpoint": self.endpoint,
            "capabilities": self.capabilities,
            "public_metadata": self.public_metadata,
            "card": card_to_dict(self.card) if self.card else None,
            "state": self.state,
            "events": self.events,
            "conformance_report": self.conformance_report.to_dict() if self.conformance_report else None,
            "registered_instruments": self.registered_instruments,
            "executed_instruments": [
                {
                    "success": r.success,
                    "output": r.output,
                    "error": r.error,
                    "proof_id": r.proof.proof_id if r.proof else None,
                }
                for r in self.executed_instruments
            ],
            "published_artifacts": self.published_artifacts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "schema_version": SIMULATION_VERSION,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThirdPartyAgent:
        """Deserialize from a dict."""
        card_data = data.get("card")
        card = card_from_dict(card_data) if card_data else None
        return cls(
            agent_id=data["agent_id"],
            display_name=data.get("display_name", data["agent_id"]),
            endpoint=data.get("endpoint", ""),
            capabilities=data.get("capabilities", []),
            public_metadata=data.get("public_metadata", {}),
            card=card,
            state=data.get("state", SimulationState.CREATED.value),
            events=data.get("events", []),
            conformance_report=ConformanceReport.from_dict(data["conformance_report"]) if data.get("conformance_report") else None,
            registered_instruments=data.get("registered_instruments", []),
            executed_instruments=[],
            published_artifacts=data.get("published_artifacts", []),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _require_policy(policy: Any, operation: str) -> None:
    """Require an explicit policy/capability/proof input."""
    if policy is None:
        raise PolicyRequiredError(
            f"Operation '{operation}' requires explicit policy/capability/proof input. "
            "Pass a non-None value to proceed."
        )


# ---------------------------------------------------------------------------
# ThirdPartySimulation
# ---------------------------------------------------------------------------


class ThirdPartySimulation:
    """
    Simulate non-repo agents joining the mesh and passing conformance.

    This class orchestrates the full lifecycle of a third-party agent:
    1. Create agent with identity and capabilities
    2. Join the mesh with a signed agent card
    3. Run conformance checks against public protocol specifications
    4. Register and execute reference instruments
    5. Publish artifacts to the marketplace

    All state transitions are recorded as events for later inspection,
    replay, or verification.
    """

    def __init__(
        self,
        peer_registry: PeerRegistry,
        instrument_registry: InstrumentRegistry,
        verifier_mesh: VerifierMesh,
        marketplace_publisher: Optional[MarketplacePublisher] = None,
    ) -> None:
        self._peer_registry = peer_registry
        self._instrument_registry = instrument_registry
        self._verifier_mesh = verifier_mesh
        self._marketplace_publisher = marketplace_publisher or MarketplacePublisher()
        self._agents: dict[str, ThirdPartyAgent] = {}

    # ------------------------------------------------------------------
    # Agent management
    # ------------------------------------------------------------------

    def create_agent(
        self,
        agent_id: str,
        display_name: str = "",
        endpoint: str = "",
        capabilities: Optional[list[str]] = None,
        public_metadata: Optional[dict[str, Any]] = None,
        policy: Any = None,
    ) -> ThirdPartyAgent:
        """Create a new third-party agent.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "create_agent")
        if agent_id in self._agents:
            raise ValueError(f"Agent '{agent_id}' already exists")

        agent = ThirdPartyAgent(
            agent_id=agent_id,
            display_name=display_name or agent_id,
            endpoint=endpoint or f"local://{agent_id}",
            capabilities=capabilities or [],
            public_metadata=public_metadata or {},
        )
        self._agents[agent_id] = agent
        return agent

    def get_agent(self, agent_id: str) -> Optional[ThirdPartyAgent]:
        """Get an agent by ID."""
        return self._agents.get(agent_id)

    def require_agent(self, agent_id: str) -> ThirdPartyAgent:
        """Get an agent by ID, raising KeyError if not found."""
        agent = self.get_agent(agent_id)
        if agent is None:
            raise KeyError(f"Agent '{agent_id}' not found")
        return agent

    def list_agents(self) -> list[ThirdPartyAgent]:
        """List all agents."""
        return list(self._agents.values())

    def list_agents_by_state(self, state: str) -> list[ThirdPartyAgent]:
        """List agents filtered by state."""
        return [a for a in self._agents.values() if a.state == state]

    # ------------------------------------------------------------------
    # Join mesh
    # ------------------------------------------------------------------

    def join_mesh(
        self,
        agent_id: str,
        secret: bytes = b"agent-environment-lab-v0-secret",
        policy: Any = None,
    ) -> AgentCard:
        """Join the mesh by creating and publishing a signed agent card.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "join_mesh")
        agent = self.require_agent(agent_id)

        # Create signed agent card
        card = create_card(
            agent_id=agent.agent_id,
            display_name=agent.display_name,
            endpoint=agent.endpoint,
            capabilities=agent.capabilities,
            public_metadata=agent.public_metadata,
            secret=secret,
        )

        # Verify the card signature
        if not verify_card(card, secret):
            raise JoinError("Failed to verify agent card signature")

        # Publish to peer registry
        self._peer_registry.publish_card(card)

        # Update agent state
        agent.card = card
        agent._transition(SimulationState.JOINED, {"card_agent_id": card.agent_id})

        return card

    # ------------------------------------------------------------------
    # Conformance
    # ------------------------------------------------------------------

    def run_conformance(
        self,
        agent_id: str,
        level: str = ConformanceLevel.CORE.value,
        policy: Any = None,
    ) -> ConformanceReport:
        """Run conformance checks for an agent.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "run_conformance")
        agent = self.require_agent(agent_id)

        if agent.state != SimulationState.JOINED.value:
            raise SimulationError(
                f"Agent '{agent_id}' must be in JOINED state to run conformance, "
                f"current state: {agent.state}"
            )

        runner = ConformanceRunner(level=level)
        report = runner.run()

        agent.conformance_report = report

        if report.failed == 0 and report.errors == 0:
            agent._transition(SimulationState.CONFORMANCE_PASSED, {
                "level": level,
                "passed": report.passed,
                "total": report.total_checks,
            })
        else:
            agent._transition(SimulationState.CONFORMANCE_FAILED, {
                "level": level,
                "failed": report.failed,
                "errors": report.errors,
                "total": report.total_checks,
            })

        return report

    # ------------------------------------------------------------------
    # Instrument registration and execution
    # ------------------------------------------------------------------

    def register_reference_instruments(
        self,
        agent_id: str,
        policy: Any = None,
    ) -> list[str]:
        """Register all reference instruments and their verifiers.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "register_reference_instruments")
        agent = self.require_agent(agent_id)

        if agent.state != SimulationState.CONFORMANCE_PASSED.value:
            raise SimulationError(
                f"Agent '{agent_id}' must be in CONFORMANCE_PASSED state to register instruments, "
                f"current state: {agent.state}"
            )

        # Register verifier callables
        for inst in get_reference_instruments():
            self._verifier_mesh._callable_registry[inst.verifier_spec.callable_name] = inst.verifier_fn

        # Register verifier specs
        for inst in get_reference_instruments():
            self._verifier_mesh.register(inst.verifier_spec)

        # Register instrument manifests
        registered_ids: list[str] = []
        for inst in get_reference_instruments():
            self._instrument_registry.register(inst.manifest)
            registered_ids.append(inst.manifest.instrument_id)

        agent.registered_instruments = registered_ids
        agent._transition(SimulationState.INSTRUMENTS_REGISTERED, {
            "instrument_count": len(registered_ids),
        })

        return registered_ids

    def execute_instrument(
        self,
        agent_id: str,
        instrument_id: str,
        input_data: dict[str, Any],
        policy: Any = None,
    ) -> InstrumentExecutionResult:
        """Execute a reference instrument.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "execute_instrument")
        agent = self.require_agent(agent_id)

        if agent.state not in (SimulationState.INSTRUMENTS_REGISTERED.value, SimulationState.INSTRUMENTS_EXECUTED.value):
            raise SimulationError(
                f"Agent '{agent_id}' must be in INSTRUMENTS_REGISTERED or INSTRUMENTS_EXECUTED state, "
                f"current state: {agent.state}"
            )

        result = execute_reference_instrument(instrument_id, input_data)
        agent.executed_instruments.append(result)

        # Update state if this is the first execution
        if agent.state == SimulationState.INSTRUMENTS_REGISTERED.value:
            agent._transition(SimulationState.INSTRUMENTS_EXECUTED, {
                "instrument_id": instrument_id,
                "success": result.success,
            })

        return result

    def verify_instrument(
        self,
        agent_id: str,
        instrument_id: str,
        input_data: dict[str, Any],
        policy: Any = None,
    ) -> bool:
        """Verify a reference instrument's output.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "verify_instrument")
        self.require_agent(agent_id)
        return verify_reference_instrument(instrument_id, input_data)

    # ------------------------------------------------------------------
    # Marketplace publishing
    # ------------------------------------------------------------------

    def publish_instrument_artifact(
        self,
        agent_id: str,
        name: str,
        version: str,
        description: str,
        content_ref: str,
        author_id: str = "",
        tags: Optional[list[str]] = None,
        required_capabilities: Optional[list[str]] = None,
        verifier_refs: Optional[list[str]] = None,
        reviewer_id: str = "",
        capability_proof: Optional[dict[str, Any]] = None,
        policy: Any = None,
    ) -> PublishingArtifact:
        """Create, submit, review, and publish an instrument artifact.

        Requires explicit policy input for side-effect operations.
        Requires explicit capability proof for the publish step.
        """
        _require_policy(policy, "publish_instrument_artifact")
        agent = self.require_agent(agent_id)

        if agent.state not in (SimulationState.INSTRUMENTS_EXECUTED.value, SimulationState.ARTIFACTS_PUBLISHED.value):
            raise SimulationError(
                f"Agent '{agent_id}' must be in INSTRUMENTS_EXECUTED or ARTIFACTS_PUBLISHED state, "
                f"current state: {agent.state}"
            )

        if capability_proof is None:
            raise PolicyRequiredError(
                "Publishing requires explicit capability proof. "
                "Pass a non-None dict to proceed."
            )

        artifact = create_instrument_artifact(
            publisher=self._marketplace_publisher,
            owner_id=agent_id,
            name=name,
            version=version,
            description=description,
            content_ref=content_ref,
            author_id=author_id or agent_id,
            tags=tags,
            required_capabilities=required_capabilities,
            verifier_refs=verifier_refs,
        )

        reviewer = reviewer_id or "simulation-reviewer"
        full_publish_flow(
            publisher=self._marketplace_publisher,
            artifact_id=artifact.artifact_id,
            owner_id=agent_id,
            reviewer_id=reviewer,
            capability_proof=capability_proof,
        )

        agent.published_artifacts.append(artifact.artifact_id)

        if agent.state == SimulationState.INSTRUMENTS_EXECUTED.value:
            agent._transition(SimulationState.ARTIFACTS_PUBLISHED, {
                "artifact_id": artifact.artifact_id,
                "artifact_kind": ArtifactKind.INSTRUMENT.value,
            })

        return artifact

    def publish_verifier_artifact(
        self,
        agent_id: str,
        name: str,
        version: str,
        description: str,
        content_ref: str,
        author_id: str = "",
        tags: Optional[list[str]] = None,
        reviewer_id: str = "",
        capability_proof: Optional[dict[str, Any]] = None,
        policy: Any = None,
    ) -> PublishingArtifact:
        """Create, submit, review, and publish a verifier artifact.

        Requires explicit policy input for side-effect operations.
        Requires explicit capability proof for the publish step.
        """
        _require_policy(policy, "publish_verifier_artifact")
        agent = self.require_agent(agent_id)

        if capability_proof is None:
            raise PolicyRequiredError(
                "Publishing requires explicit capability proof. "
                "Pass a non-None dict to proceed."
            )

        artifact = create_verifier_artifact(
            publisher=self._marketplace_publisher,
            owner_id=agent_id,
            name=name,
            version=version,
            description=description,
            content_ref=content_ref,
            author_id=author_id or agent_id,
            tags=tags,
        )

        reviewer = reviewer_id or "simulation-reviewer"
        full_publish_flow(
            publisher=self._marketplace_publisher,
            artifact_id=artifact.artifact_id,
            owner_id=agent_id,
            reviewer_id=reviewer,
            capability_proof=capability_proof,
        )

        agent.published_artifacts.append(artifact.artifact_id)

        if agent.state == SimulationState.INSTRUMENTS_EXECUTED.value:
            agent._transition(SimulationState.ARTIFACTS_PUBLISHED, {
                "artifact_id": artifact.artifact_id,
                "artifact_kind": ArtifactKind.VERIFIER.value,
            })

        return artifact

    def publish_agent_artifact(
        self,
        agent_id: str,
        name: str,
        version: str,
        description: str,
        content_ref: str,
        author_id: str = "",
        tags: Optional[list[str]] = None,
        required_capabilities: Optional[list[str]] = None,
        verifier_refs: Optional[list[str]] = None,
        reviewer_id: str = "",
        capability_proof: Optional[dict[str, Any]] = None,
        policy: Any = None,
    ) -> PublishingArtifact:
        """Create, submit, review, and publish an agent artifact.

        Requires explicit policy input for side-effect operations.
        Requires explicit capability proof for the publish step.
        """
        _require_policy(policy, "publish_agent_artifact")
        agent = self.require_agent(agent_id)

        if capability_proof is None:
            raise PolicyRequiredError(
                "Publishing requires explicit capability proof. "
                "Pass a non-None dict to proceed."
            )

        artifact = create_agent_artifact(
            publisher=self._marketplace_publisher,
            owner_id=agent_id,
            name=name,
            version=version,
            description=description,
            content_ref=content_ref,
            author_id=author_id or agent_id,
            tags=tags,
            required_capabilities=required_capabilities,
            verifier_refs=verifier_refs,
        )

        reviewer = reviewer_id or "simulation-reviewer"
        full_publish_flow(
            publisher=self._marketplace_publisher,
            artifact_id=artifact.artifact_id,
            owner_id=agent_id,
            reviewer_id=reviewer,
            capability_proof=capability_proof,
        )

        agent.published_artifacts.append(artifact.artifact_id)

        if agent.state == SimulationState.INSTRUMENTS_EXECUTED.value:
            agent._transition(SimulationState.ARTIFACTS_PUBLISHED, {
                "artifact_id": artifact.artifact_id,
                "artifact_kind": ArtifactKind.AGENT.value,
            })

        return artifact

    # ------------------------------------------------------------------
    # Complete simulation
    # ------------------------------------------------------------------

    def complete_simulation(
        self,
        agent_id: str,
        policy: Any = None,
    ) -> ThirdPartyAgent:
        """Mark the simulation as completed.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "complete_simulation")
        agent = self.require_agent(agent_id)

        if agent.state != SimulationState.ARTIFACTS_PUBLISHED.value:
            raise SimulationError(
                f"Agent '{agent_id}' must be in ARTIFACTS_PUBLISHED state to complete, "
                f"current state: {agent.state}"
            )

        agent._transition(SimulationState.COMPLETED, {
            "total_events": len(agent.events),
            "total_instruments_executed": len(agent.executed_instruments),
            "total_artifacts_published": len(agent.published_artifacts),
        })

        return agent

    def fail_simulation(
        self,
        agent_id: str,
        reason: str = "",
        policy: Any = None,
    ) -> ThirdPartyAgent:
        """Mark the simulation as failed.

        Requires explicit policy input for side-effect operations.
        """
        _require_policy(policy, "fail_simulation")
        agent = self.require_agent(agent_id)

        if agent.state == SimulationState.COMPLETED.value:
            raise SimulationError(f"Agent '{agent_id}' is already completed")

        agent._transition(SimulationState.FAILED, {"reason": reason})
        return agent

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize simulation state to a dict."""
        return {
            "agents": {aid: agent.to_dict() for aid, agent in self._agents.items()},
            "schema_version": SIMULATION_VERSION,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        peer_registry: PeerRegistry,
        instrument_registry: InstrumentRegistry,
        verifier_mesh: VerifierMesh,
        marketplace_publisher: Optional[MarketplacePublisher] = None,
    ) -> ThirdPartySimulation:
        """Deserialize simulation state from a dict."""
        sim = cls(
            peer_registry=peer_registry,
            instrument_registry=instrument_registry,
            verifier_mesh=verifier_mesh,
            marketplace_publisher=marketplace_publisher or MarketplacePublisher(),
        )
        for agent_id, agent_data in data.get("agents", {}).items():
            sim._agents[agent_id] = ThirdPartyAgent.from_dict(agent_data)
        return sim


# ---------------------------------------------------------------------------
# Convenience function: run a full simulation
# ---------------------------------------------------------------------------


def run_full_simulation(
    agent_id: str,
    display_name: str = "",
    endpoint: str = "",
    capabilities: Optional[list[str]] = None,
    conformance_level: str = ConformanceLevel.CORE.value,
    instrument_inputs: Optional[dict[str, dict[str, Any]]] = None,
    publish_artifacts: bool = True,
    capability_proof: Optional[dict[str, Any]] = None,
    policy: Any = None,
) -> ThirdPartySimulation:
    """
    Run a full simulation for a third-party agent.

    This convenience function executes the complete lifecycle:
    1. Create agent
    2. Join mesh
    3. Run conformance
    4. Register and execute instruments
    5. Publish artifacts (optional)

    Args:
        agent_id: The agent ID.
        display_name: Optional display name.
        endpoint: Optional endpoint.
        capabilities: Optional list of capabilities.
        conformance_level: Conformance level ('core', 'full', 'extended').
        instrument_inputs: Optional dict mapping instrument_id to input_data.
        publish_artifacts: Whether to publish artifacts after execution.
        capability_proof: Required proof for publishing.
        policy: Required policy for all side-effect operations.

    Returns:
        A ThirdPartySimulation with the completed agent.

    Raises:
        PolicyRequiredError: If policy is None.
        SimulationError: If any step fails.
    """
    _require_policy(policy, "run_full_simulation")

    # Create registries
    peer_registry = PeerRegistry(":memory:")
    instrument_registry = InstrumentRegistry(":memory:")
    verifier_mesh = VerifierMesh(":memory:")

    # Create simulation
    sim = ThirdPartySimulation(
        peer_registry=peer_registry,
        instrument_registry=instrument_registry,
        verifier_mesh=verifier_mesh,
    )

    # 1. Create agent
    sim.create_agent(
        agent_id=agent_id,
        display_name=display_name,
        endpoint=endpoint,
        capabilities=capabilities,
        policy=policy,
    )

    # 2. Join mesh
    sim.join_mesh(agent_id, policy=policy)

    # 3. Run conformance
    report = sim.run_conformance(agent_id, level=conformance_level, policy=policy)
    if report.failed > 0 or report.errors > 0:
        raise SimulationError(
            f"Conformance failed: {report.failed} failed, {report.errors} errors"
        )

    # 4. Register and execute instruments
    sim.register_reference_instruments(agent_id, policy=policy)

    if instrument_inputs:
        for instr_id, input_data in instrument_inputs.items():
            sim.execute_instrument(agent_id, instr_id, input_data, policy=policy)
    else:
        # Execute default instruments with sample inputs
        sim.execute_instrument(agent_id, "ref-instrument-echo-001", {"message": "hello"}, policy=policy)
        sim.execute_instrument(agent_id, "ref-instrument-reverse-001", {"text": "world"}, policy=policy)
        sim.execute_instrument(agent_id, "ref-instrument-count-tokens-001", {"text": "hello world"}, policy=policy)
        sim.execute_instrument(agent_id, "ref-instrument-validate-json-001", {
            "json_string": '{"valid": true}',
            "schema": {"type": "object", "properties": {"valid": {"type": "boolean"}}},
        }, policy=policy)
        sim.execute_instrument(agent_id, "ref-instrument-noop-001", {}, policy=policy)

    # 5. Publish artifacts (optional)
    if publish_artifacts:
        if capability_proof is None:
            raise PolicyRequiredError(
                "Publishing artifacts requires explicit capability proof. "
                "Pass a non-None dict to proceed."
            )
        sim.publish_instrument_artifact(
            agent_id=agent_id,
            name=f"{agent_id}-echo",
            version="1.0.0",
            description="Echo instrument published by simulation",
            content_ref="ai://instrument/echo-001",
            capability_proof=capability_proof,
            policy=policy,
        )

    # Complete simulation
    sim.complete_simulation(agent_id, policy=policy)

    return sim
