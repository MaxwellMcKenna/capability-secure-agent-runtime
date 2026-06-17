"""
Reference Agent: minimal compliant agent implementation for the AI-native substrate.

Provides a simple agent that can:
- Hold an identity and capability wallet
- Send and receive signed envelopes via AgentPort
- Execute a basic goal loop with state transitions
- Produce proofs for completed work

This is a reference implementation that third parties can use to understand
the expected behavior of an AI-native agent.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.agent_port import AgentPort, SignedEnvelope
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof, Evidence, VerifierResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReferenceAgentError(Exception):
    """Base exception for reference agent errors."""
    pass


class InvalidStateTransitionError(ReferenceAgentError):
    """Raised when an invalid state transition is attempted."""
    pass


class UnauthorizedActionError(ReferenceAgentError):
    """Raised when an action is not authorized by the capability wallet."""
    pass


class MissingCapabilityError(ReferenceAgentError):
    """Raised when a required capability is missing."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AgentState(Enum):
    """Possible states of a reference agent."""
    IDLE = "idle"
    WORKING = "working"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    SUSPENDED = "suspended"


class GoalState(Enum):
    """Possible states of a goal."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    VERIFYING = "verifying"
    ACHIEVED = "achieved"
    FAILED = "failed"
    ABANDONED = "abandoned"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_AGENT_TRANSITIONS: dict[AgentState, set[AgentState]] = {
    AgentState.IDLE: {AgentState.WORKING, AgentState.SUSPENDED},
    AgentState.WORKING: {AgentState.VERIFYING, AgentState.FAILED, AgentState.SUSPENDED},
    AgentState.VERIFYING: {AgentState.COMPLETED, AgentState.FAILED, AgentState.WORKING},
    AgentState.COMPLETED: {AgentState.IDLE, AgentState.SUSPENDED},
    AgentState.FAILED: {AgentState.IDLE, AgentState.SUSPENDED},
    AgentState.SUSPENDED: {AgentState.IDLE, AgentState.WORKING},
}

_VALID_GOAL_TRANSITIONS: dict[GoalState, set[GoalState]] = {
    GoalState.PENDING: {GoalState.IN_PROGRESS, GoalState.ABANDONED},
    GoalState.IN_PROGRESS: {GoalState.VERIFYING, GoalState.FAILED, GoalState.ABANDONED},
    GoalState.VERIFYING: {GoalState.ACHIEVED, GoalState.FAILED, GoalState.IN_PROGRESS},
    GoalState.ACHIEVED: {GoalState.ABANDONED},
    GoalState.FAILED: {GoalState.ABANDONED, GoalState.PENDING},
    GoalState.ABANDONED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Goal:
    """A goal for the reference agent to pursue."""
    goal_id: str = ""
    description: str = ""
    state: str = GoalState.PENDING.value
    priority: int = 0
    required_capabilities: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    proof_refs: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.goal_id:
            self.goal_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def _transition(self, new_state: GoalState) -> None:
        current = GoalState(self.state)
        if new_state not in _VALID_GOAL_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition goal from {current.value} to {new_state.value}"
            )
        self.state = new_state.value
        self.updated_at = _now_iso()

    def start(self) -> None:
        """Transition from PENDING to IN_PROGRESS."""
        self._transition(GoalState.IN_PROGRESS)

    def mark_verifying(self) -> None:
        """Transition from IN_PROGRESS to VERIFYING."""
        self._transition(GoalState.VERIFYING)

    def mark_achieved(self) -> None:
        """Transition from VERIFYING to ACHIEVED."""
        self._transition(GoalState.ACHIEVED)

    def mark_failed(self) -> None:
        """Transition from IN_PROGRESS or VERIFYING to FAILED."""
        self._transition(GoalState.FAILED)

    def abandon(self) -> None:
        """Transition from any non-ABANDONED state to ABANDONED."""
        self._transition(GoalState.ABANDONED)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Goal:
        return cls(**data)


@dataclass
class AgentLogEntry:
    """A log entry for agent activity."""
    entry_id: str = ""
    agent_id: str = ""
    event_type: str = ""
    description: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.entry_id:
            self.entry_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentLogEntry:
        return cls(**data)


# ---------------------------------------------------------------------------
# ReferenceAgent
# ---------------------------------------------------------------------------


class ReferenceAgent:
    """
    Minimal compliant agent implementation for the AI-native substrate.

    This agent:
    - Holds an identity (agent_id) and a CapabilityWallet
    - Communicates via AgentPort
    - Manages goals with explicit state transitions
    - Produces proofs for completed work
    - Logs all activity for audit/inspection
    - Requires explicit capability grants for actions
    """

    def __init__(
        self,
        agent_id: str,
        agent_port: AgentPort,
        wallet: Optional[CapabilityWallet] = None,
    ) -> None:
        self.agent_id = agent_id
        self._agent_port = agent_port
        self._wallet = wallet or CapabilityWallet(owner_id=agent_id)
        self._state: str = AgentState.IDLE.value
        self._goals: dict[str, Goal] = {}
        self._proofs: dict[str, Proof] = {}
        self._log: list[AgentLogEntry] = []
        self._current_goal_id: Optional[str] = None

        self._log_event("agent.created", f"Agent {agent_id} created")

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    def _transition_agent_state(self, new_state: AgentState) -> None:
        current = AgentState(self._state)
        if new_state not in _VALID_AGENT_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition agent from {current.value} to {new_state.value}"
            )
        old_state = self._state
        self._state = new_state.value
        self._log_event(
            "agent.state_transition",
            f"Agent state changed from {old_state} to {new_state.value}",
            {"old_state": old_state, "new_state": new_state.value},
        )

    def start_working(self) -> None:
        """Transition agent from IDLE to WORKING."""
        self._transition_agent_state(AgentState.WORKING)

    def start_verifying(self) -> None:
        """Transition agent from WORKING to VERIFYING."""
        self._transition_agent_state(AgentState.VERIFYING)

    def mark_completed(self) -> None:
        """Transition agent from VERIFYING to COMPLETED."""
        self._transition_agent_state(AgentState.COMPLETED)

    def mark_failed(self) -> None:
        """Transition agent from WORKING or VERIFYING to FAILED."""
        self._transition_agent_state(AgentState.FAILED)

    def suspend(self) -> None:
        """Transition agent to SUSPENDED from any allowed state."""
        self._transition_agent_state(AgentState.SUSPENDED)

    def resume(self) -> None:
        """Transition agent from SUSPENDED to IDLE."""
        self._transition_agent_state(AgentState.IDLE)

    # ------------------------------------------------------------------
    # Goal management
    # ------------------------------------------------------------------

    def add_goal(self, goal: Goal) -> str:
        """Add a goal to the agent's queue.

        Requires the 'goal:add' capability.
        """
        self._require_capability("goal:add")
        if goal.goal_id in self._goals:
            raise ValueError(f"Goal {goal.goal_id} already exists")
        self._goals[goal.goal_id] = goal
        self._log_event(
            "goal.added",
            f"Goal {goal.goal_id} added: {goal.description}",
            {"goal_id": goal.goal_id, "description": goal.description},
        )
        return goal.goal_id

    def get_goal(self, goal_id: str) -> Optional[Goal]:
        """Get a goal by ID."""
        return self._goals.get(goal_id)

    def list_goals(self) -> list[Goal]:
        """List all goals."""
        return list(self._goals.values())

    def list_goals_by_state(self, state: str) -> list[Goal]:
        """List goals filtered by state."""
        return [g for g in self._goals.values() if g.state == state]

    def execute_goal(self, goal_id: str) -> None:
        """Execute a goal: transition through WORKING -> VERIFYING -> COMPLETED.

        Requires the 'goal:execute' capability.
        The goal must be in PENDING state.
        """
        self._require_capability("goal:execute")
        goal = self._get_goal_or_raise(goal_id)
        if goal.state != GoalState.PENDING.value:
            raise InvalidStateTransitionError(
                f"Cannot execute goal in state {goal.state}; must be pending"
            )

        # Check required capabilities
        for cap in goal.required_capabilities:
            if not self._wallet.has_grant(cap):
                raise MissingCapabilityError(f"Missing required capability: {cap}")

        self.start_working()
        goal.start()
        self._current_goal_id = goal_id

        # Simulate work (in a real agent, this would be the actual work logic)
        self._log_event(
            "goal.execution_started",
            f"Started executing goal {goal_id}",
            {"goal_id": goal_id},
        )

        # Transition to verifying
        self.start_verifying()
        goal.mark_verifying()

        # Create proof for the work
        proof = self._create_goal_proof(goal)
        goal.proof_refs.append(proof.proof_id)

        # Mark as completed
        goal.mark_achieved()
        self.mark_completed()
        self._current_goal_id = None

        self._log_event(
            "goal.execution_completed",
            f"Goal {goal_id} completed successfully",
            {"goal_id": goal_id, "proof_id": proof.proof_id},
        )

    def fail_goal(self, goal_id: str, reason: str = "") -> None:
        """Mark a goal as failed.

        Requires the 'goal:fail' capability.
        """
        self._require_capability("goal:fail")
        goal = self._get_goal_or_raise(goal_id)
        goal.mark_failed()
        self.mark_failed()
        self._current_goal_id = None
        self._log_event(
            "goal.failed",
            f"Goal {goal_id} failed: {reason}",
            {"goal_id": goal_id, "reason": reason},
        )

    def abandon_goal(self, goal_id: str) -> None:
        """Abandon a goal.

        Requires the 'goal:abandon' capability.
        """
        self._require_capability("goal:abandon")
        goal = self._get_goal_or_raise(goal_id)
        goal.abandon()
        self._log_event(
            "goal.abandoned",
            f"Goal {goal_id} abandoned",
            {"goal_id": goal_id},
        )

    # ------------------------------------------------------------------
    # Proof management
    # ------------------------------------------------------------------

    def _create_goal_proof(self, goal: Goal) -> Proof:
        """Create a proof for a completed goal."""
        proof = create_proof(
            claim=f"Goal {goal.goal_id} completed: {goal.description}",
            scope_kind="commit",
            metadata={
                "agent_id": self.agent_id,
                "goal_id": goal.goal_id,
                "goal_state": goal.state,
            },
        )
        proof.start_verification()

        # Add evidence
        evidence = Evidence(
            description="Goal execution evidence",
            data={
                "goal_id": goal.goal_id,
                "description": goal.description,
                "context": goal.context,
                "agent_state": self._state,
            },
            source=self.agent_id,
        )
        proof.add_evidence(evidence)

        # Add verifier result
        vr = VerifierResult(
            verifier_id="reference_agent",
            passed=True,
            confidence=1.0,
            details={"method": "self_attestation"},
        )
        proof.add_verifier_result(vr)

        proof.mark_passed()
        self._proofs[proof.proof_id] = proof

        self._log_event(
            "proof.created",
            f"Proof {proof.proof_id} created for goal {goal.goal_id}",
            {"proof_id": proof.proof_id, "goal_id": goal.goal_id},
        )

        return proof

    def get_proof(self, proof_id: str) -> Optional[Proof]:
        """Get a proof by ID."""
        return self._proofs.get(proof_id)

    def list_proofs(self) -> list[Proof]:
        """List all proofs."""
        return list(self._proofs.values())

    # ------------------------------------------------------------------
    # Communication
    # ------------------------------------------------------------------

    def send_message(
        self,
        recipient_id: str,
        message_type: str,
        payload: dict[str, Any],
    ) -> SignedEnvelope:
        """Send a signed message to another agent.

        Requires the 'agent:send' capability.
        """
        self._require_capability("agent:send")
        envelope = self._agent_port.send(
            sender_id=self.agent_id,
            recipient_id=recipient_id,
            message_type=message_type,
            payload=payload,
        )
        self._log_event(
            "message.sent",
            f"Message sent to {recipient_id}",
            {
                "recipient_id": recipient_id,
                "message_type": message_type,
                "envelope_id": envelope.envelope_id,
            },
        )
        return envelope

    def receive_messages(self) -> list[SignedEnvelope]:
        """Receive and verify messages.

        Requires the 'agent:receive' capability.
        """
        self._require_capability("agent:receive")
        envelopes = self._agent_port.receive_verified(self.agent_id)
        for env in envelopes:
            self._log_event(
                "message.received",
                f"Message received from {env.sender_id}",
                {
                    "sender_id": env.sender_id,
                    "message_type": env.message_type,
                    "envelope_id": env.envelope_id,
                },
            )
        return envelopes

    # ------------------------------------------------------------------
    # Capability wallet
    # ------------------------------------------------------------------

    @property
    def wallet(self) -> CapabilityWallet:
        return self._wallet

    def add_capability(self, grant: WalletGrant) -> None:
        """Add a capability grant to the wallet.

        Requires the 'wallet:add' capability.
        """
        self._require_capability("wallet:add")
        self._wallet.add_grant(grant)
        self._log_event(
            "capability.added",
            f"Capability {grant.capability_id} added",
            {"capability_id": grant.capability_id, "target": grant.target},
        )

    def has_capability(self, capability_id: str) -> bool:
        """Check if the agent has a specific capability."""
        return self._wallet.has_grant(capability_id)

    def list_capabilities(self) -> list[WalletGrant]:
        """List all capability grants."""
        return self._wallet.list_grants()

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def get_log(self) -> list[AgentLogEntry]:
        """Get all log entries."""
        return list(self._log)

    def get_log_by_event_type(self, event_type: str) -> list[AgentLogEntry]:
        """Get log entries filtered by event type."""
        return [entry for entry in self._log if entry.event_type == event_type]

    def _log_event(
        self,
        event_type: str,
        description: str,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        """Add a log entry."""
        entry = AgentLogEntry(
            agent_id=self.agent_id,
            event_type=event_type,
            description=description,
            data=data or {},
        )
        self._log.append(entry)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the agent state to a dict."""
        return {
            "agent_id": self.agent_id,
            "state": self._state,
            "current_goal_id": self._current_goal_id,
            "goals": [g.to_dict() for g in self._goals.values()],
            "proofs": [p.to_dict() for p in self._proofs.values()],
            "log": [entry.to_dict() for entry in self._log],
            "wallet": self._wallet.to_dict() if hasattr(self._wallet, 'to_dict') else {},
            "schema_version": SCHEMA_VERSION,
        }

    def to_json(self) -> str:
        """Serialize the agent state to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, default=str)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_goal_or_raise(self, goal_id: str) -> Goal:
        """Get a goal or raise an error."""
        goal = self._goals.get(goal_id)
        if goal is None:
            raise ValueError(f"Goal {goal_id} not found")
        return goal

    def _require_capability(self, capability_id: str) -> None:
        """Check that the agent has the required capability.

        If the wallet has no grants at all, we allow the action (open mode).
        If the wallet has grants, we require the specific capability.
        """
        grants = self._wallet.list_grants()
        if not grants:
            # Open mode: no capabilities required
            return
        if not self._wallet.has_grant(capability_id):
            raise UnauthorizedActionError(
                f"Missing required capability: {capability_id}"
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def create_reference_agent(
    agent_id: str,
    agent_port: AgentPort,
    wallet: Optional[CapabilityWallet] = None,
) -> ReferenceAgent:
    """Create a new reference agent with the given parameters."""
    return ReferenceAgent(
        agent_id=agent_id,
        agent_port=agent_port,
        wallet=wallet,
    )
