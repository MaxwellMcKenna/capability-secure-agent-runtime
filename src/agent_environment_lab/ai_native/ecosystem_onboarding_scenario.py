"""
Ecosystem onboarding scenario.

Simulates an outside implementer publishing an agent, passing conformance,
joining a mesh, and earning reputation. Models explicit state transitions
and requires policy inputs for all side‑effecting operations.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    create_card,
    verify_card,
    PeerRegistry,
)
from agent_environment_lab.ai_native.conformance_runner import (
    ConformanceRunner,
    ConformanceLevel,
    ConformanceReport,
)
from agent_environment_lab.ai_native.third_party_package_manifest import (
    sample_manifest,
    verify_manifest_full,
    ThirdPartyPackageManifest,
)
from agent_environment_lab.ai_native.reputation import (
    ReputationRecord,
    ReputationLedger,
)
from agent_environment_lab.ai_native.reference_adapter_interface import (
    PolicyInput,
    PolicyRequiredError,
    AuthorizationError,
)


# ---------------------------------------------------------------------------
# Onboarding state machine
# ---------------------------------------------------------------------------

class OnboardingState(Enum):
    """States an external implementer passes through."""
    UNINITIALIZED = "uninitialized"
    AGENT_CARD_CREATED = "agent_card_created"
    AGENT_CARD_PUBLISHED = "agent_card_published"
    CONFORMANCE_PASSED = "conformance_passed"
    MESH_JOINED = "mesh_joined"
    REPUTATION_EARNED = "reputation_earned"
    DENIED = "denied"


# Valid linear transitions (including to DENIED from any state if policy fails)
_VALID_TRANSITIONS: Dict[OnboardingState, set[OnboardingState]] = {
    OnboardingState.UNINITIALIZED: {OnboardingState.AGENT_CARD_CREATED, OnboardingState.DENIED},
    OnboardingState.AGENT_CARD_CREATED: {OnboardingState.AGENT_CARD_PUBLISHED, OnboardingState.DENIED},
    OnboardingState.AGENT_CARD_PUBLISHED: {OnboardingState.CONFORMANCE_PASSED, OnboardingState.DENIED},
    OnboardingState.CONFORMANCE_PASSED: {OnboardingState.MESH_JOINED, OnboardingState.DENIED},
    OnboardingState.MESH_JOINED: {OnboardingState.REPUTATION_EARNED, OnboardingState.DENIED},
    OnboardingState.REPUTATION_EARNED: set(),
    OnboardingState.DENIED: set(),
}


def _require_state(current: OnboardingState, target: OnboardingState) -> None:
    if target not in _VALID_TRANSITIONS.get(current, set()):
        raise InvalidOnboardingTransitionError(
            f"Cannot move from {current.value} to {target.value}"
        )


def _require_policy(policy: Optional[PolicyInput]) -> None:
    if policy is None:
        raise PolicyRequiredError("A PolicyInput is required")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class OnboardingError(Exception):
    """Base for onboarding errors."""


class InvalidOnboardingTransitionError(OnboardingError):
    """Raised when an invalid state transition is attempted."""


# ---------------------------------------------------------------------------
# Serialisable onboarding state record
# ---------------------------------------------------------------------------


@dataclass
class OnboardingRecord:
    """Full snapshot of an onboarding scenario."""
    scenario_id: str
    state: str
    agent_card: Optional[AgentCard] = None
    peer_registry_data: Optional[Dict[str, Any]] = None
    reputation_ledger_scores: Dict[str, float] = field(default_factory=dict)
    conformance_report: Optional[ConformanceReport] = None
    manifest: Optional[ThirdPartyPackageManifest] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "scenario_id": self.scenario_id,
            "state": self.state,
            "agent_card": self.agent_card.to_dict() if self.agent_card else None,
            "reputation_scores": dict(self.reputation_ledger_scores),
            "conformance_report": self.conformance_report.to_dict() if self.conformance_report else None,
            "manifest": self.manifest.to_dict() if self.manifest else None,
            "events": list(self.events),
            "metadata": self.metadata,
        }
        if self.peer_registry_data is not None:
            d["peer_registry"] = self.peer_registry_data
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OnboardingRecord:
        from agent_environment_lab.ai_native.peer_discovery import card_from_dict
        card_data = data.get("agent_card")
        card = card_from_dict(card_data) if card_data else None

        report_data = data.get("conformance_report")
        report = ConformanceReport.from_dict(report_data) if report_data else None

        manifest_data = data.get("manifest")
        manifest = ThirdPartyPackageManifest.from_dict(manifest_data) if manifest_data else None

        return cls(
            scenario_id=data["scenario_id"],
            state=data["state"],
            agent_card=card,
            peer_registry_data=data.get("peer_registry"),
            reputation_ledger_scores=data.get("reputation_scores", {}),
            conformance_report=report,
            manifest=manifest,
            events=data.get("events", []),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Onboarding scenario manager
# ---------------------------------------------------------------------------


class EcosystemOnboardingScenario:
    """
    Orchestrates the ecosystem onboarding flow for an outside implementer.

    Requires a policy input for every step that changes state.  All
    state transitions are recorded as events for later inspection and verification.
    """

    def __init__(self) -> None:
        self._scenario_id: str = str(uuid.uuid4())
        self._state: OnboardingState = OnboardingState.UNINITIALIZED
        self._agent_card: Optional[AgentCard] = None
        self._peer_registry: PeerRegistry = PeerRegistry()
        self._reputation_ledger: ReputationLedger = ReputationLedger()
        self._conformance_report: Optional[ConformanceReport] = None
        self._manifest: Optional[ThirdPartyPackageManifest] = None
        self._events: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # State transition helpers
    # ------------------------------------------------------------------

    def _advance(self, new_state: OnboardingState, event: Dict[str, Any]) -> None:
        _require_state(self._state, new_state)
        self._state = new_state
        self._events.append(event)

    def _fail(self, reason: str) -> None:
        self._advance(OnboardingState.DENIED, {
            "from": self._state.value,
            "to": OnboardingState.DENIED.value,
            "reason": reason,
        })

    # ------------------------------------------------------------------
    # Onboarding steps
    # ------------------------------------------------------------------

    @property
    def current_state(self) -> OnboardingState:
        return self._state

    def create_agent_card(
        self,
        agent_id: str,
        display_name: str,
        endpoint: str,
        capabilities: Optional[List[str]] = None,
        public_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Create a signed agent card (does NOT require a policy)."""
        if self._state != OnboardingState.UNINITIALIZED:
            raise InvalidOnboardingTransitionError(
                f"Card creation only allowed from UNINITIALIZED, current is {self._state.value}"
            )
        self._agent_card = create_card(
            agent_id=agent_id,
            display_name=display_name,
            endpoint=endpoint,
            capabilities=capabilities or [],
            public_metadata=public_metadata or {},
        )
        self._advance(
            OnboardingState.AGENT_CARD_CREATED,
            {"action": "card_created", "agent_id": self._agent_card.agent_id},
        )

    def publish_card(self, policy: PolicyInput) -> None:
        """Publish the agent card to the mesh registry. Requires policy."""
        _require_policy(policy)
        if self._state != OnboardingState.AGENT_CARD_CREATED:
            raise InvalidOnboardingTransitionError(
                f"Publish only allowed from AGENT_CARD_CREATED, current is {self._state.value}"
            )
        if self._agent_card is None:
            raise OnboardingError("No agent card created")
        self._peer_registry.publish_card(self._agent_card)
        self._advance(
            OnboardingState.AGENT_CARD_PUBLISHED,
            {"action": "card_published", "agent_id": self._agent_card.agent_id},
        )

    def run_conformance(self, policy: PolicyInput) -> None:
        """Run conformance checks and record the result. Requires policy."""
        _require_policy(policy)
        if self._state != OnboardingState.AGENT_CARD_PUBLISHED:
            raise InvalidOnboardingTransitionError(
                f"Conformance only allowed from AGENT_CARD_PUBLISHED, current is {self._state.value}"
            )
        # Create a representative manifest and run verifications
        manifest = sample_manifest()
        verification = verify_manifest_full(manifest)
        if not verification["passed"]:
            self._fail("Conformance verification failed")
            return

        # Run the protocol conformance runner at core level
        runner = ConformanceRunner(level=ConformanceLevel.CORE.value)
        report = runner.run()
        if report.failed > 0 or report.errors > 0:
            self._fail("Conformance runner found failures or errors")
            return

        self._conformance_report = report
        self._manifest = manifest
        self._advance(
            OnboardingState.CONFORMANCE_PASSED,
            {"action": "conformance_passed", "report_id": report.report_id},
        )

    def join_mesh(self, policy: PolicyInput) -> None:
        """Join the mesh by initialising reputation. Requires policy."""
        _require_policy(policy)
        if self._state != OnboardingState.CONFORMANCE_PASSED:
            raise InvalidOnboardingTransitionError(
                f"Join mesh only allowed from CONFORMANCE_PASSED, current is {self._state.value}"
            )
        if self._agent_card is None:
            raise OnboardingError("Agent card must exist")
        # Add a base reputation record signifying mesh membership
        self._reputation_ledger.add_record(ReputationRecord(
            agent_id=self._agent_card.agent_id,
            score=1.0,  # initial trust
            event="mesh_joined",
        ))
        self._advance(
            OnboardingState.MESH_JOINED,
            {"action": "mesh_joined", "agent_id": self._agent_card.agent_id},
        )

    def earn_reputation(self, policy: PolicyInput, task_count: int = 1) -> None:
        """Earn reputation by completing tasks. Requires policy."""
        _require_policy(policy)
        if self._state != OnboardingState.MESH_JOINED:
            raise InvalidOnboardingTransitionError(
                f"Earn reputation only allowed from MESH_JOINED, current is {self._state.value}"
            )
        if self._agent_card is None:
            raise OnboardingError("Agent card must exist")
        for i in range(task_count):
            self._reputation_ledger.add_record(ReputationRecord(
                agent_id=self._agent_card.agent_id,
                score=1.0,
                event=f"task_completed_{i}",
            ))
        self._advance(
            OnboardingState.REPUTATION_EARNED,
            {"action": "reputation_earned", "tasks_completed": task_count},
        )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_record(self) -> OnboardingRecord:
        """Export the current scenario state as a serialisable record."""
        # Build a copy of peer registry data (simple export)
        peer_data: Dict[str, Any] = {}
        try:
            cards = self._peer_registry.list_cards()
            peer_data["cards"] = [card.to_dict() for card in cards]
        except Exception:
            peer_data = {}

        scores: Dict[str, float] = {}
        if self._agent_card:
            scores[self._agent_card.agent_id] = self._reputation_ledger.score(self._agent_card.agent_id)

        return OnboardingRecord(
            scenario_id=self._scenario_id,
            state=self._state.value,
            agent_card=self._agent_card,
            peer_registry_data=peer_data,
            reputation_ledger_scores=scores,
            conformance_report=self._conformance_report,
            manifest=self._manifest,
            events=list(self._events),
            metadata={"scenario_id": self._scenario_id},
        )

    @classmethod
    def from_record(cls, record: OnboardingRecord) -> EcosystemOnboardingScenario:
        """Reconstruct a scenario from a previously saved record (best effort)."""
        instance = cls()
        instance._scenario_id = record.scenario_id
        instance._state = OnboardingState(record.state)
        instance._agent_card = record.agent_card
        instance._conformance_report = record.conformance_report
        instance._manifest = record.manifest
        instance._events = list(record.events)

        # Rebuild peer registry from saved data if present
        if record.agent_card and record.peer_registry_data:
            # Re-import the card (the registry will verify signature)
            instance._peer_registry.import_card(record.agent_card)

        # Rebuild reputation ledger (simplified: just add scores)
        # We cannot replay exact records without more data; we skip detailed restore.
        instance._reputation_ledger = ReputationLedger()
        for agent, score in record.reputation_ledger_scores.items():
            instance._reputation_ledger.add_record(ReputationRecord(
                agent_id=agent, score=score, event="reconstituted",
            ))

        return instance


__all__ = [
    "EcosystemOnboardingScenario",
    "OnboardingState",
    "OnboardingRecord",
    "InvalidOnboardingTransitionError",
    "OnboardingError",
]
