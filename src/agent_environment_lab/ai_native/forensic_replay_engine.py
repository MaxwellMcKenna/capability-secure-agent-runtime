"""
Forensic Replay Engine for the AI-native substrate.

Replays incidents by mission, object, actor, capability, proof, route,
memory, market, or time range. Provides explicit state transitions,
capability-gated access, and deterministic result reconstruction
for inspection, replay, and verification.

Modeled state transitions for a replay request:
    pending -> authorized -> executing -> completed
    pending -> authorized -> executing -> failed
    pending -> denied
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPLAY_ACTION_KIND = "forensic:replay"

VALID_REPLAY_FILTER_KEYS = frozenset({
    "mission_id",
    "object_ref",
    "actor_id",
    "capability_id",
    "proof_id",
    "route_id",
    "memory_id",
    "market_listing_id",
    "time_start",
    "time_end",
})

# Valid state transitions for ReplayRequest
_TRANSITIONS: Dict[str, frozenset[str]] = {
    "pending": frozenset({"authorized", "denied"}),
    "authorized": frozenset({"executing", "denied"}),
    "executing": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "denied": frozenset(),
    "failed": frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ForensicReplayError(Exception):
    """Base exception for forensic replay errors."""
    pass


class InvalidReplayFilterError(ForensicReplayError):
    """Raised when an invalid replay filter key is provided."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"Invalid replay filter key: {key!r}")


class InvalidReplayStateTransitionError(ForensicReplayError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from '{current}' to '{target}'")


class ReplayAuthorizationError(ForensicReplayError):
    """Raised when replay is denied due to missing or insufficient authority."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Replay authorization denied: {reason}")


class ReplayExecutionError(ForensicReplayError):
    """Raised when replay execution fails."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Replay execution failed: {reason}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_filters(filters: Dict[str, Any]) -> None:
    """Validate that all filter keys are recognized."""
    for key in filters:
        if key not in VALID_REPLAY_FILTER_KEYS:
            raise InvalidReplayFilterError(key)


def _transition(request: ReplayRequest, new_state: str) -> None:
    allowed = _TRANSITIONS.get(request.state, frozenset())
    if new_state not in allowed:
        raise InvalidReplayStateTransitionError(request.state, new_state)
    request.state = new_state


def _safe_transition(request: ReplayRequest, new_state: str) -> None:
    try:
        _transition(request, new_state)
    except InvalidReplayStateTransitionError:
        pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ReplayRequest:
    """A request to replay forensic incidents.

    Lifecycle states:
        pending -> authorized -> executing -> completed/failed
        pending -> denied
        authorized -> denied
    """
    request_id: str = ""
    filters: Dict[str, Any] = field(default_factory=dict)
    policy_ref: str = ""  # grant_id for capability check
    requester: str = ""
    state: str = "pending"
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        _validate_filters(self.filters)


@dataclass
class ReplayResult:
    """Result of a forensic replay request.

    Contains the reconstructed incidents, summary metadata, and status.
    """
    request_id: str = ""
    status: str = ""  # completed, denied, failed
    events: List[Dict[str, Any]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    executed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.executed_at:
            self.executed_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str, sort_keys=True)


# ---------------------------------------------------------------------------
# ForensicReplayEngine
# ---------------------------------------------------------------------------


class ForensicReplayEngine:
    """Capability-gated forensic replay engine.

    Queries the CausalLedger (and optional auxiliary stores) to reconstruct
    incidents filtered by mission, object, actor, capability, proof, route,
    memory, market, or time range.

    All access requires an explicit capability grant provided via policy_ref.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        wallet: CapabilityWallet,
        *,
        market_store: Any = None,
        contract_store: Any = None,
        proofs: Optional[List[Any]] = None,
    ) -> None:
        self._ledger = ledger
        self._wallet = wallet
        self._market_store = market_store
        self._contract_store = contract_store
        self._proofs = proofs or []

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def _authorize(self, request: ReplayRequest) -> None:
        """Authorize the replay request using the capability wallet.

        Raises ReplayAuthorizationError if not authorized.
        """
        if not request.policy_ref:
            raise ReplayAuthorizationError("Missing policy_ref")

        try:
            grant = self._wallet.require(request.policy_ref)
        except KeyError:
            raise ReplayAuthorizationError(
                f"Grant not found: {request.policy_ref}"
            )

        action = Action(
            kind=REPLAY_ACTION_KIND,
            target_id="forensic_replay",
            params={"filters": request.filters},
        )
        decision = self._wallet.authorize_action(
            grant_id=request.policy_ref,
            action=action,
            adapter_name="forensic_replay",
        )
        if not decision.allowed:
            raise ReplayAuthorizationError(
                f"Authorization denied: {decision.reason}"
            )

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def _apply_filters(
        self,
        events: List[CausalEvent],
        filters: Dict[str, Any],
    ) -> List[CausalEvent]:
        """Apply filters to a list of causal events.

        Supported filters:
            - mission_id (matches intent_id)
            - object_ref
            - actor_id
            - capability_id (searches evidence and metadata)
            - proof_id (searches evidence and metadata)
            - route_id (searches evidence and metadata)
            - memory_id (searches evidence and metadata)
            - market_listing_id (searches evidence and metadata)
            - time_start (ISO timestamp, inclusive)
            - time_end (ISO timestamp, inclusive)
        """
        result = events

        if "mission_id" in filters:
            mission_id = str(filters["mission_id"])
            result = [e for e in result if e.intent_id == mission_id]

        if "object_ref" in filters:
            obj_ref = str(filters["object_ref"])
            result = [e for e in result if e.object_ref == obj_ref]

        if "actor_id" in filters:
            actor_id = str(filters["actor_id"])
            result = [e for e in result if e.actor_id == actor_id]

        # For ids that may appear in evidence or metadata, search broadly
        for key in (
            "capability_id",
            "proof_id",
            "route_id",
            "memory_id",
            "market_listing_id",
        ):
            if key in filters:
                value = str(filters[key])
                result = [
                    e for e in result
                    if _event_contains(e, key, value)
                ]

        if "time_start" in filters:
            ts_start = str(filters["time_start"])
            result = [e for e in result if e.created_at >= ts_start]

        if "time_end" in filters:
            ts_end = str(filters["time_end"])
            result = [e for e in result if e.created_at <= ts_end]

        return result

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------

    def replay(self, request: ReplayRequest) -> ReplayResult:
        """Execute a forensic replay request.

        Transitions the request through its lifecycle and returns a
        ReplayResult with reconstructed incidents and summary.

        Args:
            request: The replay request with filters, policy_ref, and requester.

        Returns:
            A ReplayResult with events, summary, and status.

        Raises:
            InvalidReplayFilterError: If filters contain unknown keys.
            ReplayAuthorizationError: If not authorized.
        """
        try:
            # Transition to authorized and check capability
            _transition(request, "authorized")
            self._authorize(request)

            # Transition to executing
            _transition(request, "executing")

            # Fetch all events from the ledger
            all_events = self._ledger.replay()

            # Apply filters
            filtered_events = self._apply_filters(all_events, request.filters)

            # Build result events as dicts
            result_events = [asdict(e) for e in filtered_events]

            # Build summary
            summary = self._build_summary(filtered_events, request.filters)

            _transition(request, "completed")
            return ReplayResult(
                request_id=request.request_id,
                status="completed",
                events=result_events,
                summary=summary,
                metadata=request.metadata,
            )

        except (InvalidReplayFilterError, ReplayAuthorizationError) as e:
            if request.state == "pending":
                _safe_transition(request, "denied")
            elif request.state == "authorized":
                _safe_transition(request, "denied")
            return ReplayResult(
                request_id=request.request_id,
                status="denied" if isinstance(e, ReplayAuthorizationError) else "failed",
                error=str(e),
                summary={"reason": str(e)},
                metadata=request.metadata,
            )
        except Exception as e:
            _safe_transition(request, "failed")
            return ReplayResult(
                request_id=request.request_id,
                status="failed",
                error=str(e),
                summary={"reason": str(e)},
                metadata=request.metadata,
            )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _build_summary(
        self,
        events: List[CausalEvent],
        filters: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build a summary of the replay results."""
        total = len(events)
        passed_count = sum(1 for e in events if e.passed is True)
        failed_count = sum(1 for e in events if e.passed is False)
        unknown_count = sum(1 for e in events if e.passed is None)

        actor_ids: List[str] = sorted(
            set(e.actor_id for e in events if e.actor_id)
        )
        intent_ids: List[str] = sorted(
            set(e.intent_id for e in events if e.intent_id)
        )
        event_types: List[str] = sorted(
            set(e.event_type for e in events if e.event_type)
        )
        authority_refs: List[str] = sorted(
            set(e.authority_ref for e in events if e.authority_ref)
        )
        object_refs: List[str] = sorted(
            set(e.object_ref for e in events if e.object_ref)
        )

        time_min = ""
        time_max = ""
        if events:
            timestamps = [e.created_at for e in events if e.created_at]
            if timestamps:
                time_min = min(timestamps)
                time_max = max(timestamps)

        return {
            "total_events": total,
            "passed_count": passed_count,
            "failed_count": failed_count,
            "unknown_count": unknown_count,
            "actor_ids": actor_ids,
            "intent_ids": intent_ids,
            "event_types": event_types,
            "authority_refs": authority_refs,
            "object_refs": object_refs,
            "time_min": time_min,
            "time_max": time_max,
            "filters_applied": dict(filters),
        }


# ---------------------------------------------------------------------------
# Filter helpers
# ---------------------------------------------------------------------------


def _event_contains(
    event: CausalEvent,
    filter_key: str,
    filter_value: str,
) -> bool:
    """Check if an event contains a specific filter value.

    Searches in:
        - event.evidence (dict values)
        - event.metadata (dict values)
        - event.event_id (exact match)
        - event.authority_ref (contains match)
    """
    # Check event_id
    if event.event_id == filter_value:
        return True

    # Check authority_ref contains the value
    if filter_value in event.authority_ref:
        return True

    # Check evidence dict
    if _dict_contains_value(event.evidence, filter_value):
        return True

    # Check metadata dict
    if _dict_contains_value(event.metadata, filter_value):
        return True

    return False


def _dict_contains_value(d: Dict[str, Any], value: str) -> bool:
    """Recursively check if a dict contains a specific string value."""
    for v in d.values():
        if isinstance(v, str) and value in v:
            return True
        if isinstance(v, dict) and _dict_contains_value(v, value):
            return True
        if isinstance(v, list):
            for item in v:
                if isinstance(item, str) and value in item:
                    return True
                if isinstance(item, dict) and _dict_contains_value(item, value):
                    return True
    return False
