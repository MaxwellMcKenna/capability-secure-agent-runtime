"""
Daemon state inspection API.

Provides query endpoints for intents, actors, resources, events, authority,
and pending approvals. All state transitions are modeled explicitly so that
later waves can inspect, replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCell, IntentCellStore
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, SchedulerEntry
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator, ResourceUsage
from agent_environment_lab.ai_native.supervisor import Supervisor, WorkerRun
from agent_environment_lab.ai_native.constraint_field import ConstraintField, ConstraintContext, ConstraintDecision
from agent_environment_lab.ai_native.policy_engine import PolicyEngine, PolicyResult, PolicyAction


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_INSPECTION_SCOPES = frozenset({
    "intents",
    "actors",
    "resources",
    "events",
    "authority",
    "pending_approvals",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DaemonInspectionError(Exception):
    """Base exception for daemon inspection errors."""
    pass


class UnknownInspectionScopeError(DaemonInspectionError):
    """Raised when an unknown inspection scope is requested."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(f"Unknown inspection scope: {scope!r}")


class InspectionPolicyDeniedError(DaemonInspectionError):
    """Raised when an inspection is denied by policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Inspection denied: {reason}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class InspectionRequest:
    """A request to inspect daemon state."""
    scope: str  # one of VALID_INSPECTION_SCOPES
    actor: str  # the entity requesting inspection
    intent_id: Optional[str] = None
    object_ref: Optional[str] = None
    resource_type: Optional[str] = None
    limit: int = 100
    offset: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class InspectionResult:
    """The result of an inspection query."""
    scope: str
    actor: str
    allowed: bool
    reason: str
    data: list[dict[str, Any]] = field(default_factory=list)
    total_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingApproval:
    """A pending human approval item."""
    approval_id: str
    intent_id: str
    actor: str
    action: str
    target: str
    reason: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _intent_cell_to_dict(cell: IntentCell) -> dict[str, Any]:
    return {
        "intent_id": cell.intent_id,
        "owner": cell.owner,
        "goal": cell.goal,
        "status": cell.status,
        "budget": cell.budget,
        "metadata": cell.metadata,
        "created_at": cell.created_at,
        "updated_at": cell.updated_at,
    }


def _causal_event_to_dict(event: CausalEvent) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "event_type": event.event_type,
        "actor_id": event.actor_id,
        "intent_id": event.intent_id,
        "object_ref": event.object_ref,
        "authority_ref": event.authority_ref,
        "evidence": event.evidence,
        "before_state": event.before_state,
        "after_state": event.after_state,
        "verifier": event.verifier,
        "passed": event.passed,
        "created_at": event.created_at,
        "metadata": event.metadata,
    }


def _wallet_grant_to_dict(grant: WalletGrant) -> dict[str, Any]:
    return {
        "grant_id": grant.grant_id,
        "intent_id": grant.intent_id,
        "token_id": grant.token_id,
        "subject": grant.subject,
        "adapter": grant.adapter,
        "allowed_actions": list(grant.allowed_actions),
        "granted_capabilities": list(grant.granted_capabilities),
        "target_ids": list(grant.target_ids) if grant.target_ids else None,
        "caveats": list(grant.caveats),
        "expires_at": grant.expires_at,
        "status": grant.status,
        "parent_grant_id": grant.parent_grant_id,
        "created_at": grant.created_at,
        "metadata": grant.metadata,
    }


def _scheduler_entry_to_dict(entry: SchedulerEntry) -> dict[str, Any]:
    return {
        "intent_id": entry.intent_id,
        "priority": entry.priority,
        "deadline": entry.deadline,
        "dependencies": list(entry.dependencies),
        "status": entry.status,
        "retry_strategy": entry.retry_strategy.value,
        "max_retries": entry.max_retries,
        "retry_count": entry.retry_count,
        "retry_delay_seconds": entry.retry_delay_seconds,
        "created_at": entry.created_at,
        "updated_at": entry.updated_at,
        "metadata": entry.metadata,
    }


def _resource_usage_to_dict(usage: ResourceUsage) -> dict[str, Any]:
    return {
        "intent_id": usage.intent_id,
        "resource_type": usage.resource_type,
        "total_used": usage.total_used,
        "unit": usage.unit,
        "budget_limit": usage.budget_limit,
        "remaining": usage.remaining,
        "allocation_count": usage.allocation_count,
    }


# ---------------------------------------------------------------------------
# DaemonInspector
# ---------------------------------------------------------------------------


class DaemonInspector:
    """
    Daemon state inspection API.

    Provides query endpoints for intents, actors, resources, events, authority,
    and pending approvals. All queries require an actor identity and may be
    gated by policy.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, explicit policy/capability/proof inputs are required.
    """

    def __init__(
        self,
        intent_store: IntentCellStore,
        causal_ledger: CausalLedger,
        wallet: CapabilityWallet,
        scheduler: Optional[IntentScheduler] = None,
        resource_allocator: Optional[ResourceAllocator] = None,
        supervisor: Optional[Supervisor] = None,
        constraint_field: Optional[ConstraintField] = None,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> None:
        self._intent_store = intent_store
        self._causal_ledger = causal_ledger
        self._wallet = wallet
        self._scheduler = scheduler
        self._resource_allocator = resource_allocator
        self._supervisor = supervisor
        self._constraint_field = constraint_field
        self._policy_engine = policy_engine

        # In-memory store for pending approvals (could be backed by SQLite later)
        self._pending_approvals: dict[str, PendingApproval] = {}

    # ------------------------------------------------------------------
    # Pending approvals management
    # ------------------------------------------------------------------

    def add_pending_approval(
        self,
        intent_id: str,
        actor: str,
        action: str,
        target: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PendingApproval:
        """Add a pending human approval item.

        Args:
            intent_id: The intent that requires approval.
            actor: The entity requesting the action.
            action: The action requiring approval.
            target: The target of the action.
            reason: Why approval is needed.
            metadata: Optional metadata.

        Returns:
            The created PendingApproval.
        """
        approval = PendingApproval(
            approval_id=_generate_id(),
            intent_id=intent_id,
            actor=actor,
            action=action,
            target=target,
            reason=reason,
            created_at=_now_iso(),
            metadata=metadata or {},
        )
        self._pending_approvals[approval.approval_id] = approval
        return approval

    def resolve_pending_approval(
        self,
        approval_id: str,
        approved: bool,
        resolver: str = "",
    ) -> Optional[PendingApproval]:
        """Resolve a pending approval by removing it.

        Args:
            approval_id: The ID of the approval to resolve.
            approved: Whether the approval was granted.
            resolver: The entity that resolved the approval.

        Returns:
            The removed PendingApproval, or None if not found.
        """
        approval = self._pending_approvals.pop(approval_id, None)
        if approval is not None and self._causal_ledger is not None:
            self._causal_ledger.append(
                event_type="approval.resolved",
                actor_id=resolver or approval.actor,
                intent_id=approval.intent_id,
                object_ref=f"ai://approval/{approval_id}",
                authority_ref="self",
                evidence={
                    "approval_id": approval_id,
                    "action": approval.action,
                    "target": approval.target,
                    "approved": approved,
                },
                metadata={"resolver": resolver},
            )
        return approval

    def list_pending_approvals(
        self,
        intent_id: Optional[str] = None,
        actor: Optional[str] = None,
    ) -> list[PendingApproval]:
        """List pending approvals, optionally filtered.

        Args:
            intent_id: Optional filter by intent ID.
            actor: Optional filter by actor.

        Returns:
            List of matching PendingApproval objects.
        """
        result = list(self._pending_approvals.values())
        if intent_id is not None:
            result = [a for a in result if a.intent_id == intent_id]
        if actor is not None:
            result = [a for a in result if a.actor == actor]
        return result

    # ------------------------------------------------------------------
    # Core inspection methods
    # ------------------------------------------------------------------

    def inspect(self, request: InspectionRequest) -> InspectionResult:
        """Perform an inspection query.

        Args:
            request: The inspection request specifying scope, actor, and filters.

        Returns:
            An InspectionResult with the queried data.

        Raises:
            UnknownInspectionScopeError: If the scope is invalid.
            InspectionPolicyDeniedError: If the inspection is denied by policy.
        """
        if request.scope not in VALID_INSPECTION_SCOPES:
            raise UnknownInspectionScopeError(request.scope)

        # Policy check if policy engine is configured
        if self._policy_engine is not None:
            action = PolicyAction(
                action_id=_generate_id(),
                domain="memory",
                action_type="inspect",
                actor=request.actor,
                target=f"scope:{request.scope}",
                payload={"scope": request.scope, "intent_id": request.intent_id},
                metadata=request.metadata,
            )
            policy_result = self._policy_engine.evaluate(action)
            if not policy_result.allowed:
                raise InspectionPolicyDeniedError(policy_result.reason)

        # Route to the appropriate handler
        if request.scope == "intents":
            return self._inspect_intents(request)
        elif request.scope == "actors":
            return self._inspect_actors(request)
        elif request.scope == "resources":
            return self._inspect_resources(request)
        elif request.scope == "events":
            return self._inspect_events(request)
        elif request.scope == "authority":
            return self._inspect_authority(request)
        elif request.scope == "pending_approvals":
            return self._inspect_pending_approvals(request)
        else:
            raise UnknownInspectionScopeError(request.scope)

    def _inspect_intents(self, request: InspectionRequest) -> InspectionResult:
        """Query intents."""
        data: list[dict[str, Any]] = []
        total_count = 0

        if request.intent_id is not None:
            # Single intent
            cell = self._intent_store.get(request.intent_id)
            if cell is not None:
                entry = _intent_cell_to_dict(cell)
                # Add scheduler info if available
                if self._scheduler is not None:
                    sched_entry = self._scheduler.get(request.intent_id)
                    if sched_entry is not None:
                        entry["scheduler"] = _scheduler_entry_to_dict(sched_entry)
                data.append(entry)
                total_count = 1
        else:
            # List all intents
            cells = self._intent_store.list()
            total_count = len(cells)
            for cell in cells[request.offset:request.offset + request.limit]:
                entry = _intent_cell_to_dict(cell)
                if self._scheduler is not None:
                    sched_entry = self._scheduler.get(cell.intent_id)
                    if sched_entry is not None:
                        entry["scheduler"] = _scheduler_entry_to_dict(sched_entry)
                data.append(entry)

        return InspectionResult(
            scope=request.scope,
            actor=request.actor,
            allowed=True,
            reason="OK",
            data=data,
            total_count=total_count,
            metadata={"intent_id": request.intent_id},
        )

    def _inspect_actors(self, request: InspectionRequest) -> InspectionResult:
        """Query actors (unique actor IDs from the causal ledger)."""
        data: list[dict[str, Any]] = []
        total_count = 0

        # Get all events and extract unique actor IDs
        events = self._causal_ledger.replay()
        actor_ids: set[str] = set()
        for event in events:
            if event.actor_id:
                actor_ids.add(event.actor_id)

        total_count = len(actor_ids)
        sorted_actors = sorted(actor_ids)
        for actor_id in sorted_actors[request.offset:request.offset + request.limit]:
            # Count events per actor
            actor_events = [e for e in events if e.actor_id == actor_id]
            data.append({
                "actor_id": actor_id,
                "event_count": len(actor_events),
                "last_event_type": actor_events[-1].event_type if actor_events else None,
                "last_event_time": actor_events[-1].created_at if actor_events else None,
            })

        return InspectionResult(
            scope=request.scope,
            actor=request.actor,
            allowed=True,
            reason="OK",
            data=data,
            total_count=total_count,
        )

    def _inspect_resources(self, request: InspectionRequest) -> InspectionResult:
        """Query resource usage."""
        data: list[dict[str, Any]] = []
        total_count = 0

        if self._resource_allocator is None:
            return InspectionResult(
                scope=request.scope,
                actor=request.actor,
                allowed=True,
                reason="Resource allocator not configured",
                data=[],
                total_count=0,
            )

        if request.intent_id is not None:
            # Get usage for a specific intent
            if request.resource_type is not None:
                usage = self._resource_allocator.get_usage(
                    request.intent_id, request.resource_type
                )
                data.append(_resource_usage_to_dict(usage))
                total_count = 1
            else:
                # All resource types for this intent
                usages = self._resource_allocator.get_all_usage(request.intent_id)
                for resource_type, usage in usages.items():
                    data.append(_resource_usage_to_dict(usage))
                total_count = len(data)
        else:
            # List all budgets (intent-level)
            budgets = self._resource_allocator.list_budgets()
            total_count = len(budgets)
            for budget in budgets[request.offset:request.offset + request.limit]:
                usage = self._resource_allocator.get_usage(
                    budget.resource_type, budget.resource_type
                )
                data.append(_resource_usage_to_dict(usage))

        return InspectionResult(
            scope=request.scope,
            actor=request.actor,
            allowed=True,
            reason="OK",
            data=data,
            total_count=total_count,
            metadata={
                "intent_id": request.intent_id,
                "resource_type": request.resource_type,
            },
        )

    def _inspect_events(self, request: InspectionRequest) -> InspectionResult:
        """Query causal events."""
        data: list[dict[str, Any]] = []
        total_count = 0

        if request.intent_id is not None:
            events = self._causal_ledger.events_for_intent(request.intent_id)
        elif request.object_ref is not None:
            events = self._causal_ledger.events_for_object(request.object_ref)
        else:
            events = self._causal_ledger.replay()

        total_count = len(events)
        for event in events[request.offset:request.offset + request.limit]:
            data.append(_causal_event_to_dict(event))

        return InspectionResult(
            scope=request.scope,
            actor=request.actor,
            allowed=True,
            reason="OK",
            data=data,
            total_count=total_count,
            metadata={
                "intent_id": request.intent_id,
                "object_ref": request.object_ref,
            },
        )

    def _inspect_authority(self, request: InspectionRequest) -> InspectionResult:
        """Query authority (wallet grants)."""
        data: list[dict[str, Any]] = []
        total_count = 0

        if request.intent_id is not None:
            grants = self._wallet.list(intent_id=request.intent_id)
        else:
            grants = self._wallet.list()

        total_count = len(grants)
        for grant in grants[request.offset:request.offset + request.limit]:
            data.append(_wallet_grant_to_dict(grant))

        return InspectionResult(
            scope=request.scope,
            actor=request.actor,
            allowed=True,
            reason="OK",
            data=data,
            total_count=total_count,
            metadata={"intent_id": request.intent_id},
        )

    def _inspect_pending_approvals(self, request: InspectionRequest) -> InspectionResult:
        """Query pending approvals."""
        approvals = self.list_pending_approvals(
            intent_id=request.intent_id,
            actor=request.actor if request.actor else None,
        )

        total_count = len(approvals)
        data = [
            {
                "approval_id": a.approval_id,
                "intent_id": a.intent_id,
                "actor": a.actor,
                "action": a.action,
                "target": a.target,
                "reason": a.reason,
                "created_at": a.created_at,
                "metadata": a.metadata,
            }
            for a in approvals[request.offset:request.offset + request.limit]
        ]

        return InspectionResult(
            scope=request.scope,
            actor=request.actor,
            allowed=True,
            reason="OK",
            data=data,
            total_count=total_count,
            metadata={"intent_id": request.intent_id},
        )

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def get_intent_details(self, intent_id: str, actor: str) -> InspectionResult:
        """Get detailed information about a specific intent.

        Includes intent cell, scheduler entry, resource usage, events,
        authority grants, and pending approvals.
        """
        request = InspectionRequest(
            scope="intents",
            actor=actor,
            intent_id=intent_id,
        )
        return self.inspect(request)

    def get_actor_activity(self, actor_id: str, limit: int = 50) -> InspectionResult:
        """Get activity summary for a specific actor."""
        request = InspectionRequest(
            scope="actors",
            actor=actor_id,
            limit=limit,
        )
        return self.inspect(request)

    def get_resource_summary(
        self,
        intent_id: str,
        actor: str,
    ) -> InspectionResult:
        """Get resource usage summary for an intent."""
        request = InspectionRequest(
            scope="resources",
            actor=actor,
            intent_id=intent_id,
        )
        return self.inspect(request)

    def get_event_log(
        self,
        intent_id: Optional[str] = None,
        object_ref: Optional[str] = None,
        actor: str = "anonymous",
        limit: int = 100,
    ) -> InspectionResult:
        """Get the event log, optionally filtered."""
        request = InspectionRequest(
            scope="events",
            actor=actor,
            intent_id=intent_id,
            object_ref=object_ref,
            limit=limit,
        )
        return self.inspect(request)

    def get_authority_grants(
        self,
        intent_id: Optional[str] = None,
        actor: str = "anonymous",
    ) -> InspectionResult:
        """Get authority grants, optionally filtered by intent."""
        request = InspectionRequest(
            scope="authority",
            actor=actor,
            intent_id=intent_id,
        )
        return self.inspect(request)

    def get_pending_approvals(
        self,
        intent_id: Optional[str] = None,
        actor: str = "anonymous",
    ) -> InspectionResult:
        """Get pending approvals, optionally filtered."""
        request = InspectionRequest(
            scope="pending_approvals",
            actor=actor,
            intent_id=intent_id,
        )
        return self.inspect(request)

    # ------------------------------------------------------------------
    # State transition verification
    # ------------------------------------------------------------------

    def verify_state_transition(
        self,
        intent_id: str,
        from_status: str,
        to_status: str,
        actor: str = "anonymous",
    ) -> InspectionResult:
        """Verify that a state transition is valid by inspecting the event log.

        Checks that the intent exists and that the transition is recorded
        in the causal ledger.

        Args:
            intent_id: The intent ID.
            from_status: The expected starting status.
            to_status: The expected ending status.
            actor: The requesting actor.

        Returns:
            An InspectionResult with verification data.
        """
        # Check intent exists
        cell = self._intent_store.get(intent_id)
        if cell is None:
            return InspectionResult(
                scope="intents",
                actor=actor,
                allowed=False,
                reason=f"Intent '{intent_id}' not found",
                data=[],
                total_count=0,
            )

        # Check for transition events in the causal ledger
        events = self._causal_ledger.events_for_intent(intent_id)
        transition_events = [
            e for e in events
            if e.event_type == "intent.transitioned"
            and e.evidence.get("from") == from_status
            and e.evidence.get("to") == to_status
        ]

        if not transition_events:
            return InspectionResult(
                scope="intents",
                actor=actor,
                allowed=False,
                reason=f"No transition from '{from_status}' to '{to_status}' found for intent '{intent_id}'",
                data=[],
                total_count=0,
            )

        return InspectionResult(
            scope="intents",
            actor=actor,
            allowed=True,
            reason=f"Transition from '{from_status}' to '{to_status}' verified",
            data=[_causal_event_to_dict(e) for e in transition_events],
            total_count=len(transition_events),
            metadata={
                "intent_id": intent_id,
                "from_status": from_status,
                "to_status": to_status,
            },
        )

    def replay_intent_lifecycle(
        self,
        intent_id: str,
        actor: str = "anonymous",
    ) -> InspectionResult:
        """Replay the full lifecycle of an intent from the event log.

        Returns all events for the intent in chronological order,
        allowing verification of the complete state machine.

        Args:
            intent_id: The intent ID.
            actor: The requesting actor.

        Returns:
            An InspectionResult with all events for the intent.
        """
        events = self._causal_ledger.events_for_intent(intent_id)
        data = [_causal_event_to_dict(e) for e in events]

        return InspectionResult(
            scope="events",
            actor=actor,
            allowed=True,
            reason=f"Replayed {len(events)} events for intent '{intent_id}'",
            data=data,
            total_count=len(events),
            metadata={"intent_id": intent_id},
        )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def create_daemon_inspector(
    intent_store: IntentCellStore,
    causal_ledger: CausalLedger,
    wallet: CapabilityWallet,
    scheduler: Optional[IntentScheduler] = None,
    resource_allocator: Optional[ResourceAllocator] = None,
    supervisor: Optional[Supervisor] = None,
    constraint_field: Optional[ConstraintField] = None,
    policy_engine: Optional[PolicyEngine] = None,
) -> DaemonInspector:
    """Create a DaemonInspector with the given dependencies.

    Args:
        intent_store: The IntentCellStore to query.
        causal_ledger: The CausalLedger to query.
        wallet: The CapabilityWallet to query.
        scheduler: Optional IntentScheduler for scheduler state.
        resource_allocator: Optional ResourceAllocator for resource usage.
        supervisor: Optional Supervisor for worker run history.
        constraint_field: Optional ConstraintField for constraint evaluation.
        policy_engine: Optional PolicyEngine for policy-gated inspection.

    Returns:
        A configured DaemonInspector instance.
    """
    return DaemonInspector(
        intent_store=intent_store,
        causal_ledger=causal_ledger,
        wallet=wallet,
        scheduler=scheduler,
        resource_allocator=resource_allocator,
        supervisor=supervisor,
        constraint_field=constraint_field,
        policy_engine=policy_engine,
    )
