"""
Observability Export API for the AI-native substrate.

Provides a policy-gated unified export of metrics, traces, health,
queue depth, events, authority, proof, and resource state.

All authority checks require an explicit capability grant. State
transitions are explicit and can be inspected, replayed, or verified
by later waves.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.attention_scheduler import AttentionScheduler
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.observability import ObservabilityFacade
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXPORT_TYPES = frozenset({
    "metrics",
    "traces",
    "health",
    "queue_depth",
    "events",
    "authority",
    "proof",
    "resource_state",
})

EXPORT_ACTION_KIND = "observability:export"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ExportError(Exception):
    """Base exception for observability export errors."""
    pass


class InvalidExportTypeError(ExportError):
    """Raised when an invalid export type is requested."""

    def __init__(self, export_type: str) -> None:
        self.export_type = export_type
        super().__init__(f"Unsupported export type: {export_type!r}")


class ExportPolicyDeniedError(ExportError):
    """Raised when export is denied by policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Export denied: {reason}")


class InvalidStateTransitionError(ExportError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition from '{current}' to '{target}'"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Valid state transitions for ExportRequest
# ---------------------------------------------------------------------------

_TRANSITIONS: Dict[str, frozenset[str]] = {
    "pending": frozenset({"authorized", "denied"}),
    "authorized": frozenset({"exporting", "denied"}),
    "exporting": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "denied": frozenset(),
    "failed": frozenset(),
}


def _transition(request: ExportRequest, new_state: str) -> None:
    allowed = _TRANSITIONS.get(request.state, frozenset())
    if new_state not in allowed:
        raise InvalidStateTransitionError(request.state, new_state)
    request.state = new_state


def _safe_transition(request: ExportRequest, new_state: str) -> None:
    try:
        _transition(request, new_state)
    except InvalidStateTransitionError:
        pass


# ---------------------------------------------------------------------------
# Request / Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ExportRequest:
    """A request to export observability data.

    The request follows a state machine:
    pending -> authorized -> exporting -> completed/failed
    pending -> denied
    authorized -> denied
    """

    request_id: str = ""
    export_types: List[str] = field(default_factory=list)
    policy_ref: str = ""  # grant_id for capability check
    requester: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    state: str = "pending"
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class ExportResult:
    """Result of an observability export."""

    request_id: str
    status: str  # completed, denied, failed
    data: Dict[str, Any] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)
    exported_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str, sort_keys=True)


# ---------------------------------------------------------------------------
# ExportPolicyChecker
# ---------------------------------------------------------------------------


class ExportPolicyChecker:
    """Checks whether an export request is authorized by a capability grant."""

    def __init__(self, wallet: CapabilityWallet) -> None:
        self._wallet = wallet

    def check_export_authorization(self, request: ExportRequest) -> bool:
        """Verify the policy_ref grant permits the observability:export action.

        Returns True if allowed, otherwise raises ExportPolicyDeniedError.
        """
        if not request.policy_ref:
            raise ExportPolicyDeniedError("Missing policy_ref")
        try:
            grant = self._wallet.require(request.policy_ref)
        except KeyError:
            raise ExportPolicyDeniedError(
                f"Grant not found: {request.policy_ref}"
            )
        action = Action(
            kind=EXPORT_ACTION_KIND,
            target_id="observability_export",
            params={"export_types": request.export_types},
        )
        decision = self._wallet.authorize_action(
            grant_id=request.policy_ref,
            action=action,
            adapter_name="observability_export",
        )
        return decision.allowed


# ---------------------------------------------------------------------------
# ObservabilityExporter
# ---------------------------------------------------------------------------


class ObservabilityExporter:
    """Policy-gated exporter for observability data.

    Collects metrics, traces, health, queue depth, events, authority,
    proof, and resource state from the underlying stores.  All exports
    require an explicit capability grant.
    """

    def __init__(
        self,
        obs_facade: ObservabilityFacade,
        ledger: CausalLedger,
        wallet: CapabilityWallet,
        allocator: ResourceAllocator,
        attention_scheduler: Optional[AttentionScheduler] = None,
        proofs: Optional[List[Proof]] = None,
    ) -> None:
        self._obs_facade = obs_facade
        self._ledger = ledger
        self._wallet = wallet
        self._allocator = allocator
        self._attention_scheduler = attention_scheduler
        self._proofs = proofs or []
        self._policy_checker = ExportPolicyChecker(wallet)

    def export(self, request: ExportRequest) -> ExportResult:
        """Execute an export request.

        Transitions the request through its lifecycle and returns an
        ExportResult with collected data or error details.
        """
        try:
            # Validate export types
            for et in request.export_types:
                if et not in EXPORT_TYPES:
                    raise InvalidExportTypeError(et)

            # Authorize
            _transition(request, "authorized")
            if not self._policy_checker.check_export_authorization(request):
                _transition(request, "denied")
                return ExportResult(
                    request_id=request.request_id,
                    status="denied",
                    errors={"policy": "Export not authorized"},
                )

            # Start exporting
            _transition(request, "exporting")

            data: Dict[str, Any] = {}
            errors: Dict[str, str] = {}

            for et in request.export_types:
                try:
                    data[et] = self._gather_data(et)
                except Exception as e:
                    errors[et] = str(e)

            _transition(request, "completed")
            return ExportResult(
                request_id=request.request_id,
                status="completed",
                data=data,
                errors=errors,
                exported_at=_now_iso(),
            )
        except ExportError as e:
            # Known export errors (invalid type, policy denied)
            if request.state == "pending":
                _safe_transition(request, "denied")
            elif request.state == "authorized":
                _safe_transition(request, "denied")
            return ExportResult(
                request_id=request.request_id,
                status="denied" if isinstance(e, ExportPolicyDeniedError) else "failed",
                errors={"policy": str(e)} if isinstance(e, ExportPolicyDeniedError) else {"error": str(e)},
            )
        except Exception as e:
            _safe_transition(request, "failed")
            return ExportResult(
                request_id=request.request_id,
                status="failed",
                errors={"error": str(e)},
            )

    # ------------------------------------------------------------------
    # Data collectors
    # ------------------------------------------------------------------

    def _gather_data(self, export_type: str) -> Any:
        if export_type == "metrics":
            return self._get_metrics()
        elif export_type == "traces":
            return self._get_traces()
        elif export_type == "health":
            return self._get_health()
        elif export_type == "queue_depth":
            return self._get_queue_depth()
        elif export_type == "events":
            return self._get_events()
        elif export_type == "authority":
            return self._get_authority()
        elif export_type == "proof":
            return self._get_proofs()
        elif export_type == "resource_state":
            return self._get_resource_state()
        else:
            raise InvalidExportTypeError(export_type)

    def _get_metrics(self) -> Dict[str, Any]:
        metrics_str = self._obs_facade.metrics.export_json()
        return json.loads(metrics_str) if metrics_str else {}

    def _get_traces(self) -> Dict[str, Any]:
        traces_str = self._obs_facade.traces.export_json()
        return json.loads(traces_str) if traces_str else {}

    def _get_health(self) -> Dict[str, Any]:
        health_str = self._obs_facade.health.export_json()
        return json.loads(health_str) if health_str else {}

    def _get_queue_depth(self) -> Dict[str, Any]:
        if self._attention_scheduler is None:
            return {"queue_depth": 0, "message": "AttentionScheduler not configured"}
        # Best effort to count pending items
        if hasattr(self._attention_scheduler, "_queue"):
            depth = len(getattr(self._attention_scheduler, "_queue"))
        elif hasattr(self._attention_scheduler, "items"):
            depth = len(getattr(self._attention_scheduler, "items"))
        else:
            depth = 0
        return {"queue_depth": depth}

    def _get_events(self) -> List[Dict[str, Any]]:
        events = self._ledger.replay()
        return [asdict(e) for e in events]

    def _get_authority(self) -> List[Dict[str, Any]]:
        grants = self._wallet.list()
        return [asdict(g) for g in grants]

    def _get_proofs(self) -> List[Dict[str, Any]]:
        return [p.to_dict() for p in self._proofs]

    def _get_resource_state(self) -> Dict[str, Any]:
        allocs = self._allocator.list_allocations()
        budgets = self._allocator.list_budgets()
        return {
            "allocations": [asdict(a) for a in allocs],
            "budgets": [asdict(b) for b in budgets],
        }

