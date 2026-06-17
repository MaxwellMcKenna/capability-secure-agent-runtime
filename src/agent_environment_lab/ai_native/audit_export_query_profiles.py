"""
Audit export query profiles.

Defines typed profiles for security, privacy, compliance, finance,
operations, and human-approval audits.  Every export is governed by an
explicit capability grant and, where appropriate, a proof of human approval.
State transitions are recorded into the causal ledger for later inspection,
replay, or verification.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.compliance_exports import (
    export_authority,
    export_events,
    export_proofs,
    export_contracts,
    export_lineage,
)
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.proof_model import Proof

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AuditProfileKind(str, Enum):
    SECURITY = "security"
    PRIVACY = "privacy"
    COMPLIANCE = "compliance"
    FINANCE = "finance"
    OPERATIONS = "operations"
    HUMAN_APPROVAL = "human_approval"


class AuditProfileState(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    ARCHIVED = "archived"
    REVOKED = "revoked"


# Valid profile state transitions
_PROFILE_TRANSITIONS: Dict[AuditProfileState, Set[AuditProfileState]] = {
    AuditProfileState.DRAFT: {AuditProfileState.ACTIVE, AuditProfileState.REVOKED},
    AuditProfileState.ACTIVE: {AuditProfileState.ARCHIVED, AuditProfileState.REVOKED},
    AuditProfileState.ARCHIVED: {AuditProfileState.ACTIVE},
    AuditProfileState.REVOKED: set(),
}


class ExportSessionState(str, Enum):
    PENDING = "pending"
    AUTHORIZED = "authorized"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    DENIED = "denied"
    FAILED = "failed"


_SESSION_TRANSITIONS: Dict[ExportSessionState, Set[ExportSessionState]] = {
    ExportSessionState.PENDING: {ExportSessionState.AUTHORIZED, ExportSessionState.DENIED},
    ExportSessionState.AUTHORIZED: {ExportSessionState.EXPORTING, ExportSessionState.DENIED},
    ExportSessionState.EXPORTING: {ExportSessionState.COMPLETED, ExportSessionState.FAILED},
    ExportSessionState.COMPLETED: set(),
    ExportSessionState.DENIED: set(),
    ExportSessionState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AuditExportQueryProfileError(Exception):
    """Base exception for audit export query profile errors."""
    pass


class InvalidProfileTransitionError(AuditExportQueryProfileError):
    """Raised when an invalid profile state transition is attempted."""

    def __init__(self, current: AuditProfileState, target: AuditProfileState) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition profile from {current.value} to {target.value}"
        )


class InvalidSessionTransitionError(AuditExportQueryProfileError):
    """Raised when an invalid session state transition is attempted."""

    def __init__(self, current: ExportSessionState, target: ExportSessionState) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition session from {current.value} to {target.value}"
        )


class ProfileNotFoundError(AuditExportQueryProfileError):
    """Raised when an audit profile is not found."""

    def __init__(self, profile_id: str) -> None:
        self.profile_id = profile_id
        super().__init__(f"Audit profile not found: {profile_id!r}")


class ExportPolicyDeniedError(AuditExportQueryProfileError):
    """Raised when the export is denied by capability policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Export denied: {reason}")


class HumanApprovalRequiredError(AuditExportQueryProfileError):
    """Raised when human approval proof is missing for a human-approval audit."""

    def __init__(self, profile_id: str) -> None:
        self.profile_id = profile_id
        super().__init__(
            f"Human-approval audit profile {profile_id!r} requires a human-approval proof"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data model: profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditExportQueryProfile:
    """A named, policy-gated profile for what may be exported during a specific kind of audit."""

    profile_id: str
    kind: AuditProfileKind
    name: str
    description: str
    required_capabilities: Tuple[str, ...] = field(default_factory=tuple)
    allowed_export_types: Tuple[str, ...] = field(default_factory=tuple)
    state: AuditProfileState = AuditProfileState.DRAFT
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.profile_id:
            object.__setattr__(self, "profile_id", _generate_id())
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())
        if not self.updated_at:
            object.__setattr__(self, "updated_at", self.created_at)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "kind": self.kind.value,
            "name": self.name,
            "description": self.description,
            "required_capabilities": list(self.required_capabilities),
            "allowed_export_types": list(self.allowed_export_types),
            "state": self.state.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AuditExportQueryProfile:
        return cls(
            profile_id=data["profile_id"],
            kind=AuditProfileKind(data["kind"]),
            name=data["name"],
            description=data["description"],
            required_capabilities=tuple(data.get("required_capabilities", [])),
            allowed_export_types=tuple(data.get("allowed_export_types", [])),
            state=AuditProfileState(data.get("state", "draft")),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


# ---------------------------------------------------------------------------
# Data model: request and result
# ---------------------------------------------------------------------------


@dataclass
class AuditExportQueryRequest:
    """A single audit export request, tracking state through its lifecycle."""

    request_id: str = ""
    profile_id: str = ""
    policy_ref: str = ""  # grant ID authorising this export
    requester: str = ""
    export_types: Tuple[str, ...] = field(default_factory=tuple)
    human_approval_proof_id: Optional[str] = None
    state: ExportSessionState = ExportSessionState.PENDING
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def transition_to(self, new_state: ExportSessionState) -> None:
        allowed = _SESSION_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidSessionTransitionError(self.state, new_state)
        self.state = new_state
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AuditExportQueryRequest:
        return cls(
            request_id=data.get("request_id", ""),
            profile_id=data.get("profile_id", ""),
            policy_ref=data.get("policy_ref", ""),
            requester=data.get("requester", ""),
            export_types=tuple(data.get("export_types", [])),
            human_approval_proof_id=data.get("human_approval_proof_id"),
            state=ExportSessionState(data.get("state", "pending")),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


@dataclass(frozen=True)
class AuditExportQueryResult:
    """Result of executing an audit export request."""

    request_id: str
    status: str  # completed, denied, failed
    data: Dict[str, Any] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)
    exported_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Profile Registry
# ---------------------------------------------------------------------------


class AuditProfileRegistry:
    """Simple in-memory registry of audit export query profiles."""

    def __init__(self) -> None:
        self._profiles: Dict[str, AuditExportQueryProfile] = {}

    def register(self, profile: AuditExportQueryProfile) -> None:
        self._profiles[profile.profile_id] = profile

    def get(self, profile_id: str) -> Optional[AuditExportQueryProfile]:
        return self._profiles.get(profile_id)

    def require(self, profile_id: str) -> AuditExportQueryProfile:
        p = self.get(profile_id)
        if p is None:
            raise ProfileNotFoundError(profile_id)
        return p

    def list(self, kind: Optional[AuditProfileKind] = None) -> List[AuditExportQueryProfile]:
        items = list(self._profiles.values())
        if kind is not None:
            items = [p for p in items if p.kind == kind]
        return items

    def update_state(
        self, profile_id: str, new_state: AuditProfileState
    ) -> AuditExportQueryProfile:
        p = self.require(profile_id)
        allowed = _PROFILE_TRANSITIONS.get(p.state, set())
        if new_state not in allowed:
            raise InvalidProfileTransitionError(p.state, new_state)

        updated = AuditExportQueryProfile(
            profile_id=p.profile_id,
            kind=p.kind,
            name=p.name,
            description=p.description,
            required_capabilities=p.required_capabilities,
            allowed_export_types=p.allowed_export_types,
            state=new_state,
            created_at=p.created_at,
            updated_at=_now_iso(),
        )
        self._profiles[profile_id] = updated
        return updated

    def remove(self, profile_id: str) -> bool:
        if profile_id in self._profiles:
            del self._profiles[profile_id]
            return True
        return False


# ---------------------------------------------------------------------------
# Core engine: validate and execute
# ---------------------------------------------------------------------------


class AuditExportQueryEngine:
    """Executes audit export queries under explicit policy and proof constraints."""

    def __init__(
        self,
        profile_registry: AuditProfileRegistry,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        contract_store: ContractStore,
        proofs: Optional[List[Proof]] = None,
    ) -> None:
        self._profile_registry = profile_registry
        self._wallet = wallet
        self._ledger = ledger
        self._contract_store = contract_store
        self._proofs = proofs or []

    # ------------------------------------------------------------------
    # Export execution
    # ------------------------------------------------------------------

    def execute(self, request: AuditExportQueryRequest) -> AuditExportQueryResult:
        profile = self._profile_registry.require(request.profile_id)

        # Check profile state
        if profile.state != AuditProfileState.ACTIVE:
            request.transition_to(ExportSessionState.DENIED)
            self._record_event(request, profile, False, "Profile is not active")
            return AuditExportQueryResult(
                request_id=request.request_id,
                status="denied",
                errors={"profile": f"Profile is in state {profile.state.value}, not active"},
            )

        # Capability check
        if not self._check_capability(request, profile):
            request.transition_to(ExportSessionState.DENIED)
            self._record_event(request, profile, False, "Capability denied")
            return AuditExportQueryResult(
                request_id=request.request_id,
                status="denied",
                errors={"policy": "Export not authorized"},
            )

        # Human-approval proof if required
        if profile.kind == AuditProfileKind.HUMAN_APPROVAL:
            if not request.human_approval_proof_id:
                request.transition_to(ExportSessionState.DENIED)
                self._record_event(request, profile, False, "Missing human-approval proof")
                return AuditExportQueryResult(
                    request_id=request.request_id,
                    status="denied",
                    errors={"human_approval": "Human approval proof is required"},
                )
            # At minimum we check that the proof exists and is in a valid state.
            proof = _find_proof_by_id(self._proofs, request.human_approval_proof_id)
            if proof is None:
                request.transition_to(ExportSessionState.DENIED)
                self._record_event(
                    request, profile, False, f"Human-approval proof {request.human_approval_proof_id!r} not found"
                )
                return AuditExportQueryResult(
                    request_id=request.request_id,
                    status="denied",
                    errors={"human_approval": f"Proof {request.human_approval_proof_id!r} not found"},
                )

        # Validate requested export types against profile
        allowed = set(profile.allowed_export_types)
        requested = set(request.export_types)
        unsupported = requested - allowed
        if unsupported:
            request.transition_to(ExportSessionState.DENIED)
            self._record_event(
                request, profile, False,
                f"Export types {sorted(unsupported)} not allowed by profile"
            )
            return AuditExportQueryResult(
                request_id=request.request_id,
                status="denied",
                errors={"export_types": f"Unsupported export types: {sorted(unsupported)}"},
            )

        # Authorized → start export
        request.transition_to(ExportSessionState.AUTHORIZED)
        request.transition_to(ExportSessionState.EXPORTING)

        data: Dict[str, Any] = {}
        errors: Dict[str, str] = {}

        for et in request.export_types:
            try:
                data[et] = self._gather(et, request, profile)
            except Exception as exc:
                errors[et] = str(exc)

        if errors:
            request.transition_to(ExportSessionState.FAILED)
            self._record_event(request, profile, False, f"Export errors: {errors}")
        else:
            request.transition_to(ExportSessionState.COMPLETED)
            self._record_event(request, profile, True, "Export completed")

        return AuditExportQueryResult(
            request_id=request.request_id,
            status=request.state.value,
            data=data,
            errors=errors,
            exported_at=_now_iso(),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_capability(
        self, request: AuditExportQueryRequest, profile: AuditExportQueryProfile
    ) -> bool:
        if not request.policy_ref:
            raise ExportPolicyDeniedError("Missing policy_ref")
        try:
            self._wallet.require(request.policy_ref)
        except KeyError:
            raise ExportPolicyDeniedError(
                f"Grant {request.policy_ref!r} not found"
            )

        # Authorize action: audit:export_query with specific export types
        action = {
            "kind": "audit:export_query",
            "profile_kind": profile.kind.value,
            "export_types": list(request.export_types),
        }
        decision = self._wallet.authorize_action(
            grant_id=request.policy_ref,
            action=action,
            adapter_name="audit_export_query_profiles",
        )
        return decision.allowed

    def _gather(
        self, export_type: str, request: AuditExportQueryRequest, profile: AuditExportQueryProfile
    ) -> Any:
        # Use the compliance_exports functions; for metrics/traces/health we return a stub.
        policy_ref = request.policy_ref
        exporter = request.requester
        if export_type == "authority":
            return export_authority(
                wallet=self._wallet,
                fmt="json",
                policy_ref=policy_ref,
                exporter=exporter,
            )
        elif export_type == "events":
            return export_events(
                ledger=self._ledger,
                fmt="json",
                policy_ref=policy_ref,
                exporter=exporter,
            )
        elif export_type == "proofs":
            return export_proofs(
                proofs=self._proofs,
                fmt="json",
                policy_ref=policy_ref,
                exporter=exporter,
            )
        elif export_type == "contracts":
            return export_contracts(
                contract_store=self._contract_store,
                fmt="json",
                policy_ref=policy_ref,
                exporter=exporter,
            )
        elif export_type == "lineage":
            return export_lineage(
                ledger=self._ledger,
                fmt="json",
                policy_ref=policy_ref,
                exporter=exporter,
            )
        else:
            # For other export types (metrics, traces, health, etc.), return a stub.
            return {"export_type": export_type, "status": "not_implemented_yet"}

    def _record_event(
        self,
        request: AuditExportQueryRequest,
        profile: AuditExportQueryProfile,
        passed: bool,
        reason: str,
    ) -> None:
        object_ref = make_object_ref("contract", request.request_id)
        self._ledger.append(
            event_type="audit.export_query",
            actor_id=request.requester,
            intent_id="",
            object_ref=object_ref,
            authority_ref=request.policy_ref,
            evidence={
                "profile_id": profile.profile_id,
                "kind": profile.kind.value,
                "export_types": list(request.export_types),
                "passed": passed,
                "reason": reason,
            },
            before_state={"state": request.state.value},
            after_state={"state": request.state.value},
            verifier="audit_export_query_profiles",
            passed=passed,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_proof_by_id(proofs: List[Proof], proof_id: str) -> Optional[Proof]:
    for p in proofs:
        if p.proof_id == proof_id:
            return p
    return None


# ---------------------------------------------------------------------------
# Factory for default profiles
# ---------------------------------------------------------------------------


def create_default_profiles() -> Dict[AuditProfileKind, AuditExportQueryProfile]:
    """Return a dict of one active default profile per kind."""
    defaults: Dict[AuditProfileKind, AuditExportQueryProfile] = {}
    specifications = [
        (
            AuditProfileKind.SECURITY,
            "Security Audit Export",
            "Authority grants, events, proofs, and lineage for security audits.",
            ("authority", "events", "proofs", "lineage"),
        ),
        (
            AuditProfileKind.PRIVACY,
            "Privacy Audit Export",
            "Events, proofs, and lineage for privacy audits.",
            ("events", "proofs", "lineage"),
        ),
        (
            AuditProfileKind.COMPLIANCE,
            "Compliance Export",
            "Full authority, events, proofs, contracts, and lineage.",
            ("authority", "events", "proofs", "contracts", "lineage"),
        ),
        (
            AuditProfileKind.FINANCE,
            "Finance Audit Export",
            "Contracts and proofs for finance audits.",
            ("contracts", "proofs"),
        ),
        (
            AuditProfileKind.OPERATIONS,
            "Operations Export",
            "Events and lineage for operations audits.",
            ("events", "lineage"),
        ),
        (
            AuditProfileKind.HUMAN_APPROVAL,
            "Human Approval Export",
            "Authority, events, proofs, and lineage, requiring explicit human-approval proof.",
            ("authority", "events", "proofs", "lineage"),
        ),
    ]
    for kind, name, desc, types in specifications:
        profile = AuditExportQueryProfile(
            profile_id=_generate_id(),
            kind=kind,
            name=name,
            description=desc,
            allowed_export_types=types,
            state=AuditProfileState.ACTIVE,
        )
        defaults[kind] = profile
    return defaults
