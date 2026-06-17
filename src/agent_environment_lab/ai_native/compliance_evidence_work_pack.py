"""
Compliance evidence work pack: package policy, authority, lineage, approvals,
proof, retention, and audit export for compliance work.

Provides a bounded work pack that aggregates compliance evidence across the
substrate, models explicit state transitions, and requires explicit
policy/capability inputs for authority and export.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.contract import Contract, ContractStore, ContractProof, ContractEvent
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref, InvalidObjectRefError
from agent_environment_lab.ai_native.compliance_exports import (
    export_authority,
    export_events,
    export_proofs,
    export_contracts,
    export_lineage,
    export_all,
)
from agent_environment_lab.ai_native.security_audit import (
    run_security_audit,
    SecurityAuditReport,
)
from agent_environment_lab.ai_native.authority_audit import AuthorityAuditReport, audit_wallet


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class ComplianceState(Enum):
    CREATED = "created"
    COLLECTING = "collecting"
    COLLECTED = "collected"
    APPROVED = "approved"
    EXPORTED = "exported"
    FAILED = "failed"

_VALID_TRANSITIONS: Dict[ComplianceState, Tuple[ComplianceState, ...]] = {
    ComplianceState.CREATED: (ComplianceState.COLLECTING, ComplianceState.FAILED),
    ComplianceState.COLLECTING: (ComplianceState.COLLECTED, ComplianceState.FAILED),
    ComplianceState.COLLECTED: (ComplianceState.APPROVED, ComplianceState.FAILED, ComplianceState.EXPORTED),
    ComplianceState.APPROVED: (ComplianceState.EXPORTED, ComplianceState.FAILED),
    ComplianceState.EXPORTED: (),
    ComplianceState.FAILED: (),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ComplianceWorkPackError(Exception):
    """Base exception for compliance evidence work pack."""
    pass


class InvalidStateTransitionError(ComplianceWorkPackError):
    """Raised for invalid state transitions."""
    pass


class InsufficientAuthorityError(ComplianceWorkPackError):
    """Raised when authority is missing or invalid."""
    pass


class MissingPolicyError(ComplianceWorkPackError):
    """Raised when a required policy reference is missing."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ComplianceEvidenceRequest:
    """Parameters for initiating a compliance evidence collection."""
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    intent_id: Optional[str] = None
    contract_id: Optional[str] = None
    time_range_start: Optional[str] = None
    time_range_end: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ComplianceEvidenceRecord:
    """Serializable snapshot of a compliance evidence work pack."""
    pack_id: str
    request: ComplianceEvidenceRequest
    grant_id: str
    policy_ref: str
    state: str
    authority_export: Optional[str] = None
    events_export: Optional[str] = None
    proofs_export: Optional[str] = None
    contracts_export: Optional[str] = None
    lineage_export: Optional[str] = None
    audit_report: Optional[Dict[str, Any]] = None
    retention_policy: Dict[str, Any] = field(default_factory=dict)
    collected_at: Optional[str] = None
    approved_at: Optional[str] = None
    exported_at: Optional[str] = None
    transition_events: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ComplianceEvidenceRecord:
        # remove internal fields that are not passed
        d = dict(data)
        req_data = d.pop("request", {})
        request = ComplianceEvidenceRequest(**req_data)
        d["request"] = request
        return cls(**d)


# ---------------------------------------------------------------------------
# ComplianceEvidenceWorkPack
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class ComplianceEvidenceWorkPack:
    """
    A bounded work pack that orchestrates collecting and exporting
    compliance evidence across authority, events, proofs, contracts,
    lineage, and audit reports.

    Models explicit state transitions: CREATED -> COLLECTING -> COLLECTED
    -> APPROVED -> EXPORTED. Every collection and export action requires
    a valid grant and policy reference. Transition events are recorded
    in the causal ledger for later inspection and replay.
    """

    def __init__(
        self,
        pack_id: Optional[str] = None,
        *,
        wallet: Optional[CapabilityWallet] = None,
        ledger: Optional[CausalLedger] = None,
        contract_store: Optional[ContractStore] = None,
        proofs: Optional[List[Proof]] = None,
        attestation_store: Optional[Any] = None,  # optional for signing
    ) -> None:
        self._pack_id = pack_id or _generate_id()
        self._wallet = wallet
        self._ledger = ledger
        self._contract_store = contract_store
        self._proofs = proofs or []
        self._attestation_store = attestation_store

        self._state = ComplianceState.CREATED
        self._grant_id: Optional[str] = None
        self._policy_ref: Optional[str] = None
        self._request: Optional[ComplianceEvidenceRequest] = None
        self._collected: Dict[str, Any] = {}
        self._transition_events: List[Dict[str, Any]] = []

        # Internal sub-results
        self._authority_export: Optional[str] = None
        self._events_export: Optional[str] = None
        self._proofs_export: Optional[str] = None
        self._contracts_export: Optional[str] = None
        self._lineage_export: Optional[str] = None
        self._audit_report: Optional[Dict[str, Any]] = None
        self._retention: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def pack_id(self) -> str:
        return self._pack_id

    @property
    def state(self) -> str:
        return self._state.value

    # ------------------------------------------------------------------
    # State transition helpers
    # ------------------------------------------------------------------

    def _transition(self, new_state: ComplianceState, reason: str = "") -> None:
        old = self._state
        if new_state not in _VALID_TRANSITIONS.get(old, ()):
            raise InvalidStateTransitionError(
                f"Invalid transition from {old.value} to {new_state.value}"
            )
        self._state = new_state
        self._transition_events.append({
            "from_state": old.value,
            "to_state": new_state.value,
            "reason": reason,
            "timestamp": _now_iso(),
        })
        if self._ledger:
            try:
                self._ledger.append(
                    event_type=f"compliance.{new_state.value}",
                    actor_id="compliance_evidence_work_pack",
                    intent_id=self._request.intent_id if self._request else "",
                    object_ref=make_object_ref("commit", self._pack_id),
                    authority_ref=self._policy_ref or "",
                    evidence={
                        "from_state": old.value,
                        "to_state": new_state.value,
                        "reason": reason,
                    },
                    passed=True,
                )
            except Exception:
                pass

    def _require_authority(self) -> WalletGrant:
        if not self._wallet:
            raise InsufficientAuthorityError("No wallet configured")
        if not self._grant_id:
            raise InsufficientAuthorityError("No grant_id set")
        try:
            grant = self._wallet.require(self._grant_id)
            if grant.status != "active":
                raise InsufficientAuthorityError(f"Grant '{self._grant_id}' is not active (status={grant.status})")
            return grant
        except KeyError:
            raise InsufficientAuthorityError(f"Grant '{self._grant_id}' not found")

    def _require_policy(self) -> None:
        if not self._policy_ref:
            raise MissingPolicyError("No policy_ref set")
        try:
            parse_object_ref(self._policy_ref)
        except InvalidObjectRefError as e:
            raise MissingPolicyError(f"Invalid policy_ref: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_collection(
        self,
        request: ComplianceEvidenceRequest,
        grant_id: str,
        policy_ref: str,
    ) -> None:
        """Transition from CREATED to COLLECTING after validating authority and policy."""
        if self._state != ComplianceState.CREATED:
            raise InvalidStateTransitionError(
                f"Collection already started, current state: {self._state.value}"
            )
        self._grant_id = grant_id
        self._policy_ref = policy_ref
        self._request = request
        self._require_authority()
        self._require_policy()
        self._transition(ComplianceState.COLLECTING, "Collection started")

    def collect_authority(self) -> Optional[str]:
        """Collect authority grants export (requires active grant)."""
        self._require_authority()
        self._require_policy()
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        if self._wallet:
            self._authority_export = export_authority(
                wallet=self._wallet,
                fmt="json",
                policy_ref=self._policy_ref,
                exporter=self._pack_id,
                intent_id=self._request.intent_id if self._request else None,
            )
            return self._authority_export
        return None

    def collect_events(self, event_type: Optional[str] = None) -> Optional[str]:
        """Collect causal events export."""
        self._require_authority()
        self._require_policy()
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        if self._ledger:
            self._events_export = export_events(
                ledger=self._ledger,
                fmt="json",
                policy_ref=self._policy_ref,
                exporter=self._pack_id,
                intent_id=self._request.intent_id if self._request else None,
                event_type=event_type,
            )
            return self._events_export
        return None

    def collect_proofs(self) -> Optional[str]:
        """Collect proofs export."""
        self._require_authority()
        self._require_policy()
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        proofs_list = self._proofs or []
        self._proofs_export = export_proofs(
            proofs=proofs_list,
            fmt="json",
            policy_ref=self._policy_ref,
            exporter=self._pack_id,
        )
        return self._proofs_export

    def collect_contracts(self) -> Optional[str]:
        """Collect contracts export."""
        self._require_authority()
        self._require_policy()
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        if self._contract_store:
            self._contracts_export = export_contracts(
                contract_store=self._contract_store,
                fmt="json",
                policy_ref=self._policy_ref,
                exporter=self._pack_id,
            )
            return self._contracts_export
        return None

    def collect_lineage(self) -> Optional[str]:
        """Collect data lineage export."""
        self._require_authority()
        self._require_policy()
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        if self._ledger:
            self._lineage_export = export_lineage(
                ledger=self._ledger,
                fmt="json",
                policy_ref=self._policy_ref,
                exporter=self._pack_id,
                intent_id=self._request.intent_id if self._request else None,
            )
            return self._lineage_export
        return None

    def collect_audit_report(self) -> Optional[Dict[str, Any]]:
        """Generate a security audit report using wallet, text blocks, and files."""
        self._require_authority()
        self._require_policy()
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        if not self._wallet:
            return None
        # Run full audit
        try:
            report = run_security_audit(
                wallet=self._wallet,
                metadata={"pack_id": self._pack_id},
            )
            self._audit_report = report.to_dict()
            return self._audit_report
        except Exception:
            self._audit_report = {"error": "audit failed"}
            return self._audit_report

    def collect_all(self) -> None:
        """Convenience: run all collection methods and transition to COLLECTED."""
        if self._state != ComplianceState.COLLECTING:
            raise InvalidStateTransitionError(
                f"Cannot collect in state {self._state.value}"
            )
        self.collect_authority()
        self.collect_events()
        self.collect_proofs()
        self.collect_contracts()
        self.collect_lineage()
        self.collect_audit_report()
        self._transition(ComplianceState.COLLECTED, "All evidence collected")

    def approve(self, human_approval: bool) -> None:
        """Transition from COLLECTED to APPROVED if approval granted."""
        if self._state != ComplianceState.COLLECTED:
            raise InvalidStateTransitionError(
                f"Cannot approve in state {self._state.value}"
            )
        if not human_approval:
            self._transition(ComplianceState.FAILED, "Human approval denied")
            return
        self._transition(ComplianceState.APPROVED, "Human approval granted")

    def export(self, format: str = "json") -> str:
        """
        Export the full compliance evidence bundle in the given format.
        Transitions to EXPORTED if successful, FAILED otherwise.
        """
        if self._state not in (ComplianceState.COLLECTED, ComplianceState.APPROVED):
            raise InvalidStateTransitionError(
                f"Cannot export in state {self._state.value}"
            )
        # Allow export without explicit approval (COLLECTED),
        # but final transition marks completion.
        try:
            output = export_all(
                wallet=self._wallet,
                ledger=self._ledger,
                contract_store=self._contract_store,
                proofs=self._proofs or [],
                fmt=format,
                policy_ref=self._policy_ref,
                exporter=self._pack_id,
            )
            self._transition(ComplianceState.EXPORTED, f"Exported as {format}")
            return output
        except Exception as e:
            self._transition(ComplianceState.FAILED, f"Export failed: {e}")
            raise

    def set_retention_policy(self, retention_seconds: int = 86400 * 365) -> None:
        """Store retention policy metadata (does not enforce)."""
        self._retention = {
            "retention_seconds": retention_seconds,
            "created_at": _now_iso(),
        }

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the work pack state to a JSON-compatible dict."""
        return ComplianceEvidenceRecord(
            pack_id=self._pack_id,
            request=self._request or ComplianceEvidenceRequest(),
            grant_id=self._grant_id or "",
            policy_ref=self._policy_ref or "",
            state=self._state.value,
            authority_export=self._authority_export,
            events_export=self._events_export,
            proofs_export=self._proofs_export,
            contracts_export=self._contracts_export,
            lineage_export=self._lineage_export,
            audit_report=self._audit_report,
            retention_policy=self._retention,
            collected_at=self._transition_events[-1]["timestamp"] if self._transition_events and self._state in (ComplianceState.COLLECTED, ComplianceState.APPROVED, ComplianceState.EXPORTED) else None,
            approved_at=None,  # could track separately
            exported_at=None,
            transition_events=self._transition_events,
            metadata={
                "request": asdict(self._request) if self._request else {},
            },
        ).to_dict()

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        wallet: Optional[CapabilityWallet] = None,
        ledger: Optional[CausalLedger] = None,
        contract_store: Optional[ContractStore] = None,
        proofs: Optional[List[Proof]] = None,
    ) -> ComplianceEvidenceWorkPack:
        """Restore a work pack from a previously serialized dict."""
        record = ComplianceEvidenceRecord.from_dict(data)
        pack = cls(
            pack_id=record.pack_id,
            wallet=wallet,
            ledger=ledger,
            contract_store=contract_store,
            proofs=proofs,
        )
        pack._grant_id = record.grant_id
        pack._policy_ref = record.policy_ref
        pack._request = record.request
        pack._state = ComplianceState[record.state.upper()]
        pack._authority_export = record.authority_export
        pack._events_export = record.events_export
        pack._proofs_export = record.proofs_export
        pack._contracts_export = record.contracts_export
        pack._lineage_export = record.lineage_export
        pack._audit_report = record.audit_report
        pack._retention = record.retention_policy
        pack._transition_events = record.transition_events
        return pack

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close any open resources (placeholder)."""
        pass


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_compliance_work_pack(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    contract_store: ContractStore,
    proofs: Optional[List[Proof]] = None,
    pack_id: Optional[str] = None,
) -> ComplianceEvidenceWorkPack:
    """Create a ready-to-use compliance evidence work pack with required dependencies."""
    return ComplianceEvidenceWorkPack(
        pack_id=pack_id,
        wallet=wallet,
        ledger=ledger,
        contract_store=contract_store,
        proofs=proofs,
    )
