"""
Compliance exports: export authority, events, proofs, contracts, and data lineage.

Provides functions to export AI-native substrate state in structured formats
suitable for compliance, audit, and enterprise policy inspection. All exports
require explicit policy/capability/proof inputs where authority, side effects,
or cross-peer communication appear.
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TextIO

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.contract import Contract, ContractStore, ContractProof, ContractEvent
from agent_environment_lab.ai_native.proof_model import Proof


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXPORT_FORMATS = frozenset({"json", "csv", "jsonl"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ComplianceExportError(Exception):
    """Base exception for compliance export errors."""
    pass


class UnsupportedFormatError(ComplianceExportError):
    """Raised when an unsupported export format is requested."""

    def __init__(self, fmt: str) -> None:
        self.fmt = fmt
        super().__init__(f"Unsupported export format: {fmt!r}. Supported: {sorted(EXPORT_FORMATS)}")


class ExportPolicyError(ComplianceExportError):
    """Raised when an export is denied by policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Export denied by policy: {reason}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportManifest:
    """Metadata about an export operation."""
    export_id: str
    export_type: str  # "authority", "events", "proofs", "contracts", "lineage"
    format: str
    exported_at: str
    record_count: int
    policy_ref: str  # ai:// capability reference that authorized this export
    exporter: str  # identity of the exporter
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AuthorityExportRow:
    """A single row in an authority export."""
    grant_id: str
    intent_id: str
    token_id: str
    subject: str
    adapter: str
    allowed_actions: str  # JSON list
    granted_capabilities: str  # JSON list
    target_ids: Optional[str]  # JSON list or null
    caveats: str  # JSON list
    expires_at: str
    status: str
    parent_grant_id: Optional[str]
    created_at: str
    metadata: str  # JSON dict


@dataclass(frozen=True)
class EventExportRow:
    """A single row in an event export."""
    event_id: str
    event_type: str
    actor_id: str
    intent_id: str
    object_ref: str
    authority_ref: str
    evidence: str  # JSON dict
    before_state: str  # JSON dict
    after_state: str  # JSON dict
    verifier: str
    passed: Optional[str]  # "true", "false", or null
    created_at: str
    metadata: str  # JSON dict


@dataclass(frozen=True)
class ProofExportRow:
    """A single row in a proof export."""
    proof_id: str
    claim: str
    state: str
    confidence: float
    scope: Optional[str]  # JSON dict or null
    evidence: str  # JSON list
    witnesses: str  # JSON list
    verifier_results: str  # JSON list
    metadata: str  # JSON dict
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ContractExportRow:
    """A single row in a contract export."""
    contract_id: str
    requester_id: str
    provider_id: str
    task: str
    price: float
    currency: str
    authority_grant_id: str
    verifier: str
    deadline: str
    state: str
    created_at: str
    updated_at: str
    metadata: str  # JSON dict


@dataclass(frozen=True)
class LineageExportRow:
    """A single row in a data lineage export.

    Tracks how data flowed through the system: which event caused which
    state change, referencing the authority that authorized it.
    """
    lineage_id: str
    source_event_id: str
    target_object_ref: str
    action: str
    actor_id: str
    authority_ref: str
    timestamp: str
    metadata: str  # JSON dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _serialize_json(value: Any) -> str:
    """Serialize a value to a JSON string, handling non-serializable types."""
    return json.dumps(value, default=str, sort_keys=True)


def _write_jsonl(rows: List[Any], file: TextIO) -> None:
    """Write rows as JSONL (one JSON object per line)."""
    for row in rows:
        file.write(_serialize_json(asdict(row)) + "\n")


def _write_csv(rows: List[Any], fieldnames: List[str], file: TextIO) -> None:
    """Write rows as CSV with header."""
    writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))


def _write_json(rows: List[Any], file: TextIO) -> None:
    """Write rows as a JSON array."""
    json.dump([asdict(r) for r in rows], file, default=str, indent=2)


# ---------------------------------------------------------------------------
# Export functions
# ---------------------------------------------------------------------------


def export_authority(
    wallet: CapabilityWallet,
    fmt: str = "json",
    policy_ref: str = "",
    exporter: str = "",
    intent_id: Optional[str] = None,
    status: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export authority grants from a CapabilityWallet.

    Args:
        wallet: The CapabilityWallet to export from.
        fmt: Output format: "json", "csv", or "jsonl".
        policy_ref: The ai:// capability reference that authorizes this export.
        exporter: Identity of the exporter.
        intent_id: Optional filter by intent_id.
        status: Optional filter by grant status ("active", "revoked", "expired").
        metadata: Optional metadata to include in the export manifest.

    Returns:
        A string containing the exported data.

    Raises:
        UnsupportedFormatError: If fmt is not supported.
        ExportPolicyError: If policy_ref is empty (policy requirement).
    """
    if fmt not in EXPORT_FORMATS:
        raise UnsupportedFormatError(fmt)

    if not policy_ref:
        raise ExportPolicyError("policy_ref is required to authorize authority export")

    grants = wallet.list(intent_id=intent_id, status=status)
    rows: List[AuthorityExportRow] = []
    for g in grants:
        rows.append(AuthorityExportRow(
            grant_id=g.grant_id,
            intent_id=g.intent_id,
            token_id=g.token_id,
            subject=g.subject,
            adapter=g.adapter,
            allowed_actions=_serialize_json(list(g.allowed_actions)),
            granted_capabilities=_serialize_json(list(g.granted_capabilities)),
            target_ids=_serialize_json(list(g.target_ids)) if g.target_ids else None,
            caveats=_serialize_json(list(g.caveats)),
            expires_at=g.expires_at,
            status=g.status,
            parent_grant_id=g.parent_grant_id,
            created_at=g.created_at,
            metadata=_serialize_json(g.metadata),
        ))

    manifest = ExportManifest(
        export_id=_generate_id(),
        export_type="authority",
        format=fmt,
        exported_at=_now_iso(),
        record_count=len(rows),
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata or {},
    )

    output = io.StringIO()
    if fmt == "json":
        _write_json(rows, output)
    elif fmt == "csv":
        fieldnames = [f.name for f in AuthorityExportRow.__dataclass_fields__.values()]
        _write_csv(rows, fieldnames, output)
    elif fmt == "jsonl":
        _write_jsonl(rows, output)

    return output.getvalue()


def export_events(
    ledger: CausalLedger,
    fmt: str = "json",
    policy_ref: str = "",
    exporter: str = "",
    event_type: Optional[str] = None,
    actor_id: Optional[str] = None,
    intent_id: Optional[str] = None,
    object_ref: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export causal events from a CausalLedger.

    Args:
        ledger: The CausalLedger to export from.
        fmt: Output format: "json", "csv", or "jsonl".
        policy_ref: The ai:// capability reference that authorizes this export.
        exporter: Identity of the exporter.
        event_type: Optional filter by event_type.
        actor_id: Optional filter by actor_id.
        intent_id: Optional filter by intent_id.
        object_ref: Optional filter by object_ref.
        metadata: Optional metadata to include in the export manifest.

    Returns:
        A string containing the exported data.

    Raises:
        UnsupportedFormatError: If fmt is not supported.
        ExportPolicyError: If policy_ref is empty (policy requirement).
    """
    if fmt not in EXPORT_FORMATS:
        raise UnsupportedFormatError(fmt)

    if not policy_ref:
        raise ExportPolicyError("policy_ref is required to authorize event export")

    events = ledger.list(
        event_type=event_type,
        actor_id=actor_id,
        intent_id=intent_id,
        object_ref=object_ref,
    )
    rows: List[EventExportRow] = []
    for e in events:
        passed_str: Optional[str] = None
        if e.passed is not None:
            passed_str = "true" if e.passed else "false"
        rows.append(EventExportRow(
            event_id=e.event_id,
            event_type=e.event_type,
            actor_id=e.actor_id,
            intent_id=e.intent_id,
            object_ref=e.object_ref,
            authority_ref=e.authority_ref,
            evidence=_serialize_json(e.evidence),
            before_state=_serialize_json(e.before_state),
            after_state=_serialize_json(e.after_state),
            verifier=e.verifier,
            passed=passed_str,
            created_at=e.created_at,
            metadata=_serialize_json(e.metadata),
        ))

    manifest = ExportManifest(
        export_id=_generate_id(),
        export_type="events",
        format=fmt,
        exported_at=_now_iso(),
        record_count=len(rows),
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata or {},
    )

    output = io.StringIO()
    if fmt == "json":
        _write_json(rows, output)
    elif fmt == "csv":
        fieldnames = [f.name for f in EventExportRow.__dataclass_fields__.values()]
        _write_csv(rows, fieldnames, output)
    elif fmt == "jsonl":
        _write_jsonl(rows, output)

    return output.getvalue()


def export_proofs(
    proofs: List[Proof],
    fmt: str = "json",
    policy_ref: str = "",
    exporter: str = "",
    state: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export proofs.

    Args:
        proofs: List of Proof objects to export.
        fmt: Output format: "json", "csv", or "jsonl".
        policy_ref: The ai:// capability reference that authorizes this export.
        exporter: Identity of the exporter.
        state: Optional filter by proof state.
        metadata: Optional metadata to include in the export manifest.

    Returns:
        A string containing the exported data.

    Raises:
        UnsupportedFormatError: If fmt is not supported.
        ExportPolicyError: If policy_ref is empty (policy requirement).
    """
    if fmt not in EXPORT_FORMATS:
        raise UnsupportedFormatError(fmt)

    if not policy_ref:
        raise ExportPolicyError("policy_ref is required to authorize proof export")

    filtered = [p for p in proofs if state is None or p.state == state]
    rows: List[ProofExportRow] = []
    for p in filtered:
        rows.append(ProofExportRow(
            proof_id=p.proof_id,
            claim=p.claim,
            state=p.state,
            confidence=p.confidence,
            scope=_serialize_json(p.scope) if p.scope else None,
            evidence=_serialize_json(p.evidence),
            witnesses=_serialize_json(p.witnesses),
            verifier_results=_serialize_json(p.verifier_results),
            metadata=_serialize_json(p.metadata),
            created_at=p.created_at,
            updated_at=p.updated_at,
        ))

    manifest = ExportManifest(
        export_id=_generate_id(),
        export_type="proofs",
        format=fmt,
        exported_at=_now_iso(),
        record_count=len(rows),
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata or {},
    )

    output = io.StringIO()
    if fmt == "json":
        _write_json(rows, output)
    elif fmt == "csv":
        fieldnames = [f.name for f in ProofExportRow.__dataclass_fields__.values()]
        _write_csv(rows, fieldnames, output)
    elif fmt == "jsonl":
        _write_jsonl(rows, output)

    return output.getvalue()


def export_contracts(
    contract_store: ContractStore,
    fmt: str = "json",
    policy_ref: str = "",
    exporter: str = "",
    state: Optional[str] = None,
    include_events: bool = False,
    include_proofs: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export contracts from a ContractStore.

    Args:
        contract_store: The ContractStore to export from.
        fmt: Output format: "json", "csv", or "jsonl".
        policy_ref: The ai:// capability reference that authorizes this export.
        exporter: Identity of the exporter.
        state: Optional filter by contract state.
        include_events: If True, include contract events in the export.
        include_proofs: If True, include contract proofs in the export.
        metadata: Optional metadata to include in the export manifest.

    Returns:
        A string containing the exported data.

    Raises:
        UnsupportedFormatError: If fmt is not supported.
        ExportPolicyError: If policy_ref is empty (policy requirement).
    """
    if fmt not in EXPORT_FORMATS:
        raise UnsupportedFormatError(fmt)

    if not policy_ref:
        raise ExportPolicyError("policy_ref is required to authorize contract export")

    contracts = contract_store.list(state=state)
    rows: List[ContractExportRow] = []
    for c in contracts:
        rows.append(ContractExportRow(
            contract_id=c.contract_id,
            requester_id=c.requester_id,
            provider_id=c.provider_id,
            task=c.task,
            price=c.price,
            currency=c.currency,
            authority_grant_id=c.authority_grant_id,
            verifier=c.verifier,
            deadline=c.deadline,
            state=c.state,
            created_at=c.created_at,
            updated_at=c.updated_at,
            metadata=_serialize_json(c.metadata),
        ))

    # Build output with optional events and proofs
    output_data: Dict[str, Any] = {
        "contracts": [asdict(r) for r in rows],
        "count": len(rows),
    }

    if include_events:
        all_events: List[Dict[str, Any]] = []
        for c in contracts:
            evts = contract_store.events(c.contract_id)
            for evt in evts:
                all_events.append({
                    "contract_id": c.contract_id,
                    "kind": evt.kind,
                    "ts": evt.ts,
                    "data": evt.data,
                })
        output_data["events"] = all_events
        output_data["event_count"] = len(all_events)

    if include_proofs:
        all_proofs: List[Dict[str, Any]] = []
        for c in contracts:
            prfs = contract_store.proofs(c.contract_id)
            for prf in prfs:
                all_proofs.append({
                    "contract_id": c.contract_id,
                    "proof_id": prf.proof_id,
                    "proof": prf.proof,
                    "passed": prf.passed,
                    "submitted_at": prf.submitted_at,
                })
        output_data["proofs"] = all_proofs
        output_data["proof_count"] = len(all_proofs)

    manifest = ExportManifest(
        export_id=_generate_id(),
        export_type="contracts",
        format=fmt,
        exported_at=_now_iso(),
        record_count=len(rows),
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata or {},
    )

    output = io.StringIO()
    if fmt == "json":
        json.dump(output_data, output, default=str, indent=2)
    elif fmt == "csv":
        fieldnames = [f.name for f in ContractExportRow.__dataclass_fields__.values()]
        _write_csv(rows, fieldnames, output)
    elif fmt == "jsonl":
        _write_jsonl(rows, output)

    return output.getvalue()


def export_lineage(
    ledger: CausalLedger,
    fmt: str = "json",
    policy_ref: str = "",
    exporter: str = "",
    intent_id: Optional[str] = None,
    object_ref: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export data lineage from a CausalLedger.

    Data lineage tracks how data flowed through the system: which event
    caused which state change, referencing the authority that authorized it.

    Args:
        ledger: The CausalLedger to export from.
        fmt: Output format: "json", "csv", or "jsonl".
        policy_ref: The ai:// capability reference that authorizes this export.
        exporter: Identity of the exporter.
        intent_id: Optional filter by intent_id.
        object_ref: Optional filter by object_ref.
        metadata: Optional metadata to include in the export manifest.

    Returns:
        A string containing the exported data.

    Raises:
        UnsupportedFormatError: If fmt is not supported.
        ExportPolicyError: If policy_ref is empty (policy requirement).
    """
    if fmt not in EXPORT_FORMATS:
        raise UnsupportedFormatError(fmt)

    if not policy_ref:
        raise ExportPolicyError("policy_ref is required to authorize lineage export")

    events = ledger.list(
        intent_id=intent_id,
        object_ref=object_ref,
    )
    rows: List[LineageExportRow] = []
    for e in events:
        rows.append(LineageExportRow(
            lineage_id=_generate_id(),
            source_event_id=e.event_id,
            target_object_ref=e.object_ref,
            action=e.event_type,
            actor_id=e.actor_id,
            authority_ref=e.authority_ref,
            timestamp=e.created_at,
            metadata=_serialize_json({
                "intent_id": e.intent_id,
                "before_state": e.before_state,
                "after_state": e.after_state,
                "evidence": e.evidence,
                "verifier": e.verifier,
                "passed": e.passed,
            }),
        ))

    manifest = ExportManifest(
        export_id=_generate_id(),
        export_type="lineage",
        format=fmt,
        exported_at=_now_iso(),
        record_count=len(rows),
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata or {},
    )

    output = io.StringIO()
    if fmt == "json":
        _write_json(rows, output)
    elif fmt == "csv":
        fieldnames = [f.name for f in LineageExportRow.__dataclass_fields__.values()]
        _write_csv(rows, fieldnames, output)
    elif fmt == "jsonl":
        _write_jsonl(rows, output)

    return output.getvalue()


# ---------------------------------------------------------------------------
# Combined export
# ---------------------------------------------------------------------------


def export_all(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    contract_store: ContractStore,
    proofs: List[Proof],
    fmt: str = "json",
    policy_ref: str = "",
    exporter: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Export all compliance data (authority, events, proofs, contracts, lineage) in one call.

    Args:
        wallet: The CapabilityWallet to export from.
        ledger: The CausalLedger to export from.
        contract_store: The ContractStore to export from.
        proofs: List of Proof objects to export.
        fmt: Output format: "json", "csv", or "jsonl".
        policy_ref: The ai:// capability reference that authorizes this export.
        exporter: Identity of the exporter.
        metadata: Optional metadata to include in the export manifest.

    Returns:
        A string containing the exported data as a JSON object with keys
        for each export type.

    Raises:
        UnsupportedFormatError: If fmt is not supported.
        ExportPolicyError: If policy_ref is empty (policy requirement).
    """
    if fmt not in EXPORT_FORMATS:
        raise UnsupportedFormatError(fmt)

    if not policy_ref:
        raise ExportPolicyError("policy_ref is required to authorize compliance export")

    authority_data = export_authority(
        wallet=wallet,
        fmt="json",
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata,
    )
    events_data = export_events(
        ledger=ledger,
        fmt="json",
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata,
    )
    proofs_data = export_proofs(
        proofs=proofs,
        fmt="json",
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata,
    )
    contracts_data = export_contracts(
        contract_store=contract_store,
        fmt="json",
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata,
    )
    lineage_data = export_lineage(
        ledger=ledger,
        fmt="json",
        policy_ref=policy_ref,
        exporter=exporter,
        metadata=metadata,
    )

    combined = {
        "export_id": _generate_id(),
        "export_type": "all",
        "format": fmt,
        "exported_at": _now_iso(),
        "policy_ref": policy_ref,
        "exporter": exporter,
        "metadata": metadata or {},
        "authority": json.loads(authority_data),
        "events": json.loads(events_data),
        "proofs": json.loads(proofs_data),
        "contracts": json.loads(contracts_data),
        "lineage": json.loads(lineage_data),
    }

    output = io.StringIO()
    json.dump(combined, output, default=str, indent=2)
    return output.getvalue()
