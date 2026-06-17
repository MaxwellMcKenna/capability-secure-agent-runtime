"""
Compliance evidence package: produce audit packages for authority, data lineage,
proof, contracts, approvals, memory, and revocation.

Provides dataclasses and a packager that collects structured evidence from
existing AI-native stores, bundles them into a signed, verifiable package,
and supports serialization for compliance and audit workflows.

All authority-sensitive collection methods require explicit policy_ref
(an ai:// capability reference) as proof of authorization. State transitions
are explicitly modeled so later waves can inspect, replay, or verify them.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.object_ref import is_object_ref

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PACKAGE_VERSION = "1.0.0"
SIGNATURE_ALGORITHM = "HMAC-SHA256"
DEFAULT_DIGEST = "sha256"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ComplianceEvidencePackageError(Exception):
    """Base exception for compliance evidence package errors."""
    pass


class MissingPolicyError(ComplianceEvidencePackageError):
    """Raised when a required policy reference is missing."""

    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"Operation '{operation}' requires a valid policy_ref")


class PackageIntegrityError(ComplianceEvidencePackageError):
    """Raised when package integrity verification fails."""
    pass


class SignatureVerificationError(ComplianceEvidencePackageError):
    """Raised when package signature verification fails."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: Any) -> bytes:
    """Deterministic canonical JSON encoding for signing / hashing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _compute_hash(data: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(data)).hexdigest()


def _validate_policy_ref(ref: str, operation: str) -> None:
    """Validate that a policy reference string is a valid ai:// object ref."""
    if not ref or not is_object_ref(ref):
        raise MissingPolicyError(operation)


# ---------------------------------------------------------------------------
# Evidence items
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComplianceEvidenceItem:
    """A single piece of compliance evidence."""
    evidence_id: str
    category: str  # "authority", "event", "contract", "proof", "memory", "revocation"
    source_ref: str  # ai:// object reference identifying the source
    content: Dict[str, Any]
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComplianceEvidencePackage:
    """A signed, integrity-protected evidence package for compliance audit."""
    package_id: str
    version: str
    created_at: str
    policy_ref: str
    packager_identity: str
    evidence_items: Tuple[ComplianceEvidenceItem, ...]
    content_hash: str  # SHA-256 of canonicalized evidence_items list
    signature: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "package_id": self.package_id,
            "version": self.version,
            "created_at": self.created_at,
            "policy_ref": self.policy_ref,
            "packager_identity": self.packager_identity,
            "evidence_items": [item.to_dict() for item in self.evidence_items],
            "content_hash": self.content_hash,
            "signature": self.signature,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ComplianceEvidencePackage":
        items = tuple(
            ComplianceEvidenceItem(
                evidence_id=item["evidence_id"],
                category=item["category"],
                source_ref=item["source_ref"],
                content=item["content"],
                timestamp=item["timestamp"],
                metadata=item.get("metadata", {}),
            )
            for item in data["evidence_items"]
        )
        return cls(
            package_id=data["package_id"],
            version=data["version"],
            created_at=data["created_at"],
            policy_ref=data["policy_ref"],
            packager_identity=data["packager_identity"],
            evidence_items=items,
            content_hash=data["content_hash"],
            signature=data.get("signature", ""),
            metadata=data.get("metadata", {}),
        )

    def json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> "ComplianceEvidencePackage":
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Packager
# ---------------------------------------------------------------------------


class ComplianceEvidencePackager:
    """
    Collects evidence from AI-native stores and packages them into a signed,
    verifiable compliance evidence package.

    Authority-sensitive collection methods require a valid policy_ref
    (ai:// reference) as proof of authorization.

    State transitions:
        idle -> collecting (when methods are called) -> packaged (when package() called)
    """

    def __init__(self, packager_identity: str = "compliance-packager") -> None:
        self._packager_identity = packager_identity
        self._items: Dict[str, ComplianceEvidenceItem] = {}
        self._state = "idle"

    # ----------------------------------------------------------------
    # Collection methods
    # ----------------------------------------------------------------

    def collect_authority_evidence(
        self,
        wallet: CapabilityWallet,
        policy_ref: str,
        *,
        intent_id: Optional[str] = None,
    ) -> List[ComplianceEvidenceItem]:
        """
        Collect evidence about authority grants.

        Requires a valid policy_ref.
        """
        _validate_policy_ref(policy_ref, "collect_authority_evidence")
        self._state = "collecting"
        grants = wallet.list(intent_id=intent_id)
        items: List[ComplianceEvidenceItem] = []
        for g in grants:
            item = ComplianceEvidenceItem(
                evidence_id=_generate_id(),
                category="authority",
                source_ref=f"ai://capability/{g.grant_id}",
                content={
                    "grant_id": g.grant_id,
                    "intent_id": g.intent_id,
                    "token_id": g.token_id,
                    "subject": g.subject,
                    "adapter": g.adapter,
                    "allowed_actions": list(g.allowed_actions),
                    "granted_capabilities": list(g.granted_capabilities),
                    "target_ids": list(g.target_ids) if g.target_ids else None,
                    "caveats": list(g.caveats),
                    "expires_at": g.expires_at,
                    "status": g.status,
                    "created_at": g.created_at,
                },
                timestamp=_now_iso(),
                metadata={"policy_ref": policy_ref, "intent_id": intent_id},
            )
            self._items[item.evidence_id] = item
            items.append(item)
        return items

    def collect_event_evidence(
        self,
        ledger: CausalLedger,
        policy_ref: str,
        *,
        event_type: Optional[str] = None,
        actor_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        object_ref: Optional[str] = None,
    ) -> List[ComplianceEvidenceItem]:
        """
        Collect evidence from the causal event ledger.

        Requires a valid policy_ref.
        """
        _validate_policy_ref(policy_ref, "collect_event_evidence")
        self._state = "collecting"
        events = ledger.list(
            event_type=event_type,
            actor_id=actor_id,
            intent_id=intent_id,
            object_ref=object_ref,
        )
        items: List[ComplianceEvidenceItem] = []
        for ev in events:
            item = ComplianceEvidenceItem(
                evidence_id=_generate_id(),
                category="event",
                source_ref=ev.object_ref or f"ai://event/{ev.event_id}",
                content={
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "actor_id": ev.actor_id,
                    "intent_id": ev.intent_id,
                    "object_ref": ev.object_ref,
                    "authority_ref": ev.authority_ref,
                    "evidence": dict(ev.evidence),
                    "before_state": dict(ev.before_state),
                    "after_state": dict(ev.after_state),
                    "verifier": ev.verifier,
                    "passed": ev.passed,
                    "created_at": ev.created_at,
                },
                timestamp=_now_iso(),
                metadata={"policy_ref": policy_ref, "filters": {
                    "event_type": event_type,
                    "actor_id": actor_id,
                    "intent_id": intent_id,
                    "object_ref": object_ref,
                }},
            )
            self._items[item.evidence_id] = item
            items.append(item)
        return items

    def collect_contract_evidence(
        self,
        contract_store: ContractStore,
        policy_ref: str,
        *,
        state: Optional[str] = None,
        include_events: bool = False,
        include_proofs: bool = False,
    ) -> List[ComplianceEvidenceItem]:
        """
        Collect evidence from the contract store.

        Requires a valid policy_ref.
        """
        _validate_policy_ref(policy_ref, "collect_contract_evidence")
        self._state = "collecting"
        contracts = contract_store.list(state=state)
        items: List[ComplianceEvidenceItem] = []
        for c in contracts:
            content: Dict[str, Any] = {
                "contract_id": c.contract_id,
                "requester_id": c.requester_id,
                "provider_id": c.provider_id,
                "task": c.task,
                "price": c.price,
                "currency": c.currency,
                "authority_grant_id": c.authority_grant_id,
                "verifier": c.verifier,
                "deadline": c.deadline,
                "state": c.state,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
            }
            if include_events:
                evts = contract_store.events(c.contract_id)
                content["events"] = [
                    {"kind": evt.kind, "ts": evt.ts, "data": evt.data}
                    for evt in evts
                ]
            if include_proofs:
                prfs = contract_store.proofs(c.contract_id)
                content["proofs"] = [
                    {
                        "proof_id": prf.proof_id,
                        "proof": prf.proof,
                        "passed": prf.passed,
                        "submitted_at": prf.submitted_at,
                    }
                    for prf in prfs
                ]

            item = ComplianceEvidenceItem(
                evidence_id=_generate_id(),
                category="contract",
                source_ref=f"ai://contract/{c.contract_id}",
                content=content,
                timestamp=_now_iso(),
                metadata={"policy_ref": policy_ref, "state_filter": state},
            )
            self._items[item.evidence_id] = item
            items.append(item)
        return items

    def collect_proof_evidence(
        self,
        proofs: Iterable[Proof],
        policy_ref: str,
    ) -> List[ComplianceEvidenceItem]:
        """
        Collect evidence from proof objects.

        Requires a valid policy_ref.
        """
        _validate_policy_ref(policy_ref, "collect_proof_evidence")
        self._state = "collecting"
        items: List[ComplianceEvidenceItem] = []
        for p in proofs:
            item = ComplianceEvidenceItem(
                evidence_id=_generate_id(),
                category="proof",
                source_ref=f"ai://proof/{p.proof_id}",
                content={
                    "proof_id": p.proof_id,
                    "claim": p.claim,
                    "state": p.state,
                    "confidence": p.confidence,
                    "scope": p.scope,
                    "evidence": p.evidence,
                    "witnesses": p.witnesses,
                    "verifier_results": p.verifier_results,
                    "created_at": p.created_at,
                    "updated_at": p.updated_at,
                },
                timestamp=_now_iso(),
                metadata={"policy_ref": policy_ref},
            )
            self._items[item.evidence_id] = item
            items.append(item)
        return items

    def collect_memory_evidence(
        self,
        miner: CausalMemoryMiner,
        policy_ref: str,
    ) -> List[ComplianceEvidenceItem]:
        """
        Collect evidence from the causal memory miner (insights).

        Requires a valid policy_ref.
        """
        _validate_policy_ref(policy_ref, "collect_memory_evidence")
        self._state = "collecting"
        insights = miner.summarize()
        items: List[ComplianceEvidenceItem] = []
        for ins in insights:
            item = ComplianceEvidenceItem(
                evidence_id=_generate_id(),
                category="memory",
                source_ref=f"ai://memory/{ins.details.get('actor_id', ins.insight_type)}",
                content={
                    "insight_type": ins.insight_type,
                    "label": ins.label,
                    "count": ins.count,
                    "details": ins.details,
                },
                timestamp=_now_iso(),
                metadata={"policy_ref": policy_ref},
            )
            self._items[item.evidence_id] = item
            items.append(item)
        return items

    def collect_revocation_evidence(
        self,
        wallet: CapabilityWallet,
        policy_ref: str,
    ) -> List[ComplianceEvidenceItem]:
        """
        Collect evidence about revoked grants (revocation record).

        Requires a valid policy_ref.
        """
        _validate_policy_ref(policy_ref, "collect_revocation_evidence")
        self._state = "collecting"
        revoked_grants = wallet.list(status="revoked")
        items: List[ComplianceEvidenceItem] = []
        for g in revoked_grants:
            item = ComplianceEvidenceItem(
                evidence_id=_generate_id(),
                category="revocation",
                source_ref=f"ai://capability/{g.grant_id}",
                content={
                    "grant_id": g.grant_id,
                    "intent_id": g.intent_id,
                    "subject": g.subject,
                    "adapter": g.adapter,
                    "allowed_actions": list(g.allowed_actions),
                    "granted_capabilities": list(g.granted_capabilities),
                    "expires_at": g.expires_at,
                    "status": g.status,
                    "created_at": g.created_at,
                },
                timestamp=_now_iso(),
                metadata={"policy_ref": policy_ref},
            )
            self._items[item.evidence_id] = item
            items.append(item)
        return items

    # ----------------------------------------------------------------
    # Packaging
    # ----------------------------------------------------------------

    def package(
        self,
        policy_ref: str,
        secret: Optional[bytes] = None,
        *,
        package_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ComplianceEvidencePackage:
        """
        Create a signed and hash-protected compliance evidence package from
        all collected evidence items.

        Args:
            policy_ref: The ai:// capability reference that authorizes this package.
            secret: Optional HMAC secret key to sign the package.
            package_id: Optional explicit package ID.
            metadata: Optional metadata dict.

        Returns:
            A ComplianceEvidencePackage with content hash and optional signature.

        Raises:
            MissingPolicyError: If policy_ref is missing or invalid.
        """
        _validate_policy_ref(policy_ref, "package")
        self._state = "packaged"

        items = tuple(self._items.values())
        # Compute content hash over the list of evidence items (canonical)
        items_data = [item.to_dict() for item in items]
        content_hash = _compute_hash({"items": items_data})

        pkg = ComplianceEvidencePackage(
            package_id=package_id or _generate_id(),
            version=PACKAGE_VERSION,
            created_at=_now_iso(),
            policy_ref=policy_ref,
            packager_identity=self._packager_identity,
            evidence_items=items,
            content_hash=content_hash,
            signature="",
            metadata=metadata or {},
        )

        if secret is not None:
            pkg = sign_package(pkg, secret)

        return pkg

    def clear(self) -> None:
        """Clear all collected evidence items."""
        self._items.clear()
        self._state = "idle"

    @property
    def collected_count(self) -> int:
        return len(self._items)


# ---------------------------------------------------------------------------
# Package signing and verification
# ---------------------------------------------------------------------------


def sign_package(
    pkg: ComplianceEvidencePackage,
    secret: bytes,
) -> ComplianceEvidencePackage:
    """
    Sign an evidence package with HMAC-SHA256.

    The signature covers all fields except the signature itself.
    Returns a new package with the signature field populated.
    """
    data = _canonical_json({
        "package_id": pkg.package_id,
        "version": pkg.version,
        "created_at": pkg.created_at,
        "policy_ref": pkg.policy_ref,
        "packager_identity": pkg.packager_identity,
        "evidence_items": [item.to_dict() for item in pkg.evidence_items],
        "content_hash": pkg.content_hash,
        "metadata": pkg.metadata,
    })
    signature = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return ComplianceEvidencePackage(
        package_id=pkg.package_id,
        version=pkg.version,
        created_at=pkg.created_at,
        policy_ref=pkg.policy_ref,
        packager_identity=pkg.packager_identity,
        evidence_items=pkg.evidence_items,
        content_hash=pkg.content_hash,
        signature=signature,
        metadata=pkg.metadata,
    )


def verify_package(
    pkg: ComplianceEvidencePackage,
    secret: bytes,
) -> bool:
    """
    Verify the HMAC-SHA256 signature and content integrity of an evidence package.

    Returns True if the signature is valid and the content hash matches
    the evidence items, False otherwise.
    """
    if not pkg.signature:
        return False

    data = _canonical_json({
        "package_id": pkg.package_id,
        "version": pkg.version,
        "created_at": pkg.created_at,
        "policy_ref": pkg.policy_ref,
        "packager_identity": pkg.packager_identity,
        "evidence_items": [item.to_dict() for item in pkg.evidence_items],
        "content_hash": pkg.content_hash,
        "metadata": pkg.metadata,
    })
    expected_signature = hmac.new(secret, data, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_signature, pkg.signature):
        return False

    # Verify content hash
    items_data = [item.to_dict() for item in pkg.evidence_items]
    computed_hash = _compute_hash({"items": items_data})
    if not hmac.compare_digest(computed_hash, pkg.content_hash):
        return False

    return True


# ---------------------------------------------------------------------------
# Convenience: create an empty package
# ---------------------------------------------------------------------------


def empty_package(
    policy_ref: str,
    packager_identity: str = "compliance-packager",
    secret: Optional[bytes] = None,
) -> ComplianceEvidencePackage:
    """
    Create an empty (no evidence) signed compliance package.
    Useful for baseline or attestation-only use cases.
    """
    packager = ComplianceEvidencePackager(packager_identity=packager_identity)
    return packager.package(policy_ref=policy_ref, secret=secret)


__all__ = [
    "ComplianceEvidenceItem",
    "ComplianceEvidencePackage",
    "ComplianceEvidencePackager",
    "ComplianceEvidencePackageError",
    "MissingPolicyError",
    "PackageIntegrityError",
    "SignatureVerificationError",
    "sign_package",
    "verify_package",
    "empty_package",
]
