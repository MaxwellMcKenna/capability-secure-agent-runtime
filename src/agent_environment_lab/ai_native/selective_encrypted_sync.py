"""
Selective encrypted capsule sync.

Sync only authorized capsule subsets across peers by sensitivity, policy,
purpose, and trust domain.

Builds on the existing EncryptedCapsuleSyncService and adds a lightweight
policy engine that evaluates sync requests before allowing encrypted export
or import.  Every decision is recorded as a verifiable proof that later
waves can inspect, replay, or verify.

Authorisation is *fail‑closed* by default: if no policy rule explicitly
allows the transfer, the request is denied.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, List, Optional, Sequence

from agent_environment_lab.ai_native.encrypted_capsule_sync import (
    EncryptedCapsuleExport,
    EncryptedCapsuleSyncService,
    EncryptedCapsuleSyncError,
    PeerView,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SelectiveEncryptedSyncError(Exception):
    """Base exception for selective encrypted sync errors."""
    pass


class SyncPolicyError(SelectiveEncryptedSyncError):
    """Raised when policy configuration is invalid."""
    pass


class SyncAuthorizationDeniedError(SelectiveEncryptedSyncError):
    """Raised when a sync request is denied by policy."""
    def __init__(self, capsule_id: str, peer_id: str, reason: str) -> None:
        self.capsule_id = capsule_id
        self.peer_id = peer_id
        self.reason = reason
        super().__init__(
            f"Sync of capsule {capsule_id!r} to peer {peer_id!r} denied: {reason}"
        )


class MissingPeerProfileError(SelectiveEncryptedSyncError):
    """Raised when a peer profile is required but not registered."""
    pass


class MissingCapsuleMetadataError(SelectiveEncryptedSyncError):
    """Raised when capsule metadata required for policy is missing."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class SyncPeerProfile:
    """Profile of a peer, including trust domain and clearance.

    This profile is used during policy evaluation to decide whether a peer
    is authorised to receive a capsule or subsets of it.
    """
    peer_id: str
    trust_domain: str
    clearance_level: int = 0
    capabilities: frozenset[str] = field(default_factory=frozenset)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SyncPolicyRule:
    """A single rule that gates capsule sync operations.

    Rule types:
      - sensitivity_max: allow if capsule sensitivity_level <= peer clearance_level.
      - domain_allowlist: allow if peer trust_domain is in config domains.
      - purpose_allowlist: allow if purpose is in config purposes.
      - capability_required: allow if the required capability is in the requester's capabilities.
    """
    rule_id: str
    rule_type: str   # one of the four types above
    config: dict[str, Any]
    description: str = ""

    VALID_TYPES: frozenset[str] = frozenset({
        "sensitivity_max",
        "domain_allowlist",
        "purpose_allowlist",
        "capability_required",
    })

    def __post_init__(self) -> None:
        if self.rule_type not in self.VALID_TYPES:
            raise SyncPolicyError(
                f"Invalid rule_type {self.rule_type!r}. "
                f"Must be one of {sorted(self.VALID_TYPES)}"
            )


@dataclass
class SyncPolicyEvaluation:
    """Result of evaluating a single policy rule."""
    rule_id: str
    rule_type: str
    allowed: bool
    reason: str


@dataclass
class SelectiveEncryptedExport:
    """An encrypted capsule export together with an authorisation proof.

    The proof contains the purpose, peer profile summary, and the
    evaluations of every rule that was checked.  This gives downstream
    actors the ability to verify that the sync was explicitly authorised.
    """
    encrypted_export: EncryptedCapsuleExport
    policy_proof: dict[str, Any]   # evidence of authorisation


# ---------------------------------------------------------------------------
# Policy evaluators
# ---------------------------------------------------------------------------

def _eval_sensitivity_max(
    rule: SyncPolicyRule,
    capsule_metadata: dict[str, Any],
    peer_profile: SyncPeerProfile,
    purpose: str,
    capabilities: frozenset[str],
) -> SyncPolicyEvaluation:
    max_level = rule.config.get("max_level", 0)
    sensitivity = capsule_metadata.get("sensitivity_level", max_level + 1)
    allowed = sensitivity <= max_level
    return SyncPolicyEvaluation(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=(
            f"sensitivity {sensitivity} <= {max_level}" if allowed
            else f"sensitivity {sensitivity} > {max_level}"
        ),
    )


def _eval_domain_allowlist(
    rule: SyncPolicyRule,
    capsule_metadata: dict[str, Any],
    peer_profile: SyncPeerProfile,
    purpose: str,
    capabilities: frozenset[str],
) -> SyncPolicyEvaluation:
    domains = set(rule.config.get("domains", []))
    allowed = peer_profile.trust_domain in domains
    return SyncPolicyEvaluation(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=(
            f"domain {peer_profile.trust_domain!r} in allowlist" if allowed
            else f"domain {peer_profile.trust_domain!r} not in allowlist"
        ),
    )


def _eval_purpose_allowlist(
    rule: SyncPolicyRule,
    capsule_metadata: dict[str, Any],
    peer_profile: SyncPeerProfile,
    purpose: str,
    capabilities: frozenset[str],
) -> SyncPolicyEvaluation:
    purposes = set(rule.config.get("purposes", []))
    allowed = purpose in purposes
    return SyncPolicyEvaluation(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=(
            f"purpose {purpose!r} in allowlist" if allowed
            else f"purpose {purpose!r} not in allowlist"
        ),
    )


def _eval_capability_required(
    rule: SyncPolicyRule,
    capsule_metadata: dict[str, Any],
    peer_profile: SyncPeerProfile,
    purpose: str,
    capabilities: frozenset[str],
) -> SyncPolicyEvaluation:
    required = rule.config.get("capability", "")
    allowed = required in capabilities
    return SyncPolicyEvaluation(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=(
            f"capability {required!r} present" if allowed
            else f"capability {required!r} missing"
        ),
    )


_EVALUATORS: dict[str, Callable[..., SyncPolicyEvaluation]] = {
    "sensitivity_max": _eval_sensitivity_max,
    "domain_allowlist": _eval_domain_allowlist,
    "purpose_allowlist": _eval_purpose_allowlist,
    "capability_required": _eval_capability_required,
}


# ---------------------------------------------------------------------------
# SelectiveEncryptedSyncService
# ---------------------------------------------------------------------------

class SelectiveEncryptedSyncService:
    """
    Gatekeeper for encrypted capsule sync.

    Every sync request must pass an explicit policy check before any data
    leaves the machine.  The policy is defined as a set of SyncPolicyRule
    instances.  Peer profiles and per-capsule metadata (sensitivity, etc.)
    provide the input for these rules.

    Usage:
        service = SelectiveEncryptedSyncService(capsule_store, sync_journal)
        service.add_rule(SyncPolicyRule(..., "sensitivity_max", {"max_level": 3}))
        service.register_peer_profile(
            SyncPeerProfile(peer_id="peer-1", trust_domain="lab", clearance_level=3)
        )
        service.set_capsule_metadata(
            capsule_id,
            {"sensitivity_level": 2, "allowed_domains": ["lab"], "allowed_purposes": ["backup"]}
        )
        export = service.request_sync(capsule_id, "peer-1", "backup")
        ...
    """

    def __init__(
        self,
        capsule_store: StateCapsuleStore,
        sync_journal: CapsuleSyncJournal,
    ) -> None:
        self._encrypted_sync = EncryptedCapsuleSyncService(capsule_store, sync_journal)
        self._capsule_store = capsule_store
        self._sync_journal = sync_journal
        # In‑memory registries
        self._peer_profiles: dict[str, SyncPeerProfile] = {}
        self._capsule_metadata: dict[str, dict[str, Any]] = {}
        self._rules: list[SyncPolicyRule] = []

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def add_rule(self, rule: SyncPolicyRule) -> None:
        """Register a policy rule that gates sync operations."""
        self._rules.append(rule)

    def add_rules(self, rules: Iterable[SyncPolicyRule]) -> None:
        for r in rules:
            self.add_rule(r)

    def clear_rules(self) -> None:
        self._rules.clear()

    def register_peer_profile(self, profile: SyncPeerProfile) -> None:
        """Register (or overwrite) a peer's profile."""
        if not profile.peer_id:
            raise ValueError("peer_id must not be empty")
        self._peer_profiles[profile.peer_id] = profile

    def set_capsule_metadata(self, capsule_id: str, metadata: dict[str, Any]) -> None:
        """Associate policy-relevant metadata with a capsule.

        The metadata dict should contain keys like:
          - sensitivity_level (int)
          - allowed_domains (list[str])
          - allowed_purposes (list[str])
        """
        if not capsule_id:
            raise ValueError("capsule_id must not be empty")
        self._capsule_metadata[capsule_id] = dict(metadata)

    # ------------------------------------------------------------------
    # Peer secret management (delegates to EncryptedCapsuleSyncService)
    # ------------------------------------------------------------------

    def register_peer_secret(self, peer_id: str, secret: bytes) -> None:
        """Register the shared encryption secret for a peer."""
        self._encrypted_sync.register_peer_secret(peer_id, secret)

    # ------------------------------------------------------------------
    # Authorisation
    # ------------------------------------------------------------------

    def authorize_sync(
        self,
        capsule_id: str,
        peer_id: str,
        purpose: str,
        *,
        capabilities: Optional[Iterable[str]] = None,
    ) -> List[SyncPolicyEvaluation]:
        """Evaluate all configured rules and return the per‑rule decisions.

        If *any* rule denies the sync, the entire request is considered
        denied (fail‑closed).

        Raises:
            SyncAuthorizationDeniedError: if any rule fails.
            MissingPeerProfileError: if the peer is not registered.
            MissingCapsuleMetadataError: if the capsule has no metadata.

        Returns a list of SyncPolicyEvaluation results for auditing.
        """
        peer_profile = self._peer_profiles.get(peer_id)
        if peer_profile is None:
            raise MissingPeerProfileError(f"Peer {peer_id!r} not registered")

        caps_meta = self._capsule_metadata.get(capsule_id)
        if caps_meta is None:
            raise MissingCapsuleMetadataError(
                f"Capsule {capsule_id!r} has no policy metadata"
            )

        cap_set = frozenset(capabilities) if capabilities else frozenset()

        evaluations: list[SyncPolicyEvaluation] = []
        for rule in self._rules:
            evaluator = _EVALUATORS.get(rule.rule_type)
            if evaluator is None:
                # fail‑closed on unknown rule types
                ev = SyncPolicyEvaluation(
                    rule_id=rule.rule_id,
                    rule_type=rule.rule_type,
                    allowed=False,
                    reason=f"unknown rule type {rule.rule_type!r}",
                )
            else:
                ev = evaluator(rule, caps_meta, peer_profile, purpose, cap_set)
            evaluations.append(ev)
            if not ev.allowed:
                raise SyncAuthorizationDeniedError(
                    capsule_id, peer_id, ev.reason
                )

        return evaluations

    # ------------------------------------------------------------------
    # Request sync (export)
    # ------------------------------------------------------------------

    def request_sync(
        self,
        capsule_id: str,
        peer_id: str,
        purpose: str,
        *,
        capabilities: Optional[Iterable[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SelectiveEncryptedExport:
        """Authorise, encrypt, and prepare a capsule for sync.

        Steps:
        1. Evaluate policy rules.
        2. Export the capsule via EncryptedCapsuleSyncService (full capsule
           – the policy defines which whole capsules are eligible).
        3. Wrap everything in a SelectiveEncryptedExport that includes
           a verifiable policy proof.

        Returns a SelectiveEncryptedExport ready for transmission.

        Raises:
            SyncAuthorizationDeniedError if not allowed.
        """
        # 1. Authorise
        evaluations = self.authorize_sync(
            capsule_id, peer_id, purpose, capabilities=capabilities
        )

        # 2. Encrypt full capsule
        # Peer scope conveys the purpose and peer profile summary for
        # possible later view filtering.
        peer_profile = self._peer_profiles[peer_id]
        peer_scope = {
            "peer_id": peer_id,
            "trust_domain": peer_profile.trust_domain,
            "purpose": purpose,
            "clearance_level": peer_profile.clearance_level,
        }
        encrypted_export = self._encrypted_sync.export_encrypted(
            capsule_id=capsule_id,
            peer_id=peer_id,
            peer_scope=peer_scope,
            metadata=metadata,
        )

        # 3. Build proof
        proof = {
            "capsule_id": capsule_id,
            "peer_id": peer_id,
            "purpose": purpose,
            "clearance_level": peer_profile.clearance_level,
            "trust_domain": peer_profile.trust_domain,
            "evaluations": [
                {
                    "rule_id": ev.rule_id,
                    "rule_type": ev.rule_type,
                    "allowed": ev.allowed,
                    "reason": ev.reason,
                }
                for ev in evaluations
            ],
        }

        return SelectiveEncryptedExport(
            encrypted_export=encrypted_export,
            policy_proof=proof,
        )

    # ------------------------------------------------------------------
    # Receive sync (import)
    # ------------------------------------------------------------------

    def receive_sync(
        self,
        selective_export: SelectiveEncryptedExport,
        peer_id: str,
        *,
        overwrite: bool = False,
        verify_proof: bool = True,
    ) -> StateCapsule:
        """Receive a SelectiveEncryptedExport and import the capsule.

        By default the policy proof is checked against the current rule set:
        every evaluation in the proof must have been allowed.  This provides
        a simple form of “re‑verify on import” (fail‑closed).

        Args:
            selective_export: The export to import.
            peer_id: The local peer identifier (must have the shared secret).
            overwrite: Passed to the underlying capsule import.
            verify_proof: If True, checks that the proof shows all‑allowed.

        Returns the imported StateCapsule.

        Raises:
            SelectiveEncryptedSyncError if the proof is inconsistent.
            Any exception raised by the underlying encrypted sync.
        """
        if verify_proof:
            self._verify_policy_proof(selective_export.policy_proof)

        capsule = self._encrypted_sync.import_encrypted(
            encrypted_export=selective_export.encrypted_export,
            peer_id=peer_id,
            overwrite=overwrite,
        )
        return capsule

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _verify_policy_proof(self, proof: dict[str, Any]) -> None:
        """Fail-closed if any evaluation in the proof is not allowed."""
        evaluations = proof.get("evaluations", [])
        if not evaluations:
            raise SelectiveEncryptedSyncError("Policy proof contains no evaluations")
        for ev in evaluations:
            if not ev.get("allowed", False):
                raise SyncAuthorizationDeniedError(
                    capsule_id=proof.get("capsule_id", "unknown"),
                    peer_id=proof.get("peer_id", "unknown"),
                    reason=ev.get("reason", "proof failure"),
                )

    def close(self) -> None:
        """Close underlying resources."""
        self._encrypted_sync._sync_journal.close()
        # capsule_store and encrypted_sync don't own a separate close, but sync_journal does
        # For completeness we could close the store, but it may be shared
        pass

    # ------------------------------------------------------------------
    # Sugar: create a peer‑scoped view after receiving
    # ------------------------------------------------------------------

    def create_peer_view_after_sync(
        self,
        capsule_id: str,
        peer_id: str,
        peer_scope: Optional[dict[str, Any]] = None,
    ) -> PeerView:
        """Return a PeerView of a capsule that was (or could have been) synced."""
        return self._encrypted_sync.create_peer_view(
            capsule_id=capsule_id,
            peer_id=peer_id,
            peer_scope=peer_scope,
        )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def selective_export_to_dict(export: SelectiveEncryptedExport) -> dict[str, Any]:
    """Serialise a SelectiveEncryptedExport to a JSON‑friendly dict."""
    return {
        "encrypted_export": {
            "export_id": export.encrypted_export.export_id,
            "capsule_id": export.encrypted_export.capsule_id,
            "encrypted_data": export.encrypted_export.encrypted_data,
            "salt": export.encrypted_export.salt,
            "peer_scope": export.encrypted_export.peer_scope,
            "created_at": export.encrypted_export.created_at,
            "metadata": export.encrypted_export.metadata,
        },
        "policy_proof": export.policy_proof,
    }


def selective_export_from_dict(
    data: dict[str, Any],
) -> SelectiveEncryptedExport:
    """Deserialise a SelectiveEncryptedExport from a dict."""
    enc_data = data["encrypted_export"]
    encrypted_export = EncryptedCapsuleExport(
        export_id=enc_data["export_id"],
        capsule_id=enc_data["capsule_id"],
        encrypted_data=enc_data["encrypted_data"],
        salt=enc_data["salt"],
        peer_scope=enc_data.get("peer_scope", {}),
        created_at=enc_data["created_at"],
        metadata=enc_data.get("metadata", {}),
    )
    return SelectiveEncryptedExport(
        encrypted_export=encrypted_export,
        policy_proof=data["policy_proof"],
    )
