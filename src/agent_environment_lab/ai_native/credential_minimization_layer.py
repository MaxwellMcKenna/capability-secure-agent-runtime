"""
Credential minimization layer: replace raw credentials with attenuated,
purpose-bound, expiring authority records for old-world adapters.

Every raw credential (API key, token, password, etc.) is replaced by a
capability wallet grant that is scoped to a specific intent, limited to
specific actions, expires automatically, and supports revocation.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CredentialMinimizationError(Exception):
    """Base exception for credential minimization errors."""
    pass


class InvalidCredentialStateError(CredentialMinimizationError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from '{current}' to '{target}'")


class CredentialNotFoundError(CredentialMinimizationError):
    """Raised when a credential binding cannot be found."""
    def __init__(self, grant_id: str) -> None:
        self.grant_id = grant_id
        super().__init__(f"Credential binding with grant_id '{grant_id}' not found")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BoundCredential:
    """A credential that has been replaced by an attenuated wallet grant."""
    grant_id: str
    intent_id: str
    credential_type: str              # e.g. "api_key", "git_token", "file_permission"
    credential_identifier: str        # human-readable label for the original credential
    allowed_actions: Tuple[str, ...]  # purpose-bound actions
    caveats: Tuple[str, ...]          # additional restrictions
    expires_at: str                   # ISO 8601 timestamp
    status: str                       # "active", "revoked", "expired"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BoundCredential":
        return cls(
            grant_id=d["grant_id"],
            intent_id=d["intent_id"],
            credential_type=d["credential_type"],
            credential_identifier=d["credential_identifier"],
            allowed_actions=tuple(d.get("allowed_actions", ())),
            caveats=tuple(d.get("caveats", ())),
            expires_at=d["expires_at"],
            status=d["status"],
        )

    @classmethod
    def from_wallet_grant(cls, grant: WalletGrant) -> "BoundCredential":
        """Construct a BoundCredential from a WalletGrant that contains
        credential minimization metadata.
        """
        meta = grant.metadata or {}
        credential_type = meta.get("credential_type", "unknown")
        credential_identifier = meta.get("credential_identifier", "unknown")
        return cls(
            grant_id=grant.grant_id,
            intent_id=grant.intent_id,
            credential_type=credential_type,
            credential_identifier=credential_identifier,
            allowed_actions=grant.allowed_actions,
            caveats=grant.caveats,
            expires_at=grant.expires_at,
            status=grant.status,
        )


# ---------------------------------------------------------------------------
# State machine helpers
# ---------------------------------------------------------------------------

VALID_CREDENTIAL_STATES = frozenset({"active", "revoked", "expired"})

ALLOWED_TRANSITIONS = {
    "active": {"revoked", "expired"},
    "revoked": set(),            # terminal
    "expired": {"active"},       # can be re-issued (restored) by a new binding
}


def is_valid_transition(current: str, target: str) -> bool:
    """Check if a state transition is allowed."""
    if current not in ALLOWED_TRANSITIONS:
        raise InvalidCredentialStateError(current, target)
    return target in ALLOWED_TRANSITIONS[current]


# ---------------------------------------------------------------------------
# Credential minimization layer
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_grant_id() -> str:
    return str(uuid.uuid4())


class CredentialMinimizer:
    """
    Replaces raw credentials with purpose-bound, expiring CapabilityWallet grants.

    After binding, the original raw credential is discarded. All authority
    flows through the grant, which can be revoked, expired, and inspected.
    """

    def __init__(self, wallet: CapabilityWallet, ledger: CausalLedger) -> None:
        self._wallet = wallet
        self._ledger = ledger

    # --- binding ---

    def bind(
        self,
        intent_id: str,
        credential_type: str,
        credential_identifier: str,
        allowed_actions: Iterable[str],
        ttl_seconds: int = 3600,
        caveats: Iterable[str] = (),
    ) -> BoundCredential:
        """
        Replace a raw credential with an attenuated wallet grant.

        Args:
            intent_id: The intent that owns this credential.
            credential_type: The kind of credential (e.g. "api_key").
            credential_identifier: A label for the original credential.
            allowed_actions: Purpose-bound actions permitted by this credential.
            ttl_seconds: Time in seconds until the grant expires.
            caveats: Additional restrictions.

        Returns:
            A BoundCredential representing the newly created grant.

        Raises:
            ValueError: if allowed_actions is empty.
        """
        allowed_actions_tuple = tuple(allowed_actions)
        if not allowed_actions_tuple:
            raise ValueError("allowed_actions must not be empty")

        # Build metadata to remember the original credential type/identifier
        metadata = {
            "credential_type": credential_type,
            "credential_identifier": credential_identifier,
        }

        # Issue a grant via the wallet, not storing the raw secret at all.
        grant = self._wallet.issue_for_intent(
            intent_id=intent_id,
            subject=f"credential:{credential_type}:{credential_identifier}",
            adapter="*",  # the credential may be used by any adapter
            allowed_actions=allowed_actions_tuple,
            granted_capabilities=(),
            target_ids=None,
            caveats=caveats,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
        )

        # Record a causal event for observability
        self._record_event(
            event_type="credential.bound",
            grant=grant,
            success=True,
            detail=f"Bound credential '{credential_identifier}' of type '{credential_type}'",
        )

        return BoundCredential.from_wallet_grant(grant)

    # --- retrieval ---

    def get_binding(self, grant_id: str) -> BoundCredential:
        """Retrieve an existing credential binding by its grant ID.

        Raises CredentialNotFoundError if not found or grant lacks the metadata.
        """
        grant = self._wallet.get(grant_id)
        if grant is None:
            raise CredentialNotFoundError(grant_id)
        if "credential_type" not in (grant.metadata or {}):
            raise CredentialNotFoundError(grant_id)
        return BoundCredential.from_wallet_grant(grant)

    def list_bindings(
        self,
        intent_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[BoundCredential]:
        """List credential bindings, optionally filtered.

        Only grants that contain credential minimization metadata are returned.
        """
        grants = self._wallet.list(intent_id=intent_id, status=status)
        results = []
        for g in grants:
            if "credential_type" in (g.metadata or {}):
                results.append(BoundCredential.from_wallet_grant(g))
        return results

    # --- revocation ---

    def revoke_binding(self, grant_id: str) -> BoundCredential:
        """Revoke an active credential binding.

        The underlying grant is revoked, making it unusable for any future action.

        Raises CredentialNotFoundError if the grant does not exist or is not a
        credential binding; ValueError if already revoked.
        """
        grant = self._wallet.require(grant_id)
        if "credential_type" not in (grant.metadata or {}):
            raise CredentialNotFoundError(grant_id)

        if grant.status != "active":
            raise ValueError(f"Credential binding '{grant_id}' is not active (status={grant.status})")

        # State transition check
        if not is_valid_transition("active", "revoked"):
            raise InvalidCredentialStateError("active", "revoked")

        self._wallet.revoke(grant_id)

        # Reload the grant to get updated status
        revoked_grant = self._wallet.require(grant_id)
        bound = BoundCredential.from_wallet_grant(revoked_grant)

        self._record_event(
            event_type="credential.revoked",
            grant=revoked_grant,
            success=True,
            detail=f"Revoked credential binding '{bound.credential_identifier}'",
        )

        return bound

    # --- helpers ---

    def _record_event(
        self,
        event_type: str,
        grant: WalletGrant,
        success: bool,
        detail: str,
    ) -> None:
        """Record a causal event for credential operations."""
        try:
            self._ledger.append(
                event_type=event_type,
                actor_id="credential_minimizer",
                intent_id=grant.intent_id,
                object_ref=f"ai://grant/{grant.grant_id}",
                authority_ref=f"ai://capability/wallet",
                evidence={"success": success, "detail": detail},
                after_state={"grant_id": grant.grant_id, "status": grant.status},
                metadata={
                    "grant_id": grant.grant_id,
                    "credential_type": (grant.metadata or {}).get("credential_type", ""),
                    "credential_identifier": (grant.metadata or {}).get("credential_identifier", ""),
                },
            )
        except Exception:
            # Event recording must not break the operation
            pass

    # --- properties ---

    @property
    def wallet(self) -> CapabilityWallet:
        return self._wallet

    @property
    def ledger(self) -> CausalLedger:
        return self._ledger
