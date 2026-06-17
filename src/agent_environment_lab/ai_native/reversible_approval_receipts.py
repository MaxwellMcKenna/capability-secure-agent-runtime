"""
Reversible Approval Receipts.

Issue specific, expiring, replay-safe approval receipts with scope, caveats,
revocation, and audit evidence. State transitions are explicit so that later
waves can inspect, replay, or verify them. Where authority, money, side
effects, memory, or cross-peer communication appear, explicit
policy/capability/proof inputs are required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_RECEIPT_STATUSES = frozenset({"active", "revoked", "expired", "consumed"})

# Allowed transitions between statuses.  Expired and consumed are terminal.
_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"revoked", "expired", "consumed"}),
    "revoked": frozenset({"active"}),          # unrevoke / reversal
    "expired": frozenset(),
    "consumed": frozenset(),
}

DEFAULT_TTL_SECONDS = 3600

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReceiptError(Exception):
    """Base exception for receipt errors."""
    pass


class InvalidStatusTransitionError(ReceiptError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, receipt_id: str, current: str, target: str) -> None:
        self.receipt_id = receipt_id
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition receipt {receipt_id!r} from {current!r} to {target!r}"
        )


class ReceiptNotFoundError(ReceiptError):
    """Raised when a receipt is not found."""
    pass


class ReceiptExpiredError(ReceiptError):
    """Raised when a receipt has expired."""
    pass


class ReceiptRevokedError(ReceiptError):
    """Raised when a receipt has been revoked."""
    pass


class ReceiptConsumedError(ReceiptError):
    """Raised when a receipt has been fully consumed."""
    pass


class CaveatViolationError(ReceiptError):
    """Raised when a caveat check fails."""
    pass


class ScopeMismatchError(ReceiptError):
    """Raised when the requested action or parameters fall outside the receipt's scope."""
    pass


# ---------------------------------------------------------------------------
# ApprovalReceipt dataclass
# ---------------------------------------------------------------------------


@dataclass
class ApprovalReceipt:
    """A specific, expiring, replay-safe approval receipt."""
    receipt_id: str
    intent_id: str
    issuer: str
    action: str                                 # what is being approved, e.g., "transition_mission"
    scope: dict[str, Any]                       # allowed parameters / target identifiers
    caveats: list[str] = field(default_factory=list)
    max_uses: int = 1
    uses_remaining: int = 1
    issued_at: str = ""
    expires_at: str = ""
    status: str = "active"                      # active, revoked, expired, consumed
    grant_ref: str = ""                         # ai:// capability reference that authorized this
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in _VALID_RECEIPT_STATUSES:
            raise ReceiptError(f"Unknown receipt status: {self.status!r}")
        if self.uses_remaining > self.max_uses:
            raise ReceiptError("uses_remaining cannot exceed max_uses")
        if self.max_uses < 1:
            raise ReceiptError("max_uses must be at least 1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _parse_iso_utc(ts: str) -> datetime:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        raise ReceiptError(f"Malformed timestamp: {ts!r}")
    if dt.tzinfo is None:
        raise ReceiptError(f"Timestamp must include timezone: {ts!r}")
    return dt.astimezone(timezone.utc)


def _check_caveats(caveats: list[str], action: str, params: dict[str, Any]) -> None:
    """Raise CaveatViolationError if any caveat is violated."""
    for caveat in caveats:
        if caveat == "no_irreversible":
            if params.get("reversible", True) is False:
                raise CaveatViolationError("caveat 'no_irreversible' denies irreversible action")
        elif caveat == "no_external_communication":
            if params.get("external_communication", False):
                raise CaveatViolationError("caveat 'no_external_communication' denies external communication")
        elif caveat == "no_sensitive_data":
            if params.get("sensitive", False):
                raise CaveatViolationError("caveat 'no_sensitive_data' denies action with sensitive data")
        elif caveat.startswith("deny_action:"):
            denied_kind = caveat.split(":", 1)[1]
            if action == denied_kind:
                raise CaveatViolationError(f"caveat '{caveat}' denies action kind '{denied_kind}'")
        elif caveat.startswith("require_param:"):
            spec = caveat.split(":", 1)[1]
            if "=" not in spec:
                raise CaveatViolationError(f"malformed caveat '{caveat}'")
            key, expected = spec.split("=", 1)
            actual = params.get(key)
            if str(actual).lower() != expected.lower():
                raise CaveatViolationError(
                    f"caveat '{caveat}' requires {key}={expected} (got {actual!r})"
                )
        elif caveat.startswith("expires:"):
            raw_expires = caveat.split(":", 1)[1]
            try:
                caveat_expires = _parse_iso_utc(raw_expires)
            except ReceiptError:
                raise CaveatViolationError(f"malformed caveat '{caveat}'")
            if datetime.now(timezone.utc) > caveat_expires:
                raise CaveatViolationError(f"caveat '{caveat}' expired at {raw_expires}")
        else:
            # unknown caveat – fail-safe deny
            raise CaveatViolationError(f"unknown caveat '{caveat}' (fail-safe deny)")


def _is_action_in_scope(scope: dict[str, Any], action: str, params: dict[str, Any]) -> bool:
    """
    Check whether the given action and parameters fall within the receipt's scope.

    The scope dict may contain:
    - "allowed_actions": list[str] – if present, action must be one of them.
    - for each key that matches a parameter name, the value restricts the allowed values.
      If the value is a list, the parameter must be in that list.
      If it is a plain value, the parameter must equal it.
    """
    if "allowed_actions" in scope:
        if action not in scope["allowed_actions"]:
            return False
    for key, restriction in scope.items():
        if key == "allowed_actions":
            continue
        if key in params:
            actual = params[key]
            if isinstance(restriction, list):
                if actual not in restriction:
                    return False
            else:
                if actual != restriction:
                    return False
    return True


# ---------------------------------------------------------------------------
# ReceiptStore
# ---------------------------------------------------------------------------


class ReceiptStore:
    """
    In-memory store for reversible approval receipts.

    Supports issue, verify (with optional consumption), revoke, unrevoke,
    and check operations.  Optionally records causal events via a
    CausalLedger for audit evidence.
    """

    def __init__(self, ledger: Optional[CausalLedger] = None) -> None:
        self._receipts: dict[str, ApprovalReceipt] = {}
        self._ledger = ledger

    # ------------------------------------------------------------------
    # Issuance
    # ------------------------------------------------------------------

    def issue(
        self,
        *,
        intent_id: str,
        issuer: str,
        action: str,
        scope: dict[str, Any] | None = None,
        caveats: list[str] | None = None,
        max_uses: int = 1,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        expires_at: str | None = None,
        grant_ref: str = "",
        metadata: dict[str, Any] | None = None,
        receipt_id: str | None = None,
    ) -> ApprovalReceipt:
        """
        Issue a new active approval receipt.

        Args:
            intent_id: The intent this receipt authorises.
            issuer: The identity issuing the receipt (e.g. principal or agent).
            action: The approved action kind.
            scope: Parameters that define the receipt's allowed boundaries.
            caveats: Optional list of additional restriction strings.
            max_uses: How many times the receipt may be consumed.
            ttl_seconds: Validity duration if expires_at not given.
            expires_at: Explicit ISO8601 expiry (overrides ttl_seconds).
            grant_ref: Reference to the capability grant that authorised this.
            metadata: Arbitrary metadata for audit/logging.
            receipt_id: Optional explicit ID (auto-generated if omitted).

        Returns:
            The newly created ApprovalReceipt.

        Raises:
            ReceiptError: if required fields are missing or values invalid.
        """
        rid = receipt_id or _generate_id()
        now = _now_iso()
        if expires_at is None:
            expires_dt = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
            expires_at = expires_dt.isoformat()

        receipt = ApprovalReceipt(
            receipt_id=rid,
            intent_id=intent_id,
            issuer=issuer,
            action=action,
            scope=scope or {},
            caveats=caveats or [],
            max_uses=max_uses,
            uses_remaining=max_uses,
            issued_at=now,
            expires_at=expires_at,
            status="active",
            grant_ref=grant_ref,
            metadata=metadata or {},
        )
        self._receipts[rid] = receipt

        # Audit event
        self._maybe_record_event(
            event_type="receipt.issued",
            object_ref=make_object_ref("intent", intent_id),
            authority_ref=grant_ref,
            evidence={"intent_id": intent_id, "action": action, "scope": scope, "caveats": caveats},
            after_state={"receipt_id": rid, "status": "active"},
            passed=True,
            metadata={"receipt_id": rid},
        )
        return receipt

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, receipt_id: str) -> Optional[ApprovalReceipt]:
        """Retrieve a receipt by ID."""
        return self._receipts.get(receipt_id)

    def require(self, receipt_id: str) -> ApprovalReceipt:
        """Retrieve a receipt or raise ReceiptNotFoundError."""
        receipt = self.get(receipt_id)
        if receipt is None:
            raise ReceiptNotFoundError(f"Receipt {receipt_id!r} not found")
        return receipt

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------

    def _validate_transition(self, receipt: ApprovalReceipt, new_status: str) -> None:
        allowed = _VALID_TRANSITIONS.get(receipt.status, frozenset())
        if new_status not in allowed:
            raise InvalidStatusTransitionError(receipt.receipt_id, receipt.status, new_status)

    def _transition(
        self,
        receipt: ApprovalReceipt,
        new_status: str,
        event_type: str,
        *,
        reason: str = "",
        extra_evidence: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ApprovalReceipt:
        self._validate_transition(receipt, new_status)
        old_status = receipt.status
        receipt.status = new_status

        # Audit event
        self._maybe_record_event(
            event_type=event_type,
            object_ref=make_object_ref("intent", receipt.intent_id),
            authority_ref=receipt.grant_ref,
            evidence={
                "from_status": old_status,
                "to_status": new_status,
                "reason": reason,
                **(extra_evidence or {}),
            },
            before_state={"status": old_status},
            after_state={"status": new_status},
            passed=True,
            metadata=metadata or {},
        )
        return receipt

    # ------------------------------------------------------------------
    # Revocation / reversal
    # ------------------------------------------------------------------

    def revoke(self, receipt_id: str, reason: str = "") -> ApprovalReceipt:
        """Revoke an active receipt (active → revoked)."""
        receipt = self.require(receipt_id)
        self._transition(receipt, "revoked", "receipt.revoked", reason=reason)
        return receipt

    def unrevoke(self, receipt_id: str, reason: str = "") -> ApprovalReceipt:
        """Unrevoke (reinstate) a previously revoked receipt (revoked → active)."""
        receipt = self.require(receipt_id)
        self._transition(receipt, "active", "receipt.unrevoked", reason=reason)
        return receipt

    # ------------------------------------------------------------------
    # Verification / consumption
    # ------------------------------------------------------------------

    def verify(
        self,
        receipt_id: str,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        dry_run: bool = False,
    ) -> bool:
        """
        Verify that a receipt authorises the given action with the given parameters.

        If `dry_run` is False (default), a successful verification consumes
        one use.  If the receipt is expired or out of uses, its status is
        updated accordingly before returning.

        Args:
            receipt_id: The receipt identifier.
            action: The action kind being performed.
            params: Parameters that must fall within the receipt's scope and caveats.
            dry_run: If True, do not consume a use.

        Returns:
            True if the receipt authorises the action; False otherwise.

        Raises:
            ReceiptNotFoundError: If the receipt does not exist.
        """
        receipt = self.require(receipt_id)
        params = params or {}

        # --- Check status -------------------------------------------------------
        if receipt.status == "revoked":
            return False
        if receipt.status in ("expired", "consumed"):
            return False

        # --- Expiry check -------------------------------------------------------
        now = datetime.now(timezone.utc)
        try:
            expires_dt = _parse_iso_utc(receipt.expires_at)
        except ReceiptError:
            # malformed expiry – treat as expired and update status
            self._transition(receipt, "expired", "receipt.expired",
                             extra_evidence={"reason": "malformed expiry"})
            return False

        if now > expires_dt:
            self._transition(receipt, "expired", "receipt.expired",
                             extra_evidence={"reason": "past expires_at"})
            return False

        # --- Scope -----------------------------------------------------------------
        if not _is_action_in_scope(receipt.scope, action, params):
            return False

        # --- Caveats -------------------------------------------------------------
        try:
            _check_caveats(receipt.caveats, action, params)
        except CaveatViolationError:
            return False

        # --- Consumption (if not dry-run) ---------------------------------------
        if not dry_run:
            if receipt.uses_remaining <= 0:
                # already consumed (should not happen with proper transitions, but safety)
                return False
            receipt.uses_remaining -= 1
            if receipt.uses_remaining == 0:
                self._transition(receipt, "consumed", "receipt.consumed")
            # Record usage event
            self._maybe_record_event(
                event_type="receipt.used",
                object_ref=make_object_ref("intent", receipt.intent_id),
                authority_ref=receipt.grant_ref,
                evidence={"action": action, "params": params},
                after_state={"uses_remaining": receipt.uses_remaining},
                passed=True,
                metadata={"receipt_id": receipt.receipt_id},
            )

        return True

    # ------------------------------------------------------------------
    # Audit logging
    # ------------------------------------------------------------------

    def _maybe_record_event(
        self,
        event_type: str,
        object_ref: str,
        authority_ref: str,
        evidence: dict[str, Any],
        before_state: dict[str, Any] | None = None,
        after_state: dict[str, Any] | None = None,
        verifier: str = "receipt_store",
        passed: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            event_type=event_type,
            actor_id="",  # can be filled by caller later if needed
            intent_id="",
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence=evidence,
            before_state=before_state or {},
            after_state=after_state or {},
            verifier=verifier,
            passed=passed,
            metadata=metadata or {},
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close any underlying resources (no-op for in-memory store)."""
        pass
