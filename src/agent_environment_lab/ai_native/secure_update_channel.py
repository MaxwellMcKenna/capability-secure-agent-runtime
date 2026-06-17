"""
Secure Update Channel for the AI-native substrate.

Models update metadata, signatures, canary rules, migration checks,
rollback, and compatibility gates. All state transitions are explicit
so that later waves can inspect, replay, or verify them.

Where authority, side effects, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab import _vendored_ed25519

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UPDATE_CHANNEL_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SecureUpdateChannelError(Exception):
    """Base exception for secure update channel errors."""
    pass


class SignatureVerificationError(SecureUpdateChannelError):
    """Raised when an update signature is invalid."""
    pass


class CompatibilityError(SecureUpdateChannelError):
    """Raised when an update is not compatible with the current state."""
    pass


class MigrationError(SecureUpdateChannelError):
    """Raised when migration checks fail."""
    pass


class CanaryRuleError(SecureUpdateChannelError):
    """Raised when canary rules are not satisfied."""
    pass


class RollbackError(SecureUpdateChannelError):
    """Raised when a rollback operation fails."""
    pass


class UpdateAlreadyAppliedError(SecureUpdateChannelError):
    """Raised when an update is applied again."""
    pass


class UpdateNotAppliedError(SecureUpdateChannelError):
    """Raised when a rollback is attempted on a non-applied update."""
    pass


class PolicyDeniedError(SecureUpdateChannelError):
    """Raised when a policy or proof check denies an operation."""
    pass


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class UpdateState(Enum):
    PENDING = "pending"
    CANARY_IN_PROGRESS = "canary_in_progress"
    APPLIED = "applied"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


# Valid transitions: from -> set of allowed next states
VALID_TRANSITIONS = {
    UpdateState.PENDING: {UpdateState.CANARY_IN_PROGRESS, UpdateState.APPLIED, UpdateState.FAILED},
    UpdateState.CANARY_IN_PROGRESS: {UpdateState.APPLIED, UpdateState.FAILED, UpdateState.PENDING},
    UpdateState.APPLIED: {UpdateState.ROLLED_BACK},
    UpdateState.FAILED: {UpdateState.PENDING},
    UpdateState.ROLLED_BACK: set(),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"upd_{uuid.uuid4().hex[:12]}"


def _canonical_json(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Update metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpdateMetadata:
    """Metadata describing an update package."""
    update_id: str
    version: str
    channel: str
    release_date: str
    changelog: str = ""
    min_supported_version: Optional[str] = None
    max_supported_version: Optional[str] = None
    requirements: Dict[str, Any] = field(default_factory=dict)
    payload: Dict[str, Any] = field(default_factory=dict)
    signature: str = ""  # hex-encoded Ed25519 signature over the payload

    def to_dict(self) -> Dict[str, Any]:
        return {
            "update_id": self.update_id,
            "version": self.version,
            "channel": self.channel,
            "release_date": self.release_date,
            "changelog": self.changelog,
            "min_supported_version": self.min_supported_version,
            "max_supported_version": self.max_supported_version,
            "requirements": self.requirements,
            "payload": self.payload,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UpdateMetadata":
        return cls(
            update_id=data["update_id"],
            version=data["version"],
            channel=data["channel"],
            release_date=data["release_date"],
            changelog=data.get("changelog", ""),
            min_supported_version=data.get("min_supported_version"),
            max_supported_version=data.get("max_supported_version"),
            requirements=data.get("requirements", {}),
            payload=data.get("payload", {}),
            signature=data.get("signature", ""),
        )


# ---------------------------------------------------------------------------
# Canary policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanaryPolicy:
    """Policy for canary (gradual) rollout of updates."""
    rule_type: str  # "all_at_once", "percentage", "manual"
    percentage_target: int = 100  # 0..100, used only for "percentage"
    duration_minutes: int = 0  # minimum time before full rollout, 0 = immediate
    health_check_required: bool = False
    auto_approve_after: int = 0  # seconds; 0 means no auto-approve

    def __post_init__(self) -> None:
        if self.rule_type not in ("all_at_once", "percentage", "manual"):
            raise ValueError(f"Unknown canary rule_type: {self.rule_type!r}")
        if not (0 <= self.percentage_target <= 100):
            raise ValueError("percentage_target must be 0..100")


@dataclass(frozen=True)
class CanaryState:
    """Current state of a canary rollout."""
    update_id: str
    rule_type: str
    start_time: str
    percentage: int  # current percentage applied
    health_check_passed: bool = False
    manual_approval_received: bool = False

    @property
    def is_ready_for_full_rollout(self) -> bool:
        if self.rule_type == "all_at_once":
            return True
        if self.rule_type == "percentage" and self.percentage == 100:
            return True
        if self.rule_type == "manual" and self.manual_approval_received:
            return True
        # check auto-approve by time? We'll need policy for that, but simple.
        return False


# ---------------------------------------------------------------------------
# Update record (store applied updates)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpdateRecord:
    """Record of an applied or attempted update."""
    record_id: str
    update_id: str
    version: str
    channel: str
    state: UpdateState
    applied_at: str = ""
    rolled_back_at: str = ""
    error: str = ""
    migration_result: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "update_id": self.update_id,
            "version": self.version,
            "channel": self.channel,
            "state": self.state.value,
            "applied_at": self.applied_at,
            "rolled_back_at": self.rolled_back_at,
            "error": self.error,
            "migration_result": self.migration_result,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UpdateRecord":
        return cls(
            record_id=data["record_id"],
            update_id=data["update_id"],
            version=data["version"],
            channel=data["channel"],
            state=UpdateState(data["state"]),
            applied_at=data.get("applied_at", ""),
            rolled_back_at=data.get("rolled_back_at", ""),
            error=data.get("error", ""),
            migration_result=data.get("migration_result", {}),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Update Channel
# ---------------------------------------------------------------------------


class UpdateChannel:
    """A secure update channel with signing, canary, migration, and rollback.

    Where authority or side effects appear, an optional authorizer callable
    is invoked with a proof token.
    """

    def __init__(
        self,
        channel_name: str,
        public_key: bytes,
        *,
        private_key_seed: Optional[bytes] = None,
        canary_policy: Optional[CanaryPolicy] = None,
        preflight_check: Optional[
            Callable[[UpdateMetadata], Tuple[bool, str]]
        ] = None,
        rollback_fn: Optional[Callable[[UpdateRecord], None]] = None,
        authorizer: Optional[Callable[[str, Optional[str]], None]] = None,
    ) -> None:
        """
        Args:
            channel_name: Name of the update channel (e.g., "stable", "canary").
            public_key: Ed25519 public key (32 bytes) used to verify update signatures.
            private_key_seed: Optional 32-byte seed for signing proposed updates.
            canary_policy: Optional canary rollout policy.
            preflight_check: Optional callable that, given an UpdateMetadata,
                returns (allowed, reason). Used for migration and compatibility checks.
            rollback_fn: Optional callable to execute rollback steps (e.g., restore backup).
            authorizer: Optional callable `(action: str, proof: Optional[str])` that raises
                PolicyDeniedError if the operation is not authorized.
        """
        if not channel_name:
            raise ValueError("channel_name must be non-empty")
        if len(public_key) != 32:
            raise ValueError("public_key must be 32 bytes")
        if private_key_seed is not None and len(private_key_seed) != 32:
            raise ValueError("private_key_seed must be 32 bytes")

        self.channel_name = channel_name
        self.public_key = public_key
        self.private_key_seed = private_key_seed
        self.canary_policy = canary_policy or CanaryPolicy(rule_type="all_at_once")
        self.preflight_check = preflight_check
        self.rollback_fn = rollback_fn
        self.authorizer = authorizer

        # In-memory state (replace with persistent store in production)
        self._updates: Dict[str, UpdateMetadata] = {}
        self._records: Dict[str, UpdateRecord] = {}
        self._canary_states: Dict[str, CanaryState] = {}

    # ------------------------------------------------------------------
    # Propose and sign an update
    # ------------------------------------------------------------------

    def propose_update(
        self,
        version: str,
        payload: Dict[str, Any],
        *,
        changelog: str = "",
        min_supported_version: Optional[str] = None,
        max_supported_version: Optional[str] = None,
        requirements: Optional[Dict[str, Any]] = None,
    ) -> UpdateMetadata:
        """Create a new, signed UpdateMetadata for this channel.

        Requires the private_key_seed to be set.

        Raises:
            ValueError: If private_key_seed is not available.
        """
        if self.private_key_seed is None:
            raise ValueError("Cannot sign updates without private_key_seed")

        update_id = _generate_id()
        meta = UpdateMetadata(
            update_id=update_id,
            version=version,
            channel=self.channel_name,
            release_date=_now_iso(),
            changelog=changelog,
            min_supported_version=min_supported_version,
            max_supported_version=max_supported_version,
            requirements=requirements or {},
            payload=payload,
            signature="",
        )
        signed_meta = self._sign_update(meta)
        self._updates[update_id] = signed_meta
        return signed_meta

    def _sign_update(self, meta: UpdateMetadata) -> UpdateMetadata:
        payload_json = _canonical_json(meta.payload)
        signature = _vendored_ed25519.sign(payload_json, self.private_key_seed)
        return UpdateMetadata(
            update_id=meta.update_id,
            version=meta.version,
            channel=meta.channel,
            release_date=meta.release_date,
            changelog=meta.changelog,
            min_supported_version=meta.min_supported_version,
            max_supported_version=meta.max_supported_version,
            requirements=meta.requirements,
            payload=meta.payload,
            signature=signature.hex(),
        )

    # ------------------------------------------------------------------
    # Verify signature
    # ------------------------------------------------------------------

    def verify_update(self, meta: UpdateMetadata) -> bool:
        """Verify the signature of an update metadata."""
        if not meta.signature:
            return False
        try:
            sig_bytes = bytes.fromhex(meta.signature)
        except ValueError:
            return False
        payload_json = _canonical_json(meta.payload)
        return _vendored_ed25519.verify(sig_bytes, payload_json, self.public_key)

    # ------------------------------------------------------------------
    # Apply an update
    # ------------------------------------------------------------------

    def apply_update(
        self,
        meta: UpdateMetadata,
        *,
        proof: Optional[str] = None,
        canary_state: Optional[CanaryState] = None,
    ) -> UpdateRecord:
        """Apply an update with all checks.

        Steps:
        1. Verify signature.
        2. Check authorization (if authorizer is set).
        3. Check compatibility (min/max version, etc., via preflight_check).
        4. Check canary rules.
        5. Execute preflight / migration checks.
        6. Record application.

        Args:
            meta: The signed update metadata.
            proof: Optional proof token for authority checks.
            canary_state: Optional current canary state; if not provided,
                a new PENDING state is assumed.

        Returns:
            UpdateRecord for the applied update.

        Raises:
            SignatureVerificationError, MigrationError, CanaryRuleError,
            CompatibilityError, PolicyDeniedError, UpdateAlreadyAppliedError.
        """
        # 0. Prevent duplicate application
        if any(r.update_id == meta.update_id and r.state == UpdateState.APPLIED for r in self._records.values()):
            raise UpdateAlreadyAppliedError(
                f"Update {meta.update_id} already applied"
            )

        # 1. Verify signature
        if not self.verify_update(meta):
            raise SignatureVerificationError(
                f"Invalid signature for update {meta.update_id}"
            )

        # 2. Authorize
        if self.authorizer is not None:
            self.authorizer("apply_update", proof)

        # 3. Compatibility and migrations (preflight)
        if self.preflight_check is not None:
            allowed, reason = self.preflight_check(meta)
            if not allowed:
                self._record_transition(
                    meta.update_id,
                    UpdateState.PENDING,
                    UpdateState.FAILED,
                    error=reason,
                )
                raise MigrationError(reason)

        # 4. Canary rules
        state = canary_state or CanaryState(
            update_id=meta.update_id,
            rule_type=self.canary_policy.rule_type,
            start_time=_now_iso(),
            percentage=0,
        )
        if not self._evaluate_canary(state):
            self._record_transition(
                meta.update_id,
                UpdateState.PENDING,
                UpdateState.FAILED,
                error="Canary rules not satisfied",
            )
            raise CanaryRuleError(
                f"Update {meta.update_id} blocked by canary rules"
            )

        # 5. Apply (update state to APPLIED)
        now = _now_iso()
        record = UpdateRecord(
            record_id=_generate_id(),
            update_id=meta.update_id,
            version=meta.version,
            channel=meta.channel,
            state=UpdateState.APPLIED,
            applied_at=now,
            metadata={"payload": meta.payload},
        )
        self._records[record.record_id] = record
        self._canary_states.pop(meta.update_id, None)  # clear canary state

        self._record_transition(
            meta.update_id,
            UpdateState.PENDING,
            UpdateState.APPLIED,
            record.record_id,
        )
        return record

    def _evaluate_canary(self, state: CanaryState) -> bool:
        """Evaluate canary policy against a given state."""
        policy = self.canary_policy
        if policy.rule_type == "all_at_once":
            return True
        if policy.rule_type == "percentage":
            return state.percentage >= policy.percentage_target
        if policy.rule_type == "manual":
            return state.manual_approval_received
        return False

    # ------------------------------------------------------------------
    # Rollback an update
    # ------------------------------------------------------------------

    def rollback(
        self,
        update_record_id: str,
        *,
        proof: Optional[str] = None,
    ) -> UpdateRecord:
        """Rollback a previously applied update.

        Args:
            update_record_id: ID of the UpdateRecord to roll back.
            proof: Optional proof token for authority.

        Returns:
            Updated UpdateRecord with state ROLLED_BACK.

        Raises:
            PolicyDeniedError, UpdateNotAppliedError, RollbackError.
        """
        record = self._records.get(update_record_id)
        if record is None:
            raise UpdateNotAppliedError(
                f"No update record with id {update_record_id}"
            )
        if record.state != UpdateState.APPLIED:
            raise UpdateNotAppliedError(
                f"Update {record.update_id} is not in APPLIED state (current: {record.state.value})"
            )

        # Authorize
        if self.authorizer is not None:
            self.authorizer("rollback", proof)

        # Execute rollback function if provided
        if self.rollback_fn is not None:
            try:
                self.rollback_fn(record)
            except Exception as e:
                raise RollbackError(f"Rollback execution failed: {e}") from e

        # Update record
        now = _now_iso()
        rolled_back = UpdateRecord(
            record_id=record.record_id,
            update_id=record.update_id,
            version=record.version,
            channel=record.channel,
            state=UpdateState.ROLLED_BACK,
            applied_at=record.applied_at,
            rolled_back_at=now,
            metadata=record.metadata,
        )
        self._records[record.record_id] = rolled_back

        self._record_transition(
            record.update_id,
            UpdateState.APPLIED,
            UpdateState.ROLLED_BACK,
            record.record_id,
        )
        return rolled_back

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------

    def get_update(self, update_id: str) -> Optional[UpdateMetadata]:
        return self._updates.get(update_id)

    def get_record(self, record_id: str) -> Optional[UpdateRecord]:
        return self._records.get(record_id)

    def list_records(
        self,
        state: Optional[UpdateState] = None,
    ) -> List[UpdateRecord]:
        records = list(self._records.values())
        if state is not None:
            records = [r for r in records if r.state == state]
        return sorted(records, key=lambda r: r.applied_at)

    def get_canary_state(self, update_id: str) -> Optional[CanaryState]:
        return self._canary_states.get(update_id)

    def set_canary_state(self, state: CanaryState) -> None:
        """Manually update canary state (e.g., after health check)."""
        self._canary_states[state.update_id] = state

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        update_id: str,
        from_state: UpdateState,
        to_state: UpdateState,
        record_id: str = "",
        error: str = "",
    ) -> None:
        """Record a state transition (can be extended to write to a ledger)."""
        pass  # In production, integrate with CausalLedger

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the channel state (excluding secrets)."""
        return {
            "channel_name": self.channel_name,
            "canary_policy": {
                "rule_type": self.canary_policy.rule_type,
                "percentage_target": self.canary_policy.percentage_target,
                "duration_minutes": self.canary_policy.duration_minutes,
                "health_check_required": self.canary_policy.health_check_required,
                "auto_approve_after": self.canary_policy.auto_approve_after,
            },
            "updates": {uid: meta.to_dict() for uid, meta in self._updates.items()},
            "records": {rid: rec.to_dict() for rid, rec in self._records.items()},
            "canary_states": {
                uid: {
                    "update_id": cs.update_id,
                    "rule_type": cs.rule_type,
                    "start_time": cs.start_time,
                    "percentage": cs.percentage,
                    "health_check_passed": cs.health_check_passed,
                    "manual_approval_received": cs.manual_approval_received,
                }
                for uid, cs in self._canary_states.items()
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        public_key: bytes,
        private_key_seed: Optional[bytes] = None,
        preflight_check: Optional[
            Callable[[UpdateMetadata], Tuple[bool, str]]
        ] = None,
        rollback_fn: Optional[Callable[[UpdateRecord], None]] = None,
        authorizer: Optional[Callable[[str, Optional[str]], None]] = None,
    ) -> "UpdateChannel":
        """Restore channel state from a dict (public_key must be provided)."""
        channel = cls(
            channel_name=data["channel_name"],
            public_key=public_key,
            private_key_seed=private_key_seed,
            canary_policy=CanaryPolicy(**data["canary_policy"]),
            preflight_check=preflight_check,
            rollback_fn=rollback_fn,
            authorizer=authorizer,
        )
        for uid, meta_dict in data.get("updates", {}).items():
            channel._updates[uid] = UpdateMetadata.from_dict(meta_dict)
        for rid, rec_dict in data.get("records", {}).items():
            channel._records[rid] = UpdateRecord.from_dict(rec_dict)
        for uid, cs_dict in data.get("canary_states", {}).items():
            channel._canary_states[uid] = CanaryState(**cs_dict)
        return channel


# ---------------------------------------------------------------------------
# Utility: generate Ed25519 key pair for an update channel
# ---------------------------------------------------------------------------

def generate_update_keypair() -> Tuple[bytes, bytes]:
    """Generate a random Ed25519 key pair.

    Returns (private_seed, public_key) each 32 bytes.
    """
    import secrets
    seed = secrets.token_bytes(32)
    pub = _vendored_ed25519.public_key_from_seed(seed)
    return seed, pub


__all__ = [
    "UPDATE_CHANNEL_VERSION",
    "UpdateMetadata",
    "UpdateRecord",
    "UpdateState",
    "CanaryPolicy",
    "CanaryState",
    "UpdateChannel",
    "generate_update_keypair",
    "SecureUpdateChannelError",
    "SignatureVerificationError",
    "CompatibilityError",
    "MigrationError",
    "CanaryRuleError",
    "RollbackError",
    "UpdateAlreadyAppliedError",
    "UpdateNotAppliedError",
    "PolicyDeniedError",
]
