"""
Security kill-switch drill: fast shutdown of risky authority across
intents, agents, routes, markets, instruments, and side effects.

Provides KillSwitchDrill for activating and verifying emergency
revocation of authority. Models state transitions explicitly so
later waves can inspect, replay, or verify.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_TARGET_TYPES = frozenset({"grant", "intent", "agent"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class KillSwitchDrillError(Exception):
    """Base exception for kill-switch drill errors."""
    pass


class UnknownTargetTypeError(KillSwitchDrillError):
    """Raised when an unknown target type is used."""

    def __init__(self, target_type: str) -> None:
        super().__init__(f"Unknown target type: {target_type!r}. "
                         f"Valid types: {sorted(VALID_TARGET_TYPES)}")


class TargetNotFoundError(KillSwitchDrillError):
    """Raised when the drill target cannot be found."""

    def __init__(self, target_type: str, target_id: str) -> None:
        super().__init__(f"Target {target_type!r} with id {target_id!r} not found")


class DrillAlreadyExecutedError(KillSwitchDrillError):
    """Raised when a drill is executed more than once."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class KillSwitchEvent:
    """A single event in the kill-switch drill lifecycle."""
    event_id: str
    event_type: str  # "activated", "verified", "verification_failed", "error"
    target_type: str
    target_id: str
    timestamp: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "timestamp": self.timestamp,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> KillSwitchEvent:
        return cls(
            event_id=data["event_id"],
            event_type=data["event_type"],
            target_type=data["target_type"],
            target_id=data["target_id"],
            timestamp=data["timestamp"],
            details=data.get("details", {}),
        )


@dataclass
class KillSwitchDrillResult:
    """Result of executing a kill-switch drill."""
    drill_id: str
    target_type: str
    target_id: str
    reason: str
    success: bool
    events: List[KillSwitchEvent] = field(default_factory=list)
    affected_grants: List[str] = field(default_factory=list)
    verification_passed: bool = False
    verification_error: str = ""
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drill_id": self.drill_id,
            "target_type": self.target_type,
            "target_id": self.target_id,
            "reason": self.reason,
            "success": self.success,
            "events": [e.to_dict() for e in self.events],
            "affected_grants": list(self.affected_grants),
            "verification_passed": self.verification_passed,
            "verification_error": self.verification_error,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> KillSwitchDrillResult:
        return cls(
            drill_id=data["drill_id"],
            target_type=data["target_type"],
            target_id=data["target_id"],
            reason=data["reason"],
            success=data["success"],
            events=[KillSwitchEvent.from_dict(e) for e in data.get("events", [])],
            affected_grants=list(data.get("affected_grants", [])),
            verification_passed=data.get("verification_passed", False),
            verification_error=data.get("verification_error", ""),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_json(cls, json_str: str) -> KillSwitchDrillResult:
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# KillSwitchDrill
# ---------------------------------------------------------------------------


class KillSwitchDrill:
    """
    Security kill-switch drill that tests emergency authority shutdown.

    The drill can target grants, intents, or agents. It revokes all
    associated capability grants and verifies that subsequent actions
    using those grants are denied.

    State transitions are explicitly recorded as KillSwitchEvent
    entries, allowing later inspection and replay.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        intent_store: Optional[IntentCellStore] = None,
        ledger: Optional[CausalLedger] = None,
        side_effect_gateway: Optional[SideEffectGateway] = None,
    ) -> None:
        self._wallet = wallet
        self._intent_store = intent_store
        self._ledger = ledger
        self._side_effect_gateway = side_effect_gateway
        # Internal flag to ensure drill is only executed once per instance
        self._executed = False

    # ------------------------------------------------------------------
    # Activation
    # ------------------------------------------------------------------

    def activate_kill_switch(
        self,
        target_type: str,
        target_id: str,
        reason: str = "emergency",
    ) -> KillSwitchDrillResult:
        """
        Activate the kill-switch for a given authority target.

        Revokes all grants associated with the target and, if the target
        is an intent, transitions the intent to 'revoked'.

        Args:
            target_type: One of 'grant', 'intent', 'agent'.
            target_id: The ID of the target.
            reason: Human-readable reason for the shut-down.

        Returns:
            A KillSwitchDrillResult with details of the activation.

        Raises:
            UnknownTargetTypeError: If target_type is not valid.
            TargetNotFoundError: If the target does not exist.
            DrillAlreadyExecutedError: If the drill was already run.
        """
        if self._executed:
            raise DrillAlreadyExecutedError("Kill-switch drill has already been executed")
        self._executed = True

        if target_type not in VALID_TARGET_TYPES:
            raise UnknownTargetTypeError(target_type)

        drill_id = _generate_id()
        created_at = _now_iso()
        events: List[KillSwitchEvent] = []
        affected_grants: List[str] = []

        # 1. Resolve target and collect grants to revoke
        if target_type == "grant":
            # Single grant
            grant = self._wallet.get(target_id)
            if grant is None:
                raise TargetNotFoundError("grant", target_id)
            grants_to_revoke = [grant.grant_id]
        elif target_type == "intent":
            if self._intent_store is None:
                raise KillSwitchDrillError("IntentCellStore is required for intent targets")
            intent = self._intent_store.get(target_id)
            if intent is None:
                raise TargetNotFoundError("intent", target_id)
            # All grants for this intent
            grants_to_revoke = [g.grant_id for g in self._wallet.list(intent_id=target_id)]
            # Also transition the intent to 'revoked'
            try:
                self._intent_store.transition(target_id, "revoked", reason=f"Kill-switch drill: {reason}")
                events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="activated",
                    target_type="intent",
                    target_id=target_id,
                    timestamp=_now_iso(),
                    details={"from_status": intent.status, "to_status": "revoked", "reason": reason},
                ))
            except Exception as e:
                events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="error",
                    target_type="intent",
                    target_id=target_id,
                    timestamp=_now_iso(),
                    details={"error": str(e)},
                ))
        elif target_type == "agent":
            # All grants where subject equals agent_id
            grants_to_revoke = [g.grant_id for g in self._wallet.list() if g.subject == target_id]
            if not grants_to_revoke:
                # It's not necessarily an error for an agent to have no grants.
                # We still record an event and proceed.
                events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="activated",
                    target_type="agent",
                    target_id=target_id,
                    timestamp=_now_iso(),
                    details={"affected_grants": [], "note": "no grants to revoke"},
                ))
                result = KillSwitchDrillResult(
                    drill_id=drill_id,
                    target_type=target_type,
                    target_id=target_id,
                    reason=reason,
                    success=True,
                    events=events,
                    affected_grants=[],
                    created_at=created_at,
                )
                if self._ledger is not None:
                    self._log_to_ledger(result, "kill_switch.activated")
                return result

        # 2. Revoke each grant
        for grant_id in grants_to_revoke:
            try:
                self._wallet.revoke(grant_id, reason=reason)
                affected_grants.append(grant_id)
                events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="activated",
                    target_type="grant",
                    target_id=grant_id,
                    timestamp=_now_iso(),
                    details={"revoke_reason": reason},
                ))
            except Exception as e:
                events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="error",
                    target_type="grant",
                    target_id=grant_id,
                    timestamp=_now_iso(),
                    details={"error": str(e)},
                ))

        # If no grants were actually revoked and we expected some (except agent with none)
        if not affected_grants and target_type != "agent":
            # still consider success? maybe partial. But we record no grants found.
            events.append(KillSwitchEvent(
                event_id=_generate_id(),
                event_type="activated",
                target_type=target_type,
                target_id=target_id,
                timestamp=_now_iso(),
                details={"note": "no grants found to revoke"},
            ))

        success = len(affected_grants) > 0 or target_type == "agent"  # agent can have zero grants

        result = KillSwitchDrillResult(
            drill_id=drill_id,
            target_type=target_type,
            target_id=target_id,
            reason=reason,
            success=success,
            events=events,
            affected_grants=affected_grants,
            created_at=created_at,
        )

        # Log to causal ledger
        if self._ledger is not None:
            self._log_to_ledger(result, "kill_switch.activated")

        return result

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify_kill_switch(self, result: KillSwitchDrillResult) -> KillSwitchDrillResult:
        """
        Verify that the kill-switch is effective by attempting a side-effect
        action using each revoked grant. All attempts must be denied.

        Args:
            result: The drill result from ``activate_kill_switch``.

        Returns:
            The same result object with verification fields populated.
        """
        if self._side_effect_gateway is None:
            result.verification_passed = False
            result.verification_error = "SideEffectGateway not configured; cannot verify"
            return result

        all_denied = True
        error_msgs: List[str] = []

        for grant_id in result.affected_grants:
            # Build a harmless side-effect request that requires the grant
            request = SideEffectRequest(
                kind="filesystem",
                action="exists",
                params={"path": "."},
                grant_id=grant_id,
                actor_id="drill-verifier",
                intent_id="drill-verifier",
            )
            try:
                gateway_result = self._side_effect_gateway.execute(request)
                # If the execution succeeded, that means the grant was not properly revoked
                if gateway_result.success:
                    all_denied = False
                    error_msgs.append(f"Grant {grant_id} allowed side-effect: {gateway_result}")
            except CapabilityDeniedError as e:
                # Expected – grant is revoked or invalid
                result.events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="verified",
                    target_type="grant",
                    target_id=grant_id,
                    timestamp=_now_iso(),
                    details={"denied": True, "reason": str(e)},
                ))
            except Exception as e:
                all_denied = False
                error_msgs.append(f"Grant {grant_id} verification error: {e}")
                result.events.append(KillSwitchEvent(
                    event_id=_generate_id(),
                    event_type="verification_failed",
                    target_type="grant",
                    target_id=grant_id,
                    timestamp=_now_iso(),
                    details={"error": str(e)},
                ))

        if not all_denied:
            result.verification_passed = False
            result.verification_error = "; ".join(error_msgs) if error_msgs else "Some grants were not denied"
        else:
            result.verification_passed = True

        # Log verification event
        if self._ledger is not None:
            self._log_to_ledger(result, "kill_switch.verified",
                                passed=result.verification_passed)

        return result

    # ------------------------------------------------------------------
    # Full drill execution
    # ------------------------------------------------------------------

    def drill(
        self,
        target_type: str,
        target_id: str,
        reason: str = "emergency-drill",
    ) -> KillSwitchDrillResult:
        """
        Execute the full kill-switch drill: activate and verify.

        Args:
            target_type: One of 'grant', 'intent', 'agent'.
            target_id: The ID of the target.
            reason: Human-readable reason.

        Returns:
            A KillSwitchDrillResult with both activation and verification data.
        """
        result = self.activate_kill_switch(target_type, target_id, reason)
        if self._side_effect_gateway is not None:
            result = self.verify_kill_switch(result)
        return result

    # ------------------------------------------------------------------
    # Ledger logging
    # ------------------------------------------------------------------

    def _log_to_ledger(
        self,
        result: KillSwitchDrillResult,
        event_type: str,
        passed: Optional[bool] = None,
    ) -> None:
        if self._ledger is None:
            return
        object_ref = make_object_ref("intent", result.target_id) if result.target_type == "intent" else \
                     f"ai://{result.target_type}/{result.target_id}"
        self._ledger.append(
            event_type=event_type,
            actor_id="kill_switch_drill",
            intent_id=result.drill_id,
            object_ref=object_ref,
            authority_ref="kill_switch_drill",
            evidence={
                "target_type": result.target_type,
                "target_id": result.target_id,
                "reason": result.reason,
                "affected_grants": result.affected_grants,
            },
            after_state={"verification_passed": result.verification_passed},
            passed=passed,
            metadata={"drill_id": result.drill_id},
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_kill_switch_drill(
    wallet: CapabilityWallet,
    target_type: str,
    target_id: str,
    reason: str = "automated-drill",
    *,
    intent_store: Optional[IntentCellStore] = None,
    ledger: Optional[CausalLedger] = None,
    side_effect_gateway: Optional[SideEffectGateway] = None,
) -> KillSwitchDrillResult:
    """Run a kill-switch drill with the given components.

    This is a convenience wrapper around KillSwitchDrill.drill().
    """
    drill = KillSwitchDrill(
        wallet=wallet,
        intent_store=intent_store,
        ledger=ledger,
        side_effect_gateway=side_effect_gateway,
    )
    return drill.drill(target_type, target_id, reason)
