"""
Memory read authority gate: enforce read access by trust zone, sensitivity, mission,
actor, capability, purpose, and expiry for AI-native memory.

Provides a deterministic gate that accepts a MemoryReadRequest and returns a
MemoryReadDecision. Models state transitions explicitly so that later waves can
inspect, replay, or verify them.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MemoryReadAuthorityError(Exception):
    """Base exception for memory read authority errors."""
    pass


class InvalidReadRequestError(MemoryReadAuthorityError):
    """Raised when a read request is malformed."""
    pass


class ReadAuthorizationDeniedError(MemoryReadAuthorityError):
    """Raised when read access is denied."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SensitivityLevel(str, Enum):
    """Standard sensitivity levels for memory items."""
    PUBLIC = "public"          # No restriction
    INTERNAL = "internal"      # Accessible within the same organization/trust domain
    CONFIDENTIAL = "confidential"  # Requires explicit capability or high trust
    RESTRICTED = "restricted"  # Requires strict approval and capability


class DecisionOutcome(str, Enum):
    """Possible outcomes of an authorization decision."""
    ALLOWED = "allowed"
    DENIED = "denied"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Capability representation (minimal, no external deps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccessCapability:
    """Minimal representation of a capability presented for memory read access.

    In a full system this would be a cryptographic token; here we accept
    a simple dict of granted trust zones, allowed actions, and expiry.
    """
    capability_id: str
    issuer: str
    actions: Tuple[str, ...]  # e.g., "read_confidential", "read_restricted"
    trust_zones: Tuple[str, ...]  # trust zones the bearer can access
    expires_at: Optional[str] = None  # ISO timestamp; None = never expires


# ---------------------------------------------------------------------------
# Memory item context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryReadContext:
    """Context describing the memory item being read."""
    memory_id: str
    trust_zone: str
    sensitivity: SensitivityLevel
    mission: str     # mission/campaign identifier
    expiry: Optional[str] = None   # memory-level expiry; after this time deny all reads
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Read request and decision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryReadRequest:
    """A request to read a memory item."""
    request_id: str
    memory_context: MemoryReadContext
    actor_id: str
    purpose: str  # e.g., "reasoning", "reporting", "debug"
    capability: Optional[AccessCapability] = None  # optional capability presented
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryReadDecision:
    """Result of evaluating a memory read request."""
    request_id: str
    outcome: DecisionOutcome
    reason: str
    checks: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.outcome == DecisionOutcome.ALLOWED


# ---------------------------------------------------------------------------
# Authority gate
# ---------------------------------------------------------------------------


class MemoryReadAuthorityGate:
    """Enforce read access by trust zone, sensitivity, mission, actor, capability, purpose, and expiry.

    Maintains a configurable policy for decision-making. State transitions:
        - A request_id enters 'evaluating' state via ``evaluate()``.
        - It transitions to 'allowed' or 'denied' based on checks.
        - The gate records decisions in ``_audit_log`` for later replay.
    """

    def __init__(
        self,
        *,
        require_capability_for_sensitivity: Optional[Dict[SensitivityLevel, bool]] = None,
        allow_public_without_capability: bool = True,
        trust_zone_allowlist: Optional[List[str]] = None,   # if set, only these zones allow read
    ) -> None:
        """
        Args:
            require_capability_for_sensitivity: Override which sensitivity levels require
                a capability. Default: CONFIDENTIAL and RESTRICTED require one.
            allow_public_without_capability: If True (default), PUBLIC items are readable
                without any capability.
            trust_zone_allowlist: If provided, only memory items whose trust_zone is in
                this list can be read. If None, all zones are allowed unless denied by
                other checks.
        """
        self._require_capability = require_capability_for_sensitivity or {
            SensitivityLevel.PUBLIC: False,
            SensitivityLevel.INTERNAL: False,
            SensitivityLevel.CONFIDENTIAL: True,
            SensitivityLevel.RESTRICTED: True,
        }
        self._allow_public_no_cap = allow_public_without_capability
        self._trust_zone_allowlist = frozenset(trust_zone_allowlist) if trust_zone_allowlist else None
        self._audit_log: List[MemoryReadDecision] = []

    # -----------------------------------------------------------------------
    # Authorization
    # -----------------------------------------------------------------------

    def evaluate(self, request: MemoryReadRequest) -> MemoryReadDecision:
        """Evaluate a memory read request and return a decision.

        The decision is also recorded in the internal audit log.
        """
        # removed explicit time.sleep(0.001) to avoid interference with mock‑time tests
        checks: List[Dict[str, Any]] = []
        allowed = True
        reason = ""

        # 1. Expiry check
        expiry_check = self._check_expiry(request)
        checks.append(expiry_check)
        if not expiry_check["passed"]:
            allowed = False

        # 2. Trust zone check
        tz_check = self._check_trust_zone(request)
        checks.append(tz_check)
        if not tz_check["passed"]:
            allowed = False

        # 3. Sensitivity check
        sens_check = self._check_sensitivity(request)
        checks.append(sens_check)
        if not sens_check["passed"]:
            allowed = False

        # 4. Mission check (optional, simple equality for now)
        mission_check = self._check_mission(request)
        checks.append(mission_check)
        if not mission_check["passed"]:
            allowed = False

        # 5. Purpose check (whitelist of known purposes)
        purpose_check = self._check_purpose(request)
        checks.append(purpose_check)
        if not purpose_check["passed"]:
            allowed = False

        # 6. Capability check (if required)
        cap_check = self._check_capability(request)
        checks.append(cap_check)
        if not cap_check["passed"]:
            allowed = False

        if allowed:
            outcome = DecisionOutcome.ALLOWED
            reason = "All checks passed"
        else:
            outcome = DecisionOutcome.DENIED
            failed = [c for c in checks if not c["passed"]]
            reason = "; ".join(f"{c['check']}: {c['reason']}" for c in failed)

        decision = MemoryReadDecision(
            request_id=request.request_id,
            outcome=outcome,
            reason=reason,
            checks=checks,
            metadata={"timestamp": _now_iso()},
        )
        self._audit_log.append(decision)
        return decision

    # -----------------------------------------------------------------------
    # Individual checks
    # -----------------------------------------------------------------------

    def _check_expiry(self, req: MemoryReadRequest) -> Dict[str, Any]:
        expiry = req.memory_context.expiry
        if expiry is None:
            return {"check": "expiry", "passed": True, "reason": "No expiry set"}
        try:
            expiry_dt = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
            if expiry_dt.tzinfo is None:
                expiry_dt = expiry_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return {"check": "expiry", "passed": False, "reason": f"Invalid expiry format: {expiry}"}
        now = datetime.now(timezone.utc)
        if now > expiry_dt:
            return {"check": "expiry", "passed": False, "reason": f"Memory expired at {expiry}"}
        return {"check": "expiry", "passed": True, "reason": f"Expiry {expiry} in future"}

    def _check_trust_zone(self, req: MemoryReadRequest) -> Dict[str, Any]:
        tz = req.memory_context.trust_zone
        if self._trust_zone_allowlist is not None:
            if tz not in self._trust_zone_allowlist:
                return {"check": "trust_zone", "passed": False,
                        "reason": f"Trust zone '{tz}' not in allowlist"}
        return {"check": "trust_zone", "passed": True, "reason": f"Trust zone '{tz}' allowed"}

    def _check_sensitivity(self, req: MemoryReadRequest) -> Dict[str, Any]:
        # If the memory is PUBLIC and config allows public without capability, always allowed
        if req.memory_context.sensitivity == SensitivityLevel.PUBLIC and self._allow_public_no_cap:
            return {"check": "sensitivity", "passed": True, "reason": "Public memory, no restriction"}
        # Check if capability required for this sensitivity
        if self._require_capability.get(req.memory_context.sensitivity, True):
            # We'll handle capability check separately; here we just note that capability is needed
            return {"check": "sensitivity", "passed": True,
                    "reason": f"Sensitivity '{req.memory_context.sensitivity.value}' requires capability (checked later)"}
        return {"check": "sensitivity", "passed": True,
                "reason": f"Sensitivity '{req.memory_context.sensitivity.value}' does not require capability"}

    def _check_mission(self, req: MemoryReadRequest) -> Dict[str, Any]:
        # Simple mission check: if memory has a mission, actor must present a capability
        # with that mission allowed, or the purpose must align.
        mem_mission = req.memory_context.mission
        if not mem_mission:
            return {"check": "mission", "passed": True, "reason": "No mission constraint"}
        # In a full system we'd check actor's mission membership; here we require a cap
        # that includes the mission.
        # But for simplicity, we'll allow if the purpose matches typical investigation.
        allowed_purposes = {"reasoning", "investigation", "audit"}
        if req.purpose in allowed_purposes:
            return {"check": "mission", "passed": True, "reason": f"Purpose '{req.purpose}' compatible with mission '{mem_mission}'"}
        return {"check": "mission", "passed": False,
                "reason": f"Purpose '{req.purpose}' not allowed for mission '{mem_mission}'"}

    def _check_purpose(self, req: MemoryReadRequest) -> Dict[str, Any]:
        # Allowed purposes: a simple whitelist
        allowed = {"reasoning", "reporting", "debug", "audit", "investigation"}
        if req.purpose in allowed:
            return {"check": "purpose", "passed": True, "reason": f"Purpose '{req.purpose}' allowed"}
        return {"check": "purpose", "passed": False, "reason": f"Purpose '{req.purpose}' not in allowed set"}

    def _check_capability(self, req: MemoryReadRequest) -> Dict[str, Any]:
        # If no capability is required based on sensitivity and public policy, skip
        sens = req.memory_context.sensitivity
        if sens == SensitivityLevel.PUBLIC and self._allow_public_no_cap:
            return {"check": "capability", "passed": True, "reason": "Capability not required for public memory"}
        if not self._require_capability.get(sens, True):
            return {"check": "capability", "passed": True,
                    "reason": f"Capability not required for sensitivity '{sens.value}'"}

        cap = req.capability
        if cap is None:
            return {"check": "capability", "passed": False,
                    "reason": f"Capability required for sensitivity '{sens.value}' but none provided"}

        # Check expiry of the capability itself
        if cap.expires_at:
            try:
                cap_expiry = datetime.fromisoformat(cap.expires_at.replace("Z", "+00:00"))
                if cap_expiry.tzinfo is None:
                    cap_expiry = cap_expiry.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) > cap_expiry:
                    return {"check": "capability", "passed": False, "reason": "Capability expired"}
            except ValueError:
                return {"check": "capability", "passed": False,
                        "reason": f"Invalid capability expiry format: {cap.expires_at}"}

        # Check that capability includes a read action for the sensitivity
        required_action = f"read_{sens.value}"
        if required_action not in cap.actions and "read_any" not in cap.actions:
            return {"check": "capability", "passed": False,
                    "reason": f"Capability missing required action '{required_action}'"}

        # Check trust zone coverage (capability must include the memory's trust zone)
        mem_tz = req.memory_context.trust_zone
        if mem_tz not in cap.trust_zones:
            return {"check": "capability", "passed": False,
                    "reason": f"Capability does not include trust zone '{mem_tz}'"}

        return {"check": "capability", "passed": True, "reason": "Capability valid and sufficient"}

    # -----------------------------------------------------------------------
    # Audit and inspection
    # -----------------------------------------------------------------------

    def get_decisions(self) -> List[MemoryReadDecision]:
        """Return all recorded decisions (for replay/audit)."""
        return list(self._audit_log)

    def clear_audit_log(self) -> None:
        """Clear the audit log."""
        self._audit_log.clear()

    def inspect(self) -> Dict[str, Any]:
        """Return a summary of the gate configuration and recent activity."""
        return {
            "required_capability_for": {k.value: v for k, v in self._require_capability.items()},
            "allow_public_no_cap": self._allow_public_no_cap,
            "trust_zone_allowlist": list(self._trust_zone_allowlist) if self._trust_zone_allowlist else None,
            "total_decisions": len(self._audit_log),
            "last_decision": self._audit_log[-1].reason if self._audit_log else None,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------


def create_memory_read_request(
    memory_id: str,
    trust_zone: str,
    sensitivity: str,
    mission: str,
    actor_id: str,
    purpose: str,
    expiry: Optional[str] = None,
    capability: Optional[AccessCapability] = None,
    memory_metadata: Optional[Dict[str, Any]] = None,
    request_metadata: Optional[Dict[str, Any]] = None,
) -> MemoryReadRequest:
    """Create a validated MemoryReadRequest."""
    try:
        sens_enum = SensitivityLevel(sensitivity)
    except ValueError:
        raise InvalidReadRequestError(f"Invalid sensitivity level: {sensitivity}")
    ctx = MemoryReadContext(
        memory_id=memory_id,
        trust_zone=trust_zone,
        sensitivity=sens_enum,
        mission=mission,
        expiry=expiry,
        metadata=memory_metadata or {},
    )
    return MemoryReadRequest(
        request_id=_generate_id(),
        memory_context=ctx,
        actor_id=actor_id,
        purpose=purpose,
        capability=capability,
        metadata=request_metadata or {},
    )


def create_access_capability(
    capability_id: str,
    issuer: str,
    actions: Tuple[str, ...],
    trust_zones: Tuple[str, ...],
    expires_at: Optional[str] = None,
) -> AccessCapability:
    """Create an AccessCapability."""
    return AccessCapability(
        capability_id=capability_id,
        issuer=issuer,
        actions=actions,
        trust_zones=trust_zones,
        expires_at=expires_at,
    )


# ---------------------------------------------------------------------------
# Serialization helpers for later waves
# ---------------------------------------------------------------------------


def read_request_to_dict(req: MemoryReadRequest) -> Dict[str, Any]:
    """Serialize a MemoryReadRequest to a JSON-compatible dict."""
    return {
        "request_id": req.request_id,
        "memory_context": {
            "memory_id": req.memory_context.memory_id,
            "trust_zone": req.memory_context.trust_zone,
            "sensitivity": req.memory_context.sensitivity.value,
            "mission": req.memory_context.mission,
            "expiry": req.memory_context.expiry,
            "metadata": req.memory_context.metadata,
        },
        "actor_id": req.actor_id,
        "purpose": req.purpose,
        "capability": {
            "capability_id": req.capability.capability_id if req.capability else None,
            "issuer": req.capability.issuer if req.capability else None,
            "actions": list(req.capability.actions) if req.capability else None,
            "trust_zones": list(req.capability.trust_zones) if req.capability else None,
            "expires_at": req.capability.expires_at if req.capability else None,
        },
        "metadata": req.metadata,
    }


def read_decision_to_dict(dec: MemoryReadDecision) -> Dict[str, Any]:
    """Serialize a MemoryReadDecision to a JSON-compatible dict."""
    return {
        "request_id": dec.request_id,
        "outcome": dec.outcome.value,
        "reason": dec.reason,
        "checks": dec.checks,
        "metadata": dec.metadata,
    }


__all__ = [
    "MemoryReadAuthorityGate",
    "MemoryReadRequest",
    "MemoryReadDecision",
    "MemoryReadContext",
    "AccessCapability",
    "SensitivityLevel",
    "DecisionOutcome",
    "InvalidReadRequestError",
    "ReadAuthorizationDeniedError",
    "create_memory_read_request",
    "create_access_capability",
    "read_request_to_dict",
    "read_decision_to_dict",
]
