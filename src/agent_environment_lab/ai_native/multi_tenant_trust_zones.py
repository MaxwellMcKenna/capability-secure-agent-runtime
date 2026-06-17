"""Multi-tenant trust zones for identity, memory, work, and routing enforcement.

Defines personal, team, enterprise, contractor, verifier, and public zones
and enforces cross‑zone access policies across four dimensions.

All enforcement decisions are explicit state transitions (access request →
access decision) that later waves can inspect, replay, or verify.
Requires explicit policy / capability / proof inputs whenever authority,
memory, or cross‑peer communication is involved.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Zone & dimension enums
# ---------------------------------------------------------------------------

class Zone(str, Enum):
    """Trust zone labels ordered from personal to public."""
    PERSONAL = "personal"
    TEAM = "team"
    ENTERPRISE = "enterprise"
    CONTRACTOR = "contractor"
    VERIFIER = "verifier"
    PUBLIC = "public"


class AccessDimension(str, Enum):
    """The four enforcement dimensions."""
    IDENTITY = "identity"
    MEMORY = "memory"
    WORK = "work"
    ROUTING = "routing"


# ---------------------------------------------------------------------------
# Policy primitives
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZoneAccessRule:
    """A single access rule for one (source‑zone, target‑zone, dimension) triple.

    If *allowed* is False the access is denied unconditionally.
    If *required_capability_ref* is set, the access request must carry an
    exact matching capability reference to be granted.
    """
    source_zone: Zone
    target_zone: Zone
    dimension: AccessDimension
    allowed: bool
    required_capability_ref: Optional[str] = None

    def matches(self, source: Zone, target: Zone, dim: AccessDimension) -> bool:
        """Return True if this rule applies to the given parameters."""
        return (
            self.source_zone == source
            and self.target_zone == target
            and self.dimension == dim
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON‑safe dict."""
        return {
            "source_zone": self.source_zone.value,
            "target_zone": self.target_zone.value,
            "dimension": self.dimension.value,
            "allowed": self.allowed,
            "required_capability_ref": self.required_capability_ref,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ZoneAccessRule":
        """Deserialise from a dict produced by `to_dict`."""
        return cls(
            source_zone=Zone(data["source_zone"]),
            target_zone=Zone(data["target_zone"]),
            dimension=AccessDimension(data["dimension"]),
            allowed=data["allowed"],
            required_capability_ref=data.get("required_capability_ref"),
        )


class MultiTenantPolicy:
    """A policy that stores zone access rules and answers permission checks.

    Rules are keyed by (source_zone, target_zone, dimension).  Missing
    entries are treated as “deny”.
    """

    def __init__(self, rules: Optional[List[ZoneAccessRule]] = None) -> None:
        self._rules: Dict[Tuple[Zone, Zone, AccessDimension], ZoneAccessRule] = {}
        if rules:
            for rule in rules:
                self.add_rule(rule)

    def add_rule(self, rule: ZoneAccessRule) -> None:
        """Insert or overwrite a rule."""
        key = (rule.source_zone, rule.target_zone, rule.dimension)
        self._rules[key] = rule

    def is_allowed(
        self,
        source: Zone,
        target: Zone,
        dimension: AccessDimension,
        capability_ref: Optional[str] = None,
    ) -> bool:
        """Return True only if an explicit ALLOW rule applies and capability requirement is met."""
        key = (source, target, dimension)
        rule = self._rules.get(key)
        if rule is None:
            return False
        if not rule.allowed:
            return False
        if rule.required_capability_ref and rule.required_capability_ref != capability_ref:
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Export the policy as a dict."""
        return {
            "rules": [rule.to_dict() for rule in self._rules.values()]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiTenantPolicy":
        """Import a policy from a dict (for replay / restore)."""
        rules = [ZoneAccessRule.from_dict(r) for r in data.get("rules", [])]
        return cls(rules)


def default_multi_tenant_policy() -> MultiTenantPolicy:
    """Return a sensible default policy.

    Cross‑zone matrix (allowed unless noted):
      * PERSONAL can only access itself.
      * TEAM can access PERSONAL and itself.
      * ENTERPRISE can access PERSONAL, TEAM, and itself.
      * CONTRACTOR can access itself and PUBLIC.
      * VERIFIER can access everything.
      * PUBLIC can only access itself.

    The same matrix is applied to all four dimensions for simplicity.
    """
    matrix: Dict[Tuple[Zone, Zone], bool] = {}

    # Build a base matrix of allowed pairs
    for src in Zone:
        for tgt in Zone:
            pair = (src, tgt)
            if src == tgt:
                matrix[pair] = True
            elif src == Zone.TEAM and tgt == Zone.PERSONAL:
                matrix[pair] = True
            elif src == Zone.ENTERPRISE and tgt in (Zone.PERSONAL, Zone.TEAM):
                matrix[pair] = True
            elif src == Zone.CONTRACTOR and tgt == Zone.PUBLIC:
                matrix[pair] = True
            elif src == Zone.VERIFIER:
                matrix[pair] = True
            else:
                matrix[pair] = False

    policy = MultiTenantPolicy()
    for dim in AccessDimension:
        for (src, tgt), allowed in matrix.items():
            policy.add_rule(
                ZoneAccessRule(
                    source_zone=src,
                    target_zone=tgt,
                    dimension=dim,
                    allowed=allowed,
                )
            )
    return policy


# ---------------------------------------------------------------------------
# Access request / decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccessRequest:
    """A request to cross a zone boundary in a given dimension."""
    request_id: str
    source_zone: Zone
    target_zone: Zone
    dimension: AccessDimension
    capability_ref: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "source_zone": self.source_zone.value,
            "target_zone": self.target_zone.value,
            "dimension": self.dimension.value,
            "capability_ref": self.capability_ref,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccessRequest":
        return cls(
            request_id=data["request_id"],
            source_zone=Zone(data["source_zone"]),
            target_zone=Zone(data["target_zone"]),
            dimension=AccessDimension(data["dimension"]),
            capability_ref=data.get("capability_ref"),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class AccessDecision:
    """The outcome of an access request."""
    decision_id: str
    request_id: str
    allowed: bool
    reason: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "request_id": self.request_id,
            "allowed": self.allowed,
            "reason": self.reason,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccessDecision":
        return cls(
            decision_id=data["decision_id"],
            request_id=data["request_id"],
            allowed=data["allowed"],
            reason=data["reason"],
            timestamp=data["timestamp"],
        )


# ---------------------------------------------------------------------------
# Enforcement engine
# ---------------------------------------------------------------------------

class MultiTenantTrustZones:
    """Enforces zone‑based access across identity, memory, work, and routing.

    Encapsulates a policy and records every evaluation as an explicit
    state transition for later inspection, replay, or verification.
    """

    def __init__(self, policy: MultiTenantPolicy) -> None:
        self._policy = policy
        self._decisions: List[AccessDecision] = []

    def check_access(self, request: AccessRequest) -> AccessDecision:
        """Evaluate an access request against the current policy."""
        allowed = self._policy.is_allowed(
            source=request.source_zone,
            target=request.target_zone,
            dimension=request.dimension,
            capability_ref=request.capability_ref,
        )
        reason = "allowed by policy" if allowed else "denied by policy"
        decision = AccessDecision(
            decision_id=_generate_id(),
            request_id=request.request_id,
            allowed=allowed,
            reason=reason,
            timestamp=_now_iso(),
        )
        self._decisions.append(decision)
        return decision

    def get_decisions(self) -> List[AccessDecision]:
        """Return all decisions recorded so far."""
        return list(self._decisions)
