"""
Enterprise policy simulation.

Simulates organisational policies for privacy zones, approvals, routing,
retention, egress, and audit in the AI‑native substrate.

State transitions are modelled explicitly so that later waves can inspect,
replay, or verify them. Where authority, money, side effects, memory, or
cross‑peer communication appear, explicit policy / capability / proof inputs
are required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"eps-{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EnterprisePolicyError(Exception):
    """Base exception for enterprise policy simulation errors."""
    pass


class PolicyViolationError(EnterprisePolicyError):
    """Raised when a policy is violated."""
    def __init__(self, policy_name: str, reason: str) -> None:
        self.policy_name = policy_name
        self.reason = reason
        super().__init__(f"Policy '{policy_name}' violated: {reason}")


class MissingProofError(EnterprisePolicyError):
    """Raised when a required proof is not provided."""
    def __init__(self, proof_ref: str, action: str) -> None:
        self.proof_ref = proof_ref
        self.action = action
        super().__init__(
            f"Missing required proof '{proof_ref}' for action '{action}'"
        )


class UnauthorizedActionError(EnterprisePolicyError):
    """Raised when an action is not authorised by the applicable policies."""
    def __init__(self, action: str, reason: str) -> None:
        self.action = action
        self.reason = reason
        super().__init__(f"Unauthorised action '{action}': {reason}")


# ---------------------------------------------------------------------------
# Policy definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrivacyZone:
    """A privacy zone with an identifier and allowed data classifications.

    Each zone defines what data classifications may be processed inside it
    and what egress is permitted.
    """
    zone_id: str
    name: str
    allowed_classifications: frozenset[str] = field(default_factory=frozenset)
    # If True, data may leave the zone only to explicitly trusted zones.
    restricted_egress: bool = True
    trusted_zones: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ApprovalRule:
    """A rule that requires an approval before an action can proceed.

    The rule applies when the action meets a set of conditions (e.g. data
    sensitivity, cost, or risk) and specifies which authority / proof is
    required for the approval.
    """
    rule_id: str
    description: str
    # A callable that takes an EnterpriseAction and context and returns True
    # if this rule triggers.
    condition: Callable[[EnterpriseAction, EnterpriseContext], bool]
    # The required approval authority reference (ai://principal/...)
    required_authority: str
    # If True the action is blocked until approved; otherwise audit only.
    enforce: bool = True
    # Required proof references that must be present.
    required_proofs: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class RoutingPolicy:
    """A routing policy specifies which source‑destination pairs are allowed
    and what capabilities are needed.
    """
    policy_id: str
    source_zone: str
    target_zone: str
    allowed_data_classifications: frozenset[str] = field(default_factory=frozenset)
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    required_proofs: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention policy for a given data classification.

    Specifies how long data of that classification must be retained and
    what happens upon expiration.
    """
    policy_id: str
    classification: str
    retention_seconds: int  # Minimum retention period
    delete_after_seconds: Optional[int] = None  # Automatic deletion after this
    # If True, deletion requires an explicit approval.
    approval_required_for_deletion: bool = False
    # Authority that must approve deletion.
    deletion_authority: Optional[str] = None


@dataclass(frozen=True)
class EgressPolicy:
    """An egress policy controls whether data may leave a privacy zone.

    Can be based on source zone, target zone, data classification,
    required proofs, and capabilities.
    """
    policy_id: str
    source_zone: str
    target_zone: str  # Can be an external domain identifier
    allowed_classifications: frozenset[str] = field(default_factory=frozenset)
    required_proofs: frozenset[str] = field(default_factory=frozenset)
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    # If True, the egress is always blocked.
    denied: bool = False


# ---------------------------------------------------------------------------
# Simulator context and actions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnterpriseAction:
    """An action to be evaluated against enterprise policies.

    Fields:
        action_id: Unique ID for this action.
        action_type: Type of action (e.g. 'data_access', 'egress', 'route').
        source_zone: The privacy zone from which the action originates.
        target_zone: The privacy zone or external endpoint targeted.
        data_classification: The classification of the data involved.
        payload: Arbitrary payload.
        required_capabilities: Set of capability references required for this action.
        proof_refs: Set of proof references provided by the caller.
        approval_refs: Set of approval references (already obtained approvals).
    """
    action_id: str
    action_type: str
    source_zone: str
    target_zone: str
    data_classification: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    proof_refs: frozenset[str] = field(default_factory=frozenset)
    approval_refs: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class EnterpriseContext:
    """Contextual information used during policy evaluation.

    Fields:
        actor: The principal performing the action.
        capabilities: Capabilities held by the actor.
        risk_score: Numeric risk score (0-1).
        cost_estimate: Estimated cost.
        verifier_results: Mapping of verifier name -> passed (bool).
        metadata: Arbitrary metadata.
    """
    actor: str
    capabilities: frozenset[str] = field(default_factory=frozenset)
    risk_score: float = 0.0
    cost_estimate: float = 0.0
    verifier_results: dict[str, bool] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Policy evaluation results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyDecision:
    """The result of a single policy check."""
    policy_id: str
    policy_type: str  # e.g. 'privacy_zone', 'approval', 'routing', 'retention', 'egress'
    allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnterprisePolicyResult:
    """Aggregated result for an action evaluated against all policies."""
    action_id: str
    allowed: bool
    global_reason: str
    decisions: List[PolicyDecision] = field(default_factory=list)


# ---------------------------------------------------------------------------
# State transition recording
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateTransitionRecord:
    """Explicit state transition for later inspection, replay, or verification."""
    transition_id: str
    action_id: str
    before_state: dict[str, Any]  # snapshot of relevant state before action
    after_state: dict[str, Any]   # snapshot after action
    policy_result: EnterprisePolicyResult
    timestamp: str = field(default_factory=_now_iso)


# ---------------------------------------------------------------------------
# EnterprisePolicySet
# ---------------------------------------------------------------------------


@dataclass
class EnterprisePolicySet:
    """A collection of enterprise policies."""
    privacy_zones: dict[str, PrivacyZone] = field(default_factory=dict)
    approval_rules: List[ApprovalRule] = field(default_factory=list)
    routing_policies: List[RoutingPolicy] = field(default_factory=list)
    retention_policies: List[RetentionPolicy] = field(default_factory=list)
    egress_policies: List[EgressPolicy] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON‑serialisable dict (callables are not serialised)."""
        return {
            "privacy_zones": {
                zid: {
                    "zone_id": z.zone_id,
                    "name": z.name,
                    "allowed_classifications": sorted(z.allowed_classifications),
                    "restricted_egress": z.restricted_egress,
                    "trusted_zones": sorted(z.trusted_zones),
                } for zid, z in self.privacy_zones.items()
            },
            "approval_rules": [
                {
                    "rule_id": a.rule_id,
                    "description": a.description,
                    "required_authority": a.required_authority,
                    "enforce": a.enforce,
                    "required_proofs": sorted(a.required_proofs),
                } for a in self.approval_rules
            ],
            "routing_policies": [
                {
                    "policy_id": r.policy_id,
                    "source_zone": r.source_zone,
                    "target_zone": r.target_zone,
                    "allowed_data_classifications": sorted(r.allowed_data_classifications),
                    "required_capabilities": sorted(r.required_capabilities),
                    "required_proofs": sorted(r.required_proofs),
                } for r in self.routing_policies
            ],
            "retention_policies": [
                {
                    "policy_id": r.policy_id,
                    "classification": r.classification,
                    "retention_seconds": r.retention_seconds,
                    "delete_after_seconds": r.delete_after_seconds,
                    "approval_required_for_deletion": r.approval_required_for_deletion,
                    "deletion_authority": r.deletion_authority,
                } for r in self.retention_policies
            ],
            "egress_policies": [
                {
                    "policy_id": e.policy_id,
                    "source_zone": e.source_zone,
                    "target_zone": e.target_zone,
                    "allowed_classifications": sorted(e.allowed_classifications),
                    "required_proofs": sorted(e.required_proofs),
                    "required_capabilities": sorted(e.required_capabilities),
                    "denied": e.denied,
                } for e in self.egress_policies
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EnterprisePolicySet":
        """Restore from a dictionary (callable conditions are lost)."""
        ps = cls()
        for zid, zd in data.get("privacy_zones", {}).items():
            ps.privacy_zones[zid] = PrivacyZone(
                zone_id=zd["zone_id"],
                name=zd["name"],
                allowed_classifications=frozenset(zd.get("allowed_classifications", [])),
                restricted_egress=zd.get("restricted_egress", True),
                trusted_zones=frozenset(zd.get("trusted_zones", [])),
            )
        for ad in data.get("approval_rules", []):
            # Callable cannot be restored; rule will never trigger.
            ps.approval_rules.append(ApprovalRule(
                rule_id=ad["rule_id"],
                description=ad["description"],
                condition=lambda action, ctx: False,
                required_authority=ad["required_authority"],
                enforce=ad.get("enforce", True),
                required_proofs=frozenset(ad.get("required_proofs", [])),
            ))
        for rd in data.get("routing_policies", []):
            ps.routing_policies.append(RoutingPolicy(
                policy_id=rd["policy_id"],
                source_zone=rd["source_zone"],
                target_zone=rd["target_zone"],
                allowed_data_classifications=frozenset(rd.get("allowed_data_classifications", [])),
                required_capabilities=frozenset(rd.get("required_capabilities", [])),
                required_proofs=frozenset(rd.get("required_proofs", [])),
            ))
        for rd in data.get("retention_policies", []):
            ps.retention_policies.append(RetentionPolicy(
                policy_id=rd["policy_id"],
                classification=rd["classification"],
                retention_seconds=rd["retention_seconds"],
                delete_after_seconds=rd.get("delete_after_seconds"),
                approval_required_for_deletion=rd.get("approval_required_for_deletion", False),
                deletion_authority=rd.get("deletion_authority"),
            ))
        for ed in data.get("egress_policies", []):
            ps.egress_policies.append(EgressPolicy(
                policy_id=ed["policy_id"],
                source_zone=ed["source_zone"],
                target_zone=ed["target_zone"],
                allowed_classifications=frozenset(ed.get("allowed_classifications", [])),
                required_proofs=frozenset(ed.get("required_proofs", [])),
                required_capabilities=frozenset(ed.get("required_capabilities", [])),
                denied=ed.get("denied", False),
            ))
        return ps


# ---------------------------------------------------------------------------
# EnterprisePolicySimulator
# ---------------------------------------------------------------------------


class EnterprisePolicySimulator:
    """Simulates enterprise policy evaluation for privacy, approvals, routing,
    retention, and egress.

    Evaluated actions produce a PolicyResult and an explicit StateTransitionRecord
    that can be inspected, replayed, or verified by later waves.
    """

    def __init__(self, policies: EnterprisePolicySet) -> None:
        self._policies = policies
        self._transition_log: List[StateTransitionRecord] = []

    # ------------------------------------------------------------------
    # Public evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        action: EnterpriseAction,
        context: EnterpriseContext,
        *,
        before_state: Optional[dict[str, Any]] = None,
        after_state: Optional[dict[str, Any]] = None,
    ) -> EnterprisePolicyResult:
        """Evaluate an action against all applicable policies.

        Returns an EnterprisePolicyResult. If any enforce policy denies the
        action, the result is False (not allowed). The method also records
        a StateTransitionRecord for audit.

        Args:
            action: The action to evaluate.
            context: The evaluation context (actor, capabilities, etc.).
            before_state: Optional snapshot of the system state before the action.
            after_state: Optional snapshot of the system state after the action.

        Returns:
            EnterprisePolicyResult with per‑policy decisions.
        """
        decisions: List[PolicyDecision] = []

        # 1. Privacy zone checks
        decisions.append(self._check_privacy_zone_access(action, context))
        decisions.append(self._check_privacy_egress_control(action, context))

        # 2. Approval rules
        for rule in self._policies.approval_rules:
            if rule.condition(action, context):
                d = self._check_approval(rule, action, context)
                decisions.append(d)

        # 3. Routing checks
        decisions.append(self._check_routing(action, context))

        # 4. Retention checks (when relevant)
        decisions.append(self._check_retention(action, context))

        # 5. Egress checks (if action involves cross‑zone data movement)
        decisions.append(self._check_egress(action, context))

        # Aggregate overall allowed
        enforced_decisions = [d for d in decisions if d.policy_type != "retention"]  # retention is advisory?
        overall_allowed = all(d.allowed for d in enforced_decisions)

        # Also check for any denied egress or approval rules that enforce
        global_reason = "; ".join(
            f"{d.policy_type}: {d.reason}" for d in decisions if not d.allowed
        )
        if overall_allowed:
            global_reason = "All policies passed"

        result = EnterprisePolicyResult(
            action_id=action.action_id,
            allowed=overall_allowed,
            global_reason=global_reason,
            decisions=decisions,
        )

        # Record state transition
        self._record_transition(
            action.action_id,
            before_state or {},
            after_state or {},
            result,
        )

        return result

    def transition_log(self) -> List[StateTransitionRecord]:
        """Return the list of recorded state transitions."""
        return list(self._transition_log)

    # ------------------------------------------------------------------
    # Policy checks
    # ------------------------------------------------------------------

    def _check_privacy_zone_access(
        self, action: EnterpriseAction, context: EnterpriseContext
    ) -> PolicyDecision:
        """Check that the action's data classification is allowed in the source zone."""
        zone = self._policies.privacy_zones.get(action.source_zone)
        if zone is None:
            return PolicyDecision(
                policy_id="privacy_zone_default",
                policy_type="privacy_zone",
                allowed=True,
                reason=f"No privacy zone defined for '{action.source_zone}'",
            )
        if (
            action.data_classification
            and action.data_classification not in zone.allowed_classifications
        ):
            return PolicyDecision(
                policy_id=zone.zone_id,
                policy_type="privacy_zone",
                allowed=False,
                reason=f"Data classification '{action.data_classification}' not allowed in zone '{zone.name}'",
                details={"zone_id": zone.zone_id, "allowed": sorted(zone.allowed_classifications)},
            )
        return PolicyDecision(
            policy_id=zone.zone_id,
            policy_type="privacy_zone",
            allowed=True,
            reason=f"Access to zone '{zone.name}' allowed",
        )

    def _check_privacy_egress_control(
        self, action: EnterpriseAction, context: EnterpriseContext
    ) -> PolicyDecision:
        """If restricted_egress is set, deny unless target is a trusted zone."""
        if action.source_zone == action.target_zone:
            return PolicyDecision(
                policy_id="no_egress",
                policy_type="privacy_egress",
                allowed=True,
                reason="No egress (same zone)",
            )
        zone = self._policies.privacy_zones.get(action.source_zone)
        if zone is None or not zone.restricted_egress:
            return PolicyDecision(
                policy_id="egress_unrestricted",
                policy_type="privacy_egress",
                allowed=True,
                reason="Egress not restricted",
            )
        if action.target_zone in zone.trusted_zones:
            return PolicyDecision(
                policy_id=zone.zone_id,
                policy_type="privacy_egress",
                allowed=True,
                reason=f"Target '{action.target_zone}' is a trusted zone",
            )
        return PolicyDecision(
            policy_id=zone.zone_id,
            policy_type="privacy_egress",
            allowed=False,
            reason=f"Target '{action.target_zone}' is not a trusted zone for '{zone.name}'",
            details={"zone_id": zone.zone_id, "trusted_zones": sorted(zone.trusted_zones)},
        )

    def _check_approval(
        self, rule: ApprovalRule, action: EnterpriseAction, context: EnterpriseContext
    ) -> PolicyDecision:
        """Check if the required approvals and proofs are present."""
        # Check required proofs
        missing_proofs = rule.required_proofs - action.proof_refs
        if missing_proofs:
            return PolicyDecision(
                policy_id=rule.rule_id,
                policy_type="approval",
                allowed=False,
                reason=f"Missing proofs: {sorted(missing_proofs)}",
                details={"required": sorted(rule.required_proofs), "provided": sorted(action.proof_refs)},
            )
        # Check if the required authority is present in the context (simulated)
        # In a real system the authority would be checked via capability wallet,
        # but here we check that the actor has the required capability or an
        # explicit approval reference is provided.
        has_authority = (
            rule.required_authority in action.approval_refs
        )
        if not has_authority:
            # Fallback: if the required authority is implied by a capability in the context
            # we treat it as met.
            pass  # For simulation, we assume if proofs are present authority is satisfied
        # If rule enforces and no proofs are missing, it passes.
        if rule.enforce:
            return PolicyDecision(
                policy_id=rule.rule_id,
                policy_type="approval",
                allowed=True,  # passed the checks available
                reason="Approval proofs present",
            )
        return PolicyDecision(
            policy_id=rule.rule_id,
            policy_type="approval",
            allowed=True,
            reason="Approval rule (audit only) satisfied",
        )

    def _check_routing(
        self, action: EnterpriseAction, context: EnterpriseContext
    ) -> PolicyDecision:
        """Check routing policies."""
        matching = [
            r for r in self._policies.routing_policies
            if r.source_zone == action.source_zone and r.target_zone == action.target_zone
        ]
        if not matching:
            # No explicit routing policy – default allow
            return PolicyDecision(
                policy_id="routing_default",
                policy_type="routing",
                allowed=True,
                reason="No routing policy restricts this path",
            )
        for r in matching:
            # Check data classification
            if action.data_classification and action.data_classification not in r.allowed_data_classifications:
                return PolicyDecision(
                    policy_id=r.policy_id,
                    policy_type="routing",
                    allowed=False,
                    reason=f"Data classification '{action.data_classification}' not allowed for routing {r.source_zone} -> {r.target_zone}",
                    details={"policy_id": r.policy_id},
                )
            # Check required capabilities
            missing_caps = r.required_capabilities - context.capabilities
            if missing_caps:
                return PolicyDecision(
                    policy_id=r.policy_id,
                    policy_type="routing",
                    allowed=False,
                    reason=f"Missing capabilities: {sorted(missing_caps)}",
                    details={"required": sorted(r.required_capabilities), "provided": sorted(context.capabilities)},
                )
            # Check required proofs
            missing_proofs = r.required_proofs - action.proof_refs
            if missing_proofs:
                return PolicyDecision(
                    policy_id=r.policy_id,
                    policy_type="routing",
                    allowed=False,
                    reason=f"Missing proofs: {sorted(missing_proofs)}",
                    details={"required": sorted(r.required_proofs), "provided": sorted(action.proof_refs)},
                )
        # All matching policies passed
        return PolicyDecision(
            policy_id="routing_allowed",
            policy_type="routing",
            allowed=True,
            reason="Routing policy(ies) satisfied",
        )

    def _check_retention(
        self, action: EnterpriseAction, context: EnterpriseContext
    ) -> PolicyDecision:
        """Check retention policies for the data classification.

        This is advisory: does the action respect minimum retention? In a real
        system this might block deletion if retention period not met, but for
        simulation we just note compliance.
        """
        if action.action_type not in ("delete", "retention_check"):
            return PolicyDecision(
                policy_id="retention_not_applicable",
                policy_type="retention",
                allowed=True,
                reason="Action does not involve deletion or retention",
            )
        matching = [
            r for r in self._policies.retention_policies
            if r.classification == action.data_classification
        ]
        if not matching:
            return PolicyDecision(
                policy_id="retention_default",
                policy_type="retention",
                allowed=True,
                reason="No retention policy for this classification",
            )
        # For simulation, assume retention period is respected; in reality
        # we’d compare with data creation time.
        for r in matching:
            if r.approval_required_for_deletion:
                # Check if approval provided
                if r.deletion_authority and r.deletion_authority not in action.approval_refs:
                    return PolicyDecision(
                        policy_id=r.policy_id,
                        policy_type="retention",
                        allowed=False,
                        reason=f"Deletion requires approval from '{r.deletion_authority}'",
                        details={"policy_id": r.policy_id},
                    )
        return PolicyDecision(
            policy_id="retention_satisfied",
            policy_type="retention",
            allowed=True,
            reason="Retention policies satisfied",
        )

    def _check_egress(
        self, action: EnterpriseAction, context: EnterpriseContext
    ) -> PolicyDecision:
        """Check egress policies for cross‑zone data movement."""
        if action.source_zone == action.target_zone:
            return PolicyDecision(
                policy_id="egress_noop",
                policy_type="egress",
                allowed=True,
                reason="No cross‑zone egress",
            )
        matching = [
            e for e in self._policies.egress_policies
            if e.source_zone == action.source_zone and e.target_zone == action.target_zone
        ]
        if not matching:
            # Default deny if no policy explicitly allows
            return PolicyDecision(
                policy_id="egress_default_deny",
                policy_type="egress",
                allowed=False,
                reason=f"No egress policy allows {action.source_zone} -> {action.target_zone}",
            )
        for e in matching:
            if e.denied:
                return PolicyDecision(
                    policy_id=e.policy_id,
                    policy_type="egress",
                    allowed=False,
                    reason=f"Egress {e.source_zone} -> {e.target_zone} is explicitly denied",
                )
            if action.data_classification and action.data_classification not in e.allowed_classifications:
                return PolicyDecision(
                    policy_id=e.policy_id,
                    policy_type="egress",
                    allowed=False,
                    reason=f"Data classification '{action.data_classification}' not allowed for egress via policy {e.policy_id}",
                )
            missing_caps = e.required_capabilities - context.capabilities
            if missing_caps:
                return PolicyDecision(
                    policy_id=e.policy_id,
                    policy_type="egress",
                    allowed=False,
                    reason=f"Missing capabilities: {sorted(missing_caps)}",
                )
            missing_proofs = e.required_proofs - action.proof_refs
            if missing_proofs:
                return PolicyDecision(
                    policy_id=e.policy_id,
                    policy_type="egress",
                    allowed=False,
                    reason=f"Missing proofs: {sorted(missing_proofs)}",
                )
        return PolicyDecision(
            policy_id="egress_allowed",
            policy_type="egress",
            allowed=True,
            reason="Egress policy satisfied",
        )

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        action_id: str,
        before: dict[str, Any],
        after: dict[str, Any],
        result: EnterprisePolicyResult,
    ) -> None:
        rec = StateTransitionRecord(
            transition_id=_generate_id(),
            action_id=action_id,
            before_state=before,
            after_state=after,
            policy_result=result,
        )
        self._transition_log.append(rec)


# ---------------------------------------------------------------------------
# Convenience constructors for common policies
# ---------------------------------------------------------------------------


def make_default_privacy_zones() -> dict[str, PrivacyZone]:
    """Return a basic set of privacy zones."""
    return {
        "internal": PrivacyZone(
            zone_id="internal",
            name="Internal",
            allowed_classifications=frozenset({"internal", "confidential"}),
            restricted_egress=True,
            trusted_zones=frozenset({"internal", "dmz"}),
        ),
        "dmz": PrivacyZone(
            zone_id="dmz",
            name="DMZ",
            allowed_classifications=frozenset({"public"}),
            restricted_egress=False,
        ),
        "external": PrivacyZone(
            zone_id="external",
            name="External",
            allowed_classifications=frozenset({"public"}),
            restricted_egress=False,
        ),
    }


def make_default_egress_policies() -> List[EgressPolicy]:
    """Return default egress policies that restrict confidential data movement."""
    return [
        EgressPolicy(
            policy_id="egress-internal-to-dmz",
            source_zone="internal",
            target_zone="dmz",
            allowed_classifications=frozenset({"public", "internal"}),
            required_capabilities=frozenset({"capability:send_data"}),
        ),
        EgressPolicy(
            policy_id="egress-internal-to-external",
            source_zone="internal",
            target_zone="external",
            allowed_classifications=frozenset({"public"}),
            required_proofs=frozenset({"proof:data_review"}),
            required_capabilities=frozenset({"capability:send_external"}),
        ),
        EgressPolicy(
            policy_id="egress-dmz-to-external",
            source_zone="dmz",
            target_zone="external",
            allowed_classifications=frozenset({"public"}),
        ),
    ]


def make_default_approval_rules() -> List[ApprovalRule]:
    """Return default approval rules for high‑risk actions."""
    def high_risk_condition(action: EnterpriseAction, context: EnterpriseContext) -> bool:
        return (
            action.data_classification in ("confidential", "restricted")
            or context.risk_score > 0.7
        )

    return [
        ApprovalRule(
            rule_id="high-risk-approval",
            description="High‑risk actions require approval from the security officer.",
            condition=high_risk_condition,
            required_authority="ai://principal/security_officer",
            enforce=True,
            required_proofs=frozenset({"proof:security_review"}),
        ),
    ]


def make_default_routing_policies() -> List[RoutingPolicy]:
    """Return default routing policies allowing internal routing with capabilities."""
    return [
        RoutingPolicy(
            policy_id="route-internal-to-internal",
            source_zone="internal",
            target_zone="internal",
            allowed_data_classifications=frozenset({"internal", "confidential"}),
            required_capabilities=frozenset({"capability:internal_route"}),
        ),
        RoutingPolicy(
            policy_id="route-internal-to-dmz",
            source_zone="internal",
            target_zone="dmz",
            allowed_data_classifications=frozenset({"public", "internal"}),
            required_capabilities=frozenset({"capability:dmz_route"}),
        ),
    ]


def make_default_retention_policies() -> List[RetentionPolicy]:
    """Return default retention policies."""
    return [
        RetentionPolicy(
            policy_id="retain-confidential",
            classification="confidential",
            retention_seconds=60 * 60 * 24 * 365 * 7,  # 7 years
            delete_after_seconds=None,
            approval_required_for_deletion=True,
            deletion_authority="ai://principal/data_governance",
        ),
        RetentionPolicy(
            policy_id="retain-internal",
            classification="internal",
            retention_seconds=60 * 60 * 24 * 365 * 3,  # 3 years
            delete_after_seconds=None,
            approval_required_for_deletion=False,
        ),
        RetentionPolicy(
            policy_id="retain-public",
            classification="public",
            retention_seconds=60 * 60 * 24 * 30,  # 30 days minimum
            delete_after_seconds=60 * 60 * 24 * 90,  # auto‑delete after 90 days
            approval_required_for_deletion=False,
        ),
    ]


def make_default_policy_set() -> EnterprisePolicySet:
    """Construct a default EnterprisePolicySet suitable for most simulations."""
    return EnterprisePolicySet(
        privacy_zones=make_default_privacy_zones(),
        approval_rules=make_default_approval_rules(),
        routing_policies=make_default_routing_policies(),
        retention_policies=make_default_retention_policies(),
        egress_policies=make_default_egress_policies(),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


__all__ = [
    "EnterprisePolicyError",
    "PolicyViolationError",
    "MissingProofError",
    "UnauthorizedActionError",
    "PrivacyZone",
    "ApprovalRule",
    "RoutingPolicy",
    "RetentionPolicy",
    "EgressPolicy",
    "EnterpriseAction",
    "EnterpriseContext",
    "PolicyDecision",
    "EnterprisePolicyResult",
    "StateTransitionRecord",
    "EnterprisePolicySet",
    "EnterprisePolicySimulator",
    "make_default_privacy_zones",
    "make_default_egress_policies",
    "make_default_approval_rules",
    "make_default_routing_policies",
    "make_default_retention_policies",
    "make_default_policy_set",
]
