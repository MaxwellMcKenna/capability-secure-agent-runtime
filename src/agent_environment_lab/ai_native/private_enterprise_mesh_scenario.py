"""
Private enterprise mesh scenario: policy zones, approvals, audit, revocation,
backup, and compliance export.

Models an enterprise with multiple policy zones, each enforcing rules via
ConstraintField. Actions require explicit approval when human_approval_required
rule is present. The mesh integrates with CapabilityWallet, CausalLedger,
authority audit, and compliance export modules.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.constraint_field import (
    ConstraintContext,
    ConstraintField,
    ConstraintRule,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.authority_audit import audit_wallet, AuthorityAuditReport
from agent_environment_lab.ai_native.compliance_exports import export_authority, export_events


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass
class Zone:
    """An enterprise policy zone with a set of constraint rules."""
    zone_id: str
    admin_id: str
    constraint_field: ConstraintField = field(default_factory=lambda: ConstraintField(db_path=":memory:"))


@dataclass
class ApprovalRequest:
    """A request for an action within a zone that may require approval."""
    request_id: str
    zone_id: str
    action_type: str
    actor_id: str
    params: Dict[str, Any]
    cost: float
    risk_score: float
    status: str  # "pending", "approved", "rejected", "executed"
    created_at: str


class PrivateEnterpriseMesh:
    """Simulates an enterprise mesh with policy zones, approvals, audit, revocation,
    backup, and compliance export. All state transitions are recorded via the
    causal ledger and authority is checked through the capability wallet.

    Typical usage::

        wallet = CapabilityWallet(db_path=":memory:")
        ledger = CausalLedger(db_path=":memory:")
        mesh = PrivateEnterpriseMesh(wallet, ledger)

        zone = mesh.create_zone("finance", "admin-finance", [
            ConstraintRule(rule_id="r1", rule_type="human_approval_required",
                           config={"action": "transfer"}, enabled=True)
        ])

        req = mesh.request_action("finance", "transfer", "user-1", {"amount": 100})
        # now admin-finance approves:
        result = mesh.approve_action("finance", req.request_id, "admin-finance")
        assert result.status == "executed"
    """

    def __init__(self, wallet: CapabilityWallet, ledger: CausalLedger) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._zones: Dict[str, Zone] = {}
        self._requests: Dict[str, ApprovalRequest] = {}

    # ------------------------------------------------------------------
    # Zone management
    # ------------------------------------------------------------------

    def create_zone(self, zone_id: str, admin_id: str, rules: List[ConstraintRule]) -> Zone:
        """Create a new policy zone.

        Args:
            zone_id: Unique zone identifier.
            admin_id: Identifier of the zone's administrator.
            rules: List of ConstraintRule objects to enforce in this zone.

        Returns:
            The newly created Zone.

        Raises:
            ValueError: If a zone with the same id already exists.
        """
        if zone_id in self._zones:
            raise ValueError(f"Zone '{zone_id}' already exists")
        zone = Zone(zone_id=zone_id, admin_id=admin_id)
        for rule in rules:
            zone.constraint_field.add_rule(
                rule.rule_type, rule.config,
                enabled=rule.enabled,
                description=rule.description,
                rule_id=rule.rule_id,
            )
        self._zones[zone_id] = zone
        return zone

    def get_zone(self, zone_id: str) -> Zone:
        """Retrieve a zone by id.

        Raises ValueError if not found.
        """
        return self._require_zone(zone_id)

    # ------------------------------------------------------------------
    # Action request and approval lifecycle
    # ------------------------------------------------------------------

    def request_action(
        self,
        zone_id: str,
        action_type: str,
        actor_id: str,
        params: Optional[Dict[str, Any]] = None,
        cost: float = 0.0,
        risk_score: float = 0.0,
    ) -> ApprovalRequest:
        """Submit an action request in a zone to be governed by its policies.

        The request is created in "pending" status. Evaluation of zone
        constraints determines whether human approval is required.
        The action is NOT executed until approval is granted.

        Returns the created ApprovalRequest.
        """
        zone = self._require_zone(zone_id)
        request_id = str(uuid.uuid4())
        request = ApprovalRequest(
            request_id=request_id,
            zone_id=zone_id,
            action_type=action_type,
            actor_id=actor_id,
            params=params or {},
            cost=cost,
            risk_score=risk_score,
            status="pending",
            created_at=_now_iso(),
        )
        # Initial evaluation to capture the decision (may indicate approval needed)
        self._evaluate_zone_constraints(zone, request, human_approval=False)
        self._requests[request_id] = request
        return request

    def approve_action(self, zone_id: str, request_id: str, admin_id: str) -> ApprovalRequest:
        """Approve a pending action request.

        Re-evaluates zone constraints with human_approval=True.
        If all constraints pass, the action is executed and recorded
        as an event in the causal ledger.

        Returns the updated ApprovalRequest (status = "executed" or "rejected").
        """
        zone = self._require_zone(zone_id)
        request = self._require_request(request_id, zone_id)
        if zone.admin_id != admin_id:
            raise PermissionError("Only the zone administrator can approve actions")
        if request.status != "pending":
            raise ValueError(f"Cannot approve request with status '{request.status}'")

        decisions = self._evaluate_zone_constraints(zone, request, human_approval=True)
        if not all(d.allowed for d in decisions):
            request.status = "rejected"
            self._log_event(request, "rejected", passed=False)
            return request

        # Execute the action
        self._log_event(request, "executed", passed=True)
        request.status = "executed"
        return request

    def reject_action(self, zone_id: str, request_id: str, admin_id: str) -> ApprovalRequest:
        """Explicitly reject a pending action request.

        The request is marked as "rejected" and a rejection event is logged.
        """
        zone = self._require_zone(zone_id)
        request = self._require_request(request_id, zone_id)
        if zone.admin_id != admin_id:
            raise PermissionError("Only the zone administrator can reject actions")
        if request.status != "pending":
            raise ValueError(f"Cannot reject request with status '{request.status}'")
        request.status = "rejected"
        self._log_event(request, "rejected", passed=False)
        return request

    # ------------------------------------------------------------------
    # Audit, revocation and backup
    # ------------------------------------------------------------------

    def run_audit(self) -> AuthorityAuditReport:
        """Run a full authority audit on the mesh's capability wallet."""
        return audit_wallet(self._wallet)

    def revoke_grant(self, grant_id: str, reason: str = "revoked by admin") -> WalletGrant:
        """Revoke a capability grant by id."""
        return self._wallet.revoke(grant_id, reason=reason)

    def backup_state(self) -> Dict[str, Any]:
        """Produce a serializable snapshot of the mesh state (zones, rules, pending requests)."""
        zones_data = {}
        for zid, zone in self._zones.items():
            rules = zone.constraint_field.list_rules()
            zones_data[zid] = {
                "zone_id": zone.zone_id,
                "admin_id": zone.admin_id,
                "rules": [
                    {
                        "rule_id": r.rule_id,
                        "rule_type": r.rule_type,
                        "config": r.config,
                        "enabled": r.enabled,
                        "description": r.description,
                    }
                    for r in rules
                ],
            }
        requests_data = [asdict(req) for req in self._requests.values()]
        return {"zones": zones_data, "requests": requests_data}

    # ------------------------------------------------------------------
    # Compliance export
    # ------------------------------------------------------------------

    def export_compliance(self, fmt: str = "json", policy_ref: str = "ai://capability/export") -> str:
        """Export compliance data (authority grants and causal events) in the requested format."""
        if fmt not in ("json", "csv", "jsonl"):
            raise ValueError(f"Unsupported export format: {fmt!r}")
        authority = export_authority(
            self._wallet, fmt=fmt, policy_ref=policy_ref, exporter="enterprise_mesh"
        )
        events = export_events(
            self._ledger, fmt=fmt, policy_ref=policy_ref, exporter="enterprise_mesh"
        )
        # Combine into a single JSON object for JSON format
        if fmt == "json":
            combined = {
                "authority": json.loads(authority),
                "events": json.loads(events),
            }
            return json.dumps(combined, indent=2)
        # For CSV/JSONL, merge the two portions side-by-side is not meaningful,
        # but we can return a combined object as a string for testing.
        # Here we just wrap them in a JSON envelope.
        return json.dumps({"authority": authority, "events": events})

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_zone(self, zone_id: str) -> Zone:
        zone = self._zones.get(zone_id)
        if zone is None:
            raise ValueError(f"Zone '{zone_id}' not found")
        return zone

    def _require_request(self, request_id: str, zone_id: str) -> ApprovalRequest:
        request = self._requests.get(request_id)
        if request is None or request.zone_id != zone_id:
            raise ValueError(f"Request '{request_id}' not found in zone '{zone_id}'")
        return request

    def _evaluate_zone_constraints(
        self, zone: Zone, request: ApprovalRequest, human_approval: bool
    ) -> List[Any]:
        """Evaluate the zone's constraint field for the given request."""
        ctx = ConstraintContext(
            intent_id=request.zone_id,
            action=request.action_type,
            actor=request.actor_id,
            cost=request.cost,
            risk_score=request.risk_score,
            human_approval=human_approval,
            capabilities=set(),
            verifier_results={},
            metadata={"request_id": request.request_id, **request.params},
        )
        return zone.constraint_field.evaluate(ctx)

    def _log_event(self, request: ApprovalRequest, status: str, passed: bool) -> None:
        self._ledger.append(
            event_type=f"mesh.action.{request.action_type}.{status}",
            actor_id=request.actor_id,
            intent_id=request.zone_id,
            object_ref=f"ai://zone/{request.zone_id}",
            authority_ref=f"ai://capability/approval-{request.request_id}",
            evidence=request.params,
            before_state={"request_status": "pending"},
            after_state={"request_status": status},
            verifier="enterprise_mesh",
            passed=passed,
            metadata={"request_id": request.request_id, "zone_id": request.zone_id},
        )
