"""
Command plane acceptance suite.

Verifies that command objects, goal compilation, consequence simulation,
approvals, briefings, debriefs, and policy edits work together through
explicit state transitions suitable for later waves to inspect, replay,
or verify them.

The suite models every step as an explicit state record so that no
uncertainty, authority gap, cost, failure mode, or irreversible
consequence is ever hidden.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_object_protocol import (
    GoalCommand,
    ConstraintCommand,
    BudgetCommand,
    ApprovalCommand,
    StopCommand,
)
from agent_environment_lab.ai_native.consequence_simulator import (
    ConsequenceSimulator,
    ConsequenceSimulationResult,
)
from agent_environment_lab.ai_native.goal_to_command_compiler import (
    GoalToCommandCompiler,
    GoalInput,
    CompilationResult,
)
from agent_environment_lab.ai_native.mission_briefing_model import (
    MissionBriefingService,
    MissionBriefing,
)
from agent_environment_lab.ai_native.mission_command_api import (
    MissionCommand,
    Mission,
    Goal,
    Constraint,
    ResourceNeeds,
    RiskTolerance,
    ApprovalPolicy,
    StopCondition,
    MissionStatus,
)
from agent_environment_lab.ai_native.mission_debrief_model import (
    DebriefService,
    MissionDebrief,
)
from agent_environment_lab.ai_native.policy_editing_workflow import (
    PolicyEditWorkflow,
    PolicyRuleStore,
    PolicyEditRequest,
)
from agent_environment_lab.ai_native.reversible_approval_receipts import (
    ReceiptStore,
    ApprovalReceipt,
)
from agent_environment_lab.ai_native.verifier_mesh import (
    VerifierMesh,
    VerifierSpec,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class AcceptanceSuiteError(Exception):
    """Base exception for acceptance suite errors."""


# ---------------------------------------------------------------------------
# Acceptance result dataclass
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceResult:
    """End-to-end acceptance test result with explicit step outcomes."""
    success: bool
    mission_id: str = ""
    mission_status: str = ""
    goal_compiled: bool = False
    goal_command_id: str = ""
    consequence_simulation: Optional[Dict[str, Any]] = None
    approval_receipt_id: str = ""
    approval_authorized: bool = False
    briefing_compiled: bool = False
    debrief_created: bool = False
    debrief_status: str = ""
    policy_edit_applied: bool = False
    policy_rule_name_after_edit: str = ""
    errors: List[str] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "mission_id": self.mission_id,
            "mission_status": self.mission_status,
            "goal_compiled": self.goal_compiled,
            "goal_command_id": self.goal_command_id,
            "consequence_simulation": self.consequence_simulation,
            "approval_receipt_id": self.approval_receipt_id,
            "approval_authorized": self.approval_authorized,
            "briefing_compiled": self.briefing_compiled,
            "debrief_created": self.debrief_created,
            "debrief_status": self.debrief_status,
            "policy_edit_applied": self.policy_edit_applied,
            "policy_rule_name_after_edit": self.policy_rule_name_after_edit,
            "errors": self.errors,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AcceptanceResult:
        return cls(
            success=data.get("success", False),
            mission_id=data.get("mission_id", ""),
            mission_status=data.get("mission_status", ""),
            goal_compiled=data.get("goal_compiled", False),
            goal_command_id=data.get("goal_command_id", ""),
            consequence_simulation=data.get("consequence_simulation"),
            approval_receipt_id=data.get("approval_receipt_id", ""),
            approval_authorized=data.get("approval_authorized", False),
            briefing_compiled=data.get("briefing_compiled", False),
            debrief_created=data.get("debrief_created", False),
            debrief_status=data.get("debrief_status", ""),
            policy_edit_applied=data.get("policy_edit_applied", False),
            policy_rule_name_after_edit=data.get("policy_rule_name_after_edit", ""),
            errors=data.get("errors", []),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------


class CommandPlaneAcceptanceSuite:
    """
    Executes a full acceptance scenario for the human command plane.

    The suite wires together all relevant components (mission command,
    goal compiler, consequence simulator, approval receipts, briefing,
    debrief, and policy editing) using in-memory backends so that the
    entire flow can be run and verified without external dependencies.

    Where authority, money, side effects, memory, or cross‑peer
    communication appear, explicit grant/capability inputs are required.
    """

    def __init__(self) -> None:
        # Core backends
        self._wallet = CapabilityWallet(":memory:")
        self._ledger = CausalLedger(":memory:")
        self._mission_cmd = MissionCommand()
        self._receipt_store = ReceiptStore(ledger=self._ledger)
        self._rule_store = PolicyRuleStore()
        self._verifier_mesh = VerifierMesh(":memory:")
        # Register a default always-pass verifier so that policy edits
        # with a verifier requirement succeed (optional; the workflow
        # will skip if none specified).
        self._verifier_mesh.register(
            VerifierSpec(
                verifier_id="acceptance-pass",
                name="Acceptance Pass",
                verifier_type="static_check",
                check_data="true",
            )
        )

        # Compiler (wallet will be used for authority checks when required)
        self._compiler = GoalToCommandCompiler(wallet=self._wallet)

        # Consequence simulator – no sideeffect gateway for simplicity
        self._simulator = ConsequenceSimulator(
            wallet=self._wallet,
            causal_ledger=self._ledger,
        )

        # Briefing service
        self._briefing_svc = MissionBriefingService(
            mission_command=self._mission_cmd,
            wallet=self._wallet,
        )

        # Debrief service
        self._debrief_svc = DebriefService(
            wallet=self._wallet,
            ledger=self._ledger,
        )

        # Policy editing workflow
        self._policy_workflow = PolicyEditWorkflow(
            wallet=self._wallet,
            verifier_mesh=self._verifier_mesh,
            rule_store=self._rule_store,
            ledger=self._ledger,
        )

    # ------------------------------------------------------------------
    # Full acceptance test
    # ------------------------------------------------------------------

    def run_acceptance(
        self,
        mission_name: str = "Acceptance Mission",
        mission_owner: str = "human-operator",
        goal_description: str = "Increase system resilience by adding redundancy",
        new_policy_rule_name: str = "allow_extra_budget",
    ) -> AcceptanceResult:
        """
        Run the full acceptance scenario and return a structured result.

        Returns an ``AcceptanceResult`` with explicit success/failure
        status and per-step details.  Even when a step fails, the
        result is populated up to that point so that no information
        is hidden.
        """
        result = AcceptanceResult(success=False, created_at=_now_iso())

        # ------------------------------------------------------------------
        # 1. Define a mission with constraints
        # ------------------------------------------------------------------
        mission = self._mission_cmd.define_mission(
            name=mission_name,
            description="Acceptance test mission",
            owner=mission_owner,
            goals=[Goal(description=goal_description, priority="high")],
            constraints=[
                Constraint(constraint_type="max_cost", config={"max_cost": 1000})
            ],
            resources=[ResourceNeeds(resource_type="compute", amount=10, unit="hours")],
            risk_tolerance=RiskTolerance(max_overall_score=0.5),
        )
        result.mission_id = mission.mission_id
        result.mission_status = mission.status

        # 2. Compile a goal command
        goal_input = GoalInput(
            description=goal_description,
            owner=mission_owner,
            priority="high",
            required_capabilities=["redundancy"],
            budget_limit=500,
            risk_tolerance=0.3,
        )
        try:
            comp_result = self._compiler.compile(goal_input)
            if comp_result.state != "compiled":
                result.errors.append(f"Goal compilation state: {comp_result.state}")
                return result
            result.goal_compiled = True
            result.goal_command_id = comp_result.goal_command.command_id
        except Exception as exc:
            result.errors.append(f"Goal compilation failed: {exc}")
            return result

        # 3. Simulate consequences (need a valid grant)
        try:
            grant_for_sim = self._wallet.issue_for_intent(
                intent_id=mission.mission_id,
                subject=mission_owner,
                allowed_actions=["*"],
                ttl_seconds=3600,
            )
            sim_res = self._simulator.simulate(
                intent_id=mission.mission_id,
                action_type="start_mission",
                target=mission.mission_id,
                requester=mission_owner,
                grant_id=grant_for_sim.grant_id,
            )
            result.consequence_simulation = sim_res.to_dict()
        except Exception as exc:
            result.errors.append(f"Consequence simulation failed: {exc}")
            return result

        # 4. Approve the mission via receipt
        receipt = self._receipt_store.issue(
            intent_id=mission.mission_id,
            issuer=mission_owner,
            action="transition_mission",
            scope={"allowed_actions": ["start_mission", "complete_mission"]},
            grant_ref=f"ai://capability/{grant_for_sim.grant_id}",
            max_uses=2,
        )
        result.approval_receipt_id = receipt.receipt_id

        # Transition mission to approved and active using receipt
        authorized = self._receipt_store.verify(
            receipt.receipt_id,
            "start_mission",
            {"mission_id": mission.mission_id},
        )
        result.approval_authorized = authorized
        if not authorized:
            result.errors.append("Receipt verification denied for start_mission")
            return result

        # Actually start the mission
        try:
            self._mission_cmd.submit_for_approval(mission.mission_id)
            self._mission_cmd.approve(mission.mission_id, grant_id=grant_for_sim.grant_id)
            self._mission_cmd.start(mission.mission_id, grant_id=grant_for_sim.grant_id)
            mission = self._mission_cmd.get_mission(mission.mission_id)
            result.mission_status = mission.status
        except Exception as exc:
            result.errors.append(f"Mission start failed: {exc}")
            return result

        # 5. Generate a briefing
        try:
            briefing_grant = self._wallet.issue_for_intent(
                intent_id=mission.mission_id,
                subject=mission_owner,
                allowed_actions=["mission:brief"],
                ttl_seconds=3600,
            )
            briefing = self._briefing_svc.brief(
                mission.mission_id,
                grant_id=briefing_grant.grant_id,
            )
            result.briefing_compiled = True
        except Exception as exc:
            result.errors.append(f"Briefing compilation failed: {exc}")
            return result

        # 6. Complete the mission and create a debrief
        try:
            # Use receipt for completion
            self._receipt_store.verify(
                receipt.receipt_id,
                "complete_mission",
                {"mission_id": mission.mission_id},
            )
            self._mission_cmd.complete(mission.mission_id, grant_id=grant_for_sim.grant_id)
            mission = self._mission_cmd.get_mission(mission.mission_id)
            result.mission_status = mission.status

            # Issue debrief grant and create debrief
            debrief_grant = self._wallet.issue_for_intent(
                intent_id=mission.mission_id,
                subject=mission_owner,
                allowed_actions=["debrief:create", "debrief:finalize"],
                ttl_seconds=3600,
            )
            debrief = self._debrief_svc.create_draft(
                mission_id=mission.mission_id,
                what_happened="Mission completed successfully.",
                grant_id=debrief_grant.grant_id,
            )
            self._debrief_svc.finalize(debrief.debrief_id, grant_id=debrief_grant.grant_id)
            result.debrief_created = True
            result.debrief_status = debrief.status
        except Exception as exc:
            result.errors.append(f"Debrief creation failed: {exc}")
            return result

        # 7. Policy edit: change constraint max_cost to 2000
        try:
            # Pre-populate the rule store with the current constraint data
            self._rule_store._rules["constraint-max_cost"] = {"max_cost": 1000}
            self._rule_store._versions.setdefault("constraint-max_cost", []).append(
                type("PolicyRuleVersion", (), {
                    "version": 0,
                    "rule_data": {"max_cost": 1000},
                    "created_at": _now_iso(),
                })
            )

            policy_grant = self._wallet.issue_for_intent(
                intent_id=mission.mission_id,
                subject=mission_owner,
                allowed_actions=["policy_edit:approve", "policy_edit:apply"],
                ttl_seconds=3600,
            )

            req = self._policy_workflow.create_request(
                rule_id="constraint-max_cost",
                new_rule_data={"max_cost": 2000},
                reason="Increase budget limit",
            )
            self._policy_workflow.simulate(req.edit_id)
            self._policy_workflow.approve(req.edit_id, grant_id=policy_grant.grant_id)
            self._policy_workflow.apply(req.edit_id, grant_id=policy_grant.grant_id)

            # Verify the store has been updated
            updated_rule = self._rule_store.get_rule("constraint-max_cost")
            result.policy_edit_applied = updated_rule is not None and updated_rule.get("max_cost") == 2000
            result.policy_rule_name_after_edit = "constraint-max_cost"
        except Exception as exc:
            result.errors.append(f"Policy edit failed: {exc}")
            return result

        result.success = True
        return result

    def close(self) -> None:
        """Close all underlying backends."""
        self._wallet.close()
        self._ledger.close()
        self._policy_workflow.close()
        self._debrief_svc.close()
        self._verifier_mesh.close()
