"""
Goal-to-command compiler for the AI-native substrate.

Converts human goal descriptions into command objects with missing-info
prompts, risk analysis, authority requirements, proof specifications,
and budget allocations.  Models compilation as an explicit state machine
so that later waves can inspect, replay, or verify the process.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.command_object_protocol import (
    CommandObject,
    GoalCommand,
    ConstraintCommand,
    BudgetCommand,
    ApprovalCommand,
    StopCommand,
    CommandObjectError,
    KIND_TO_CLASS,
)
from agent_environment_lab.ai_native.cost_model import (
    CostEstimate,
    RiskEstimate,
    CostModel,
)
from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PRIORITIES = frozenset({"low", "normal", "high", "critical"})

COMPILER_STATES = frozenset({
    "idle",
    "analyzing",
    "awaiting_info",
    "compiled",
    "failed",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CompilerError(Exception):
    """Base exception for goal-to-command compiler errors."""
    pass

class MissingInfoError(CompilerError):
    """Raised when required information is missing from the goal input.

    The ``prompts`` attribute contains human-readable descriptions of the
    information that must be supplied before compilation can proceed.
    """
    def __init__(self, prompts: List[str]) -> None:
        self.prompts = prompts
        super().__init__(f"Missing info: {', '.join(prompts)}")

class CompilationFailedError(CompilerError):
    """Raised when compilation fails for a reason other than missing info."""
    pass

class AuthorityDeniedError(CompilerError):
    """Raised when the compiler lacks the required authority to compile."""
    pass

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class GoalInput:
    """Structured input describing a human goal.

    Fields:
        description: A human-readable description of the goal.
        owner: The principal responsible for the goal.
        priority: Priority level (low, normal, high, critical). Default ``normal``.
        required_capabilities: List of capability names needed to achieve the goal.
        budget_limit: Optional total budget limit in credits.
        risk_tolerance: Optional maximum acceptable risk score (0.0-1.0).
        constraints: List of constraint specifications (each a dict with type, config, desc).
        success_criteria: Optional description of what constitutes success.
        approval_policy: Optional dict specifying approval requirements.
        metadata: Arbitrary additional data.
    """
    description: str
    owner: str
    priority: str = "normal"
    required_capabilities: List[str] = field(default_factory=list)
    budget_limit: Optional[float] = None
    risk_tolerance: Optional[float] = None
    constraints: List[Dict[str, Any]] = field(default_factory=list)
    success_criteria: str = ""
    approval_policy: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> Tuple[bool, List[str]]:
        """Validate the goal input and return (valid, errors)."""
        errors = []
        if not self.description.strip():
            errors.append("description is required")
        if not self.owner.strip():
            errors.append("owner is required")
        if self.priority not in VALID_PRIORITIES:
            errors.append(
                f"Invalid priority '{self.priority}'. "
                f"Must be one of {sorted(VALID_PRIORITIES)}"
            )
        if self.budget_limit is not None and self.budget_limit < 0:
            errors.append("budget_limit must be non-negative")
        if self.risk_tolerance is not None and not (0.0 <= self.risk_tolerance <= 1.0):
            errors.append("risk_tolerance must be between 0.0 and 1.0")
        return len(errors) == 0, errors

@dataclass
class ProofRequirement:
    """A proof that must be satisfied as part of the goal's execution."""
    claim: str
    verifier: str = ""
    required_evidence: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim": self.claim,
            "verifier": self.verifier,
            "required_evidence": self.required_evidence,
            "details": self.details,
        }

@dataclass
class CompilationResult:
    """Result of compiling a goal into command objects."""
    goal_command: GoalCommand
    constraints: List[ConstraintCommand] = field(default_factory=list)
    budget_command: Optional[BudgetCommand] = None
    approval_command: Optional[ApprovalCommand] = None
    stop_condition: Optional[StopCommand] = None
    additional_commands: List[CommandObject] = field(default_factory=list)
    prompts: List[str] = field(default_factory=list)          # missing-info prompts
    proof_requirements: List[ProofRequirement] = field(default_factory=list)
    risk_estimate: Optional[RiskEstimate] = None
    cost_estimate: Optional[CostEstimate] = None
    state: str = "compiled"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "goal_command": self.goal_command.to_dict(),
            "constraints": [c.to_dict() for c in self.constraints],
            "budget_command": self.budget_command.to_dict() if self.budget_command else None,
            "approval_command": self.approval_command.to_dict() if self.approval_command else None,
            "stop_condition": self.stop_condition.to_dict() if self.stop_condition else None,
            "additional_commands": [c.to_dict() for c in self.additional_commands],
            "prompts": self.prompts,
            "proof_requirements": [p.to_dict() for p in self.proof_requirements],
            "risk_estimate": {
                "overall_risk": self.risk_estimate.overall_risk,
                "reversibility": self.risk_estimate.reversibility,
                "external_side_effects": self.risk_estimate.external_side_effects,
                "money_at_risk": self.risk_estimate.money_at_risk,
                "sensitive_data": self.risk_estimate.sensitive_data,
            } if self.risk_estimate else None,
            "cost_estimate": {
                "total_cost": self.cost_estimate.total_cost,
                "currency": self.cost_estimate.currency,
            } if self.cost_estimate else None,
            "state": self.state,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CompilationResult:
        """Deserialize from a dict."""
        goal_cmd = GoalCommand.from_dict(data["goal_command"])
        constraints = [
            ConstraintCommand.from_dict(c) for c in data.get("constraints", [])
        ]
        budget_cmd = (
            BudgetCommand.from_dict(data["budget_command"])
            if data.get("budget_command")
            else None
        )
        approval_cmd = (
            ApprovalCommand.from_dict(data["approval_command"])
            if data.get("approval_command")
            else None
        )
        stop_cmd = (
            StopCommand.from_dict(data["stop_condition"])
            if data.get("stop_condition")
            else None
        )
        additional = [
            CommandObject.from_dict(c) for c in data.get("additional_commands", [])
        ]
        risk = data.get("risk_estimate")
        if risk:
            risk_est = RiskEstimate(
                reversibility=risk.get("reversibility", 0.0),
                external_side_effects=risk.get("external_side_effects", 0.0),
                money_at_risk=risk.get("money_at_risk", 0.0),
                sensitive_data=risk.get("sensitive_data", 0.0),
                overall_risk=risk.get("overall_risk", "low"),
            )
        else:
            risk_est = None
        cost = data.get("cost_estimate")
        if cost:
            cost_est = CostEstimate(
                total_cost=cost.get("total_cost", 0.0),
                currency=cost.get("currency", "credits"),
            )
        else:
            cost_est = None
        proof_reqs = [
            ProofRequirement(
                claim=p["claim"],
                verifier=p.get("verifier", ""),
                required_evidence=p.get("required_evidence", []),
                details=p.get("details", {}),
            )
            for p in data.get("proof_requirements", [])
        ]
        return cls(
            goal_command=goal_cmd,
            constraints=constraints,
            budget_command=budget_cmd,
            approval_command=approval_cmd,
            stop_condition=stop_cmd,
            additional_commands=additional,
            prompts=data.get("prompts", []),
            proof_requirements=proof_reqs,
            risk_estimate=risk_est,
            cost_estimate=cost_est,
            state=data.get("state", "compiled"),
        )

@dataclass
class CompilerEvent:
    """An event in the compiler's state machine."""
    event_id: str = ""
    from_state: str = ""
    to_state: str = ""
    timestamp: str = ""
    details: str = ""

    def __post_init__(self):
        if not self.event_id:
            self.event_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

# ---------------------------------------------------------------------------
# Compiler
# ---------------------------------------------------------------------------

class GoalToCommandCompiler:
    """Compiles human goal descriptions into command objects.

    The compiler models its own lifecycle as a finite state machine.
    Every state transition is recorded as a :class:`CompilerEvent` so
    that later waves can inspect, replay, or verify the compilation
    process.

    Where authority, money, side effects, memory, or cross-peer
    communication appear, explicit policy/capability/proof inputs are
    required.  This is enforced via an optional :class:`CapabilityWallet`
    and an ``authority_check`` flag on :meth:`compile`.
    """

    def __init__(
        self,
        wallet: Optional[CapabilityWallet] = None,
    ) -> None:
        self._wallet = wallet
        self._state: str = "idle"
        self._events: List[CompilerEvent] = []
        self._record_event("idle", "Initialized")

    def _record_event(self, to_state: str, details: str = "") -> None:
        event = CompilerEvent(
            from_state=self._state,
            to_state=to_state,
            details=details,
        )
        self._events.append(event)
        self._state = to_state

    @property
    def state(self) -> str:
        return self._state

    @property
    def events(self) -> List[CompilerEvent]:
        return list(self._events)

    def compile(
        self,
        goal_input: GoalInput,
        *,
        grant_id: Optional[str] = None,
        authority_check: bool = False,
    ) -> CompilationResult:
        """Compile a ``GoalInput`` into a set of command objects.

        Parameters
        ----------
        goal_input:
            The structured goal to compile.
        grant_id:
            If provided, used together with the compiler's wallet for
            the authority check when *authority_check* is ``True``.
        authority_check:
            When ``True`` the compiler must hold an active capability
            grant that covers the ``compile`` action.  If the check
            fails an :class:`AuthorityDeniedError` is raised.

        Returns
        -------
        CompilationResult
            A result containing the generated command objects,
            any missing-information prompts, risk/cost estimates,
            and proof requirements.

        Raises
        ------
        AuthorityDeniedError
            If *authority_check* is required and fails.
        """
        self._record_event("analyzing", "Starting compilation")

        # Validate input
        valid, errors = goal_input.validate()
        if not valid:
            self._record_event("awaiting_info", f"Validation errors: {errors}")
            return CompilationResult(
                goal_command=GoalCommand(
                    description="placeholder",
                    goal_id=str(uuid.uuid4()),
                ),
                prompts=errors,
                state="awaiting_info",
            )

        # Authority check if required
        if authority_check:
            if self._wallet is None:
                raise AuthorityDeniedError("No wallet provided for authority check")
            if grant_id is None:
                raise AuthorityDeniedError("grant_id is required for authority check")
            try:
                grant = self._wallet.require(grant_id)
                if grant.status != "active":
                    raise AuthorityDeniedError(f"Grant {grant_id} is not active")
            except (KeyError, ValueError) as e:
                raise AuthorityDeniedError(f"Authority check failed: {e}") from e

        # Generate primary goal command
        goal_cmd = GoalCommand(
            goal_id=str(uuid.uuid4()),
            description=goal_input.description,
            priority=goal_input.priority,
            success_criteria=goal_input.success_criteria,
            status="pending",
            metadata={
                "owner": goal_input.owner,
                "required_capabilities": goal_input.required_capabilities,
                **goal_input.metadata,
            },
        )

        # Constraint commands from provided specs
        constraint_cmds = []
        for spec in goal_input.constraints:
            ctype = spec.get("type", "custom")
            config = spec.get("config", {})
            desc = spec.get("description", "")
            cmd = ConstraintCommand(
                constraint_type=ctype,
                config=config,
                description=desc,
                status="active",
            )
            constraint_cmds.append(cmd)

        # Budget allocation
        budget_cmd = None
        if goal_input.budget_limit is not None:
            budget_cmd = BudgetCommand(
                intent_id=goal_cmd.goal_id,
                amount=goal_input.budget_limit,
                currency="credits",
                allocation_type="subcontract",
                status="pending",
            )

        # Approval command if policy present
        approval_cmd = None
        if goal_input.approval_policy:
            approval_cmd = ApprovalCommand(
                target_command_id=goal_cmd.command_id,
                decision="pending",
                reason="Approval required per policy",
            )

        # Stop condition for risk tolerance
        stop_cmd = None
        if goal_input.risk_tolerance is not None:
            stop_cmd = StopCommand(
                stop_type="risk_threshold",
                threshold=goal_input.risk_tolerance,
                description="Stop if risk exceeds tolerance",
                status="active",
            )

        # Risk estimate (simplified)
        risk = CostModel.estimate_risk(
            reversibility=0.2,
            external_side_effects=0.3,
            money_at_risk=0.1 if goal_input.budget_limit else 0.0,
            sensitive_data=(
                0.1
                if any("data" in cap.lower() for cap in goal_input.required_capabilities)
                else 0.0
            ),
        )

        # Cost estimate (no concrete plan yet)
        cost = CostEstimate(total_cost=0.0, currency="credits")

        # Generate proof requirements based on goal attributes
        proof_reqs: List[ProofRequirement] = []
        if goal_input.budget_limit is not None:
            proof_reqs.append(ProofRequirement(
                claim="Budget capacity confirmed",
                verifier="budget_planner",
                required_evidence=["budget_allocation"],
                details={"budget_limit": goal_input.budget_limit},
            ))
        if goal_input.risk_tolerance is not None:
            proof_reqs.append(ProofRequirement(
                claim="Risk assessment completed and within tolerance",
                verifier="risk_engine",
                required_evidence=["risk_profile"],
                details={"threshold": goal_input.risk_tolerance},
            ))

        self._record_event("compiled", "Compilation successful")
        return CompilationResult(
            goal_command=goal_cmd,
            constraints=constraint_cmds,
            budget_command=budget_cmd,
            approval_command=approval_cmd,
            stop_condition=stop_cmd,
            additional_commands=[],
            prompts=[],
            proof_requirements=proof_reqs,
            risk_estimate=risk,
            cost_estimate=cost,
            state="compiled",
        )
