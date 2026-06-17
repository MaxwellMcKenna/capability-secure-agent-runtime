"""
Policy-safe candidate synthesis: quarantine proposed instrument or policy changes
behind governance, verifier, and constraint checks before they receive production
authority.

Part of the Governed Self-Improvement M2 wave (DS-374).

Every candidate goes through a mandatory pipeline:
  1. Governance check (via SelfImprovementGovernance)
  2. Verifier check (via VerifierMesh, optional)
  3. Constraint check (via ConstraintContext, optional)
  4. Quarantine — candidate is stored but carries NO production authority

Promotion out of quarantine requires a separate, explicitly-governed action.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from .constraint_field import ConstraintContext, ConstraintDecision
from .causal_ledger import CausalLedger
from .object_ref import is_object_ref, make_object_ref
from .self_improvement_governance import (
    ChangeType,
    GovernanceDecision,
    SelfImprovementGovernance,
)
from .verifier_mesh import VerifierMesh, VerifierRun


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CandidateSynthesisError(Exception):
    """Base exception for candidate synthesis errors."""


class GovernanceDeniedError(CandidateSynthesisError):
    """Raised when governance denies a candidate."""

    def __init__(self, candidate_id: str, reason: str) -> None:
        self.candidate_id = candidate_id
        self.reason = reason
        super().__init__(f"Candidate '{candidate_id}' denied by governance: {reason}")


class VerifierCheckFailedError(CandidateSynthesisError):
    """Raised when verifier evidence does not pass."""

    def __init__(self, candidate_id: str, verifier_id: str, reason: str) -> None:
        self.candidate_id = candidate_id
        self.verifier_id = verifier_id
        self.reason = reason
        super().__init__(
            f"Candidate '{candidate_id}' failed verifier '{verifier_id}': {reason}"
        )


class PolicyCheckFailedError(CandidateSynthesisError):
    """Raised when a policy/constraint check fails."""

    def __init__(self, candidate_id: str, failed_checks: list[str]) -> None:
        self.candidate_id = candidate_id
        self.failed_checks = failed_checks
        super().__init__(
            f"Candidate '{candidate_id}' failed policy checks: "
            f"{', '.join(failed_checks)}"
        )


class InvalidCandidateStateError(CandidateSynthesisError):
    """Raised for invalid state transitions."""


class AuthorityRequiredError(CandidateSynthesisError):
    """Raised when required authority inputs are missing."""


# ---------------------------------------------------------------------------
# Candidate state machine
# ---------------------------------------------------------------------------


class CandidateSynthesisState(str, Enum):
    """Explicit lifecycle states for a policy-safe candidate."""

    DRAFT = "draft"
    GOVERNANCE_CHECK = "governance_check"
    VERIFIER_CHECK = "verifier_check"
    CONSTRAINT_CHECK = "constraint_check"
    APPROVED = "approved"
    REJECTED = "rejected"
    QUARANTINED = "quarantined"
    PROMOTED = "promoted"
    FAILED = "failed"


_VALID_SYNTHESIS_TRANSITIONS: dict[
    CandidateSynthesisState, set[CandidateSynthesisState]
] = {
    CandidateSynthesisState.DRAFT: {
        CandidateSynthesisState.GOVERNANCE_CHECK,
        CandidateSynthesisState.REJECTED,
        CandidateSynthesisState.FAILED,
    },
    CandidateSynthesisState.GOVERNANCE_CHECK: {
        CandidateSynthesisState.VERIFIER_CHECK,
        CandidateSynthesisState.REJECTED,
        CandidateSynthesisState.FAILED,
    },
    CandidateSynthesisState.VERIFIER_CHECK: {
        CandidateSynthesisState.CONSTRAINT_CHECK,
        CandidateSynthesisState.REJECTED,
        CandidateSynthesisState.FAILED,
    },
    CandidateSynthesisState.CONSTRAINT_CHECK: {
        CandidateSynthesisState.APPROVED,
        CandidateSynthesisState.REJECTED,
        CandidateSynthesisState.FAILED,
    },
    CandidateSynthesisState.APPROVED: {
        CandidateSynthesisState.QUARANTINED,
    },
    CandidateSynthesisState.REJECTED: set(),
    CandidateSynthesisState.QUARANTINED: {
        CandidateSynthesisState.PROMOTED,
        CandidateSynthesisState.REJECTED,
    },
    CandidateSynthesisState.PROMOTED: set(),
    CandidateSynthesisState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Change category
# ---------------------------------------------------------------------------


class CandidateChangeCategory(str, Enum):
    """Categories of changes that can be quarantined."""

    INSTRUMENT = "instrument"
    POLICY = "policy"
    MEMORY = "memory"
    ROUTE = "route"
    CONSTRAINT = "constraint"


# ---------------------------------------------------------------------------
# Candidate payload
# ---------------------------------------------------------------------------


@dataclass
class CandidatePayload:
    """The proposed change content for a candidate."""

    change_category: str  # one of CandidateChangeCategory values
    change_type: str  # specific change type within the category
    name: str
    description: str
    manifest: Optional[Dict[str, Any]] = None  # for instrument candidates
    policy_definition: Optional[Dict[str, Any]] = None  # for policy candidates
    target_id: str = ""
    proposed_changes: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("CandidatePayload.name is required")
        if not self.description:
            raise ValueError("CandidatePayload.description is required")
        valid_categories = {c.value for c in CandidateChangeCategory}
        if self.change_category not in valid_categories:
            raise ValueError(
                f"Invalid change_category '{self.change_category}'. "
                f"Must be one of {sorted(valid_categories)}"
            )


# ---------------------------------------------------------------------------
# Authorization inputs
# ---------------------------------------------------------------------------


@dataclass
class SynthesisAuthorization:
    """Explicit authority/proof/capability inputs for candidate synthesis.

    Required where authority, money, side effects, memory, or cross-peer
    communication appear.
    """

    authority_ref: str
    proof_ref: str = ""
    capability_ref: str = ""
    verifier_attestation_ref: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.authority_ref:
            raise ValueError("authority_ref is required")
        if self.proof_ref and not is_object_ref(self.proof_ref):
            raise ValueError(
                f"proof_ref is not a valid ai:// reference: {self.proof_ref!r}"
            )
        if self.capability_ref and not is_object_ref(self.capability_ref):
            raise ValueError(
                f"capability_ref is not a valid ai:// reference: "
                f"{self.capability_ref!r}"
            )
        if self.verifier_attestation_ref and not is_object_ref(
            self.verifier_attestation_ref
        ):
            raise ValueError(
                f"verifier_attestation_ref is not a valid ai:// reference: "
                f"{self.verifier_attestation_ref!r}"
            )


# ---------------------------------------------------------------------------
# Candidate
# ---------------------------------------------------------------------------


@dataclass
class PolicySafeCandidate:
    """A proposed instrument or policy change quarantined behind governance checks.

    The candidate carries no production authority until explicitly promoted
    through the governance pipeline.
    """

    candidate_id: str
    payload: CandidatePayload
    state: CandidateSynthesisState = CandidateSynthesisState.DRAFT
    governance_decision: Optional[GovernanceDecision] = None
    verifier_runs: List[VerifierRun] = field(default_factory=list)
    constraint_decisions: List[ConstraintDecision] = field(default_factory=list)
    authorization: Optional[SynthesisAuthorization] = None
    created_at: str = ""
    updated_at: str = ""
    quarantined_at: Optional[str] = None
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidate_id:
            self.candidate_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def transition_to(self, new_state: CandidateSynthesisState) -> None:
        """Validate and execute a state transition."""
        allowed = _VALID_SYNTHESIS_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidCandidateStateError(
                f"Cannot transition candidate '{self.candidate_id}' "
                f"from '{self.state.value}' to '{new_state.value}'"
            )
        self.state = new_state
        self.updated_at = _now_iso()
        if new_state == CandidateSynthesisState.QUARANTINED:
            self.quarantined_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "candidate_id": self.candidate_id,
            "payload": {
                "change_category": self.payload.change_category,
                "change_type": self.payload.change_type,
                "name": self.payload.name,
                "description": self.payload.description,
                "manifest": self.payload.manifest,
                "policy_definition": self.payload.policy_definition,
                "target_id": self.payload.target_id,
                "proposed_changes": self.payload.proposed_changes,
                "metadata": self.payload.metadata,
            },
            "state": self.state.value,
            "governance_decision": (
                {
                    "decision_id": self.governance_decision.decision_id,
                    "proposal_id": self.governance_decision.proposal_id,
                    "change_type": self.governance_decision.change_type,
                    "allowed": self.governance_decision.allowed,
                    "reason": self.governance_decision.reason,
                    "approval_requirement": (
                        self.governance_decision.approval_requirement
                    ),
                    "requires_human_approval": (
                        self.governance_decision.requires_human_approval
                    ),
                    "evaluated_by": self.governance_decision.evaluated_by,
                    "created_at": self.governance_decision.created_at,
                    "metadata": self.governance_decision.metadata,
                }
                if self.governance_decision
                else None
            ),
            "verifier_runs": [
                {
                    "run_id": r.run_id,
                    "verifier_id": r.verifier_id,
                    "passed": r.passed,
                    "stdout": r.stdout,
                    "stderr": r.stderr,
                    "returncode": r.returncode,
                    "duration": getattr(r, "duration", 0.0),
                    "started_at": getattr(r, "started_at", ""),
                    "finished_at": getattr(r, "finished_at", ""),
                }
                for r in self.verifier_runs
            ],
            "constraint_decisions": [
                {
                    "rule_id": d.rule_id,
                    "rule_type": d.rule_type,
                    "allowed": d.allowed,
                    "reason": d.reason,
                    "details": d.details,
                }
                for d in self.constraint_decisions
            ],
            "authorization": (
                {
                    "authority_ref": self.authorization.authority_ref,
                    "proof_ref": self.authorization.proof_ref,
                    "capability_ref": self.authorization.capability_ref,
                    "verifier_attestation_ref": (
                        self.authorization.verifier_attestation_ref
                    ),
                    "metadata": self.authorization.metadata,
                }
                if self.authorization
                else None
            ),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "quarantined_at": self.quarantined_at,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicySafeCandidate:
        """Deserialize from a dict."""
        payload_data = data.get("payload", {})
        payload = CandidatePayload(
            change_category=payload_data.get("change_category", ""),
            change_type=payload_data.get("change_type", ""),
            name=payload_data.get("name", ""),
            description=payload_data.get("description", ""),
            manifest=payload_data.get("manifest"),
            policy_definition=payload_data.get("policy_definition"),
            target_id=payload_data.get("target_id", ""),
            proposed_changes=payload_data.get("proposed_changes", {}),
            metadata=payload_data.get("metadata", {}),
        )

        gov_data = data.get("governance_decision")
        governance_decision = None
        if gov_data:
            governance_decision = GovernanceDecision(
                decision_id=gov_data.get("decision_id", ""),
                proposal_id=gov_data.get("proposal_id", ""),
                change_type=gov_data.get("change_type", ""),
                allowed=gov_data.get("allowed", False),
                reason=gov_data.get("reason", ""),
                approval_requirement=gov_data.get("approval_requirement", ""),
                requires_human_approval=gov_data.get(
                    "requires_human_approval", False
                ),
                evaluated_by=gov_data.get("evaluated_by", "governance_engine"),
                created_at=gov_data.get("created_at", ""),
                metadata=gov_data.get("metadata", {}),
            )

        verifier_runs = [
            VerifierRun(
                run_id=r.get("run_id", ""),
                verifier_id=r.get("verifier_id", ""),
                passed=r.get("passed", False),
                stdout=r.get("stdout", ""),
                stderr=r.get("stderr", ""),
                returncode=r.get("returncode", -1),
                duration=r.get("duration", 0.0),
                started_at=r.get("started_at", ""),
                finished_at=r.get("finished_at", ""),
            )
            for r in data.get("verifier_runs", [])
        ]

        constraint_decisions = [
            ConstraintDecision(
                rule_id=d.get("rule_id", ""),
                rule_type=d.get("rule_type", ""),
                allowed=d.get("allowed", False),
                reason=d.get("reason", ""),
                details=d.get("details", {}),
            )
            for d in data.get("constraint_decisions", [])
        ]

        auth_data = data.get("authorization")
        authorization = None
        if auth_data:
            authorization = SynthesisAuthorization(
                authority_ref=auth_data.get("authority_ref", ""),
                proof_ref=auth_data.get("proof_ref", ""),
                capability_ref=auth_data.get("capability_ref", ""),
                verifier_attestation_ref=auth_data.get(
                    "verifier_attestation_ref", ""
                ),
                metadata=auth_data.get("metadata", {}),
            )

        return cls(
            candidate_id=data.get("candidate_id", ""),
            payload=payload,
            state=CandidateSynthesisState(data.get("state", "draft")),
            governance_decision=governance_decision,
            verifier_runs=verifier_runs,
            constraint_decisions=constraint_decisions,
            authorization=authorization,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            quarantined_at=data.get("quarantined_at"),
            error_message=data.get("error_message", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Synthesizer
# ---------------------------------------------------------------------------


class PolicySafeCandidateSynthesizer:
    """
    Synthesizes quarantined candidates for instrument or policy changes.

    Every candidate goes through a mandatory pipeline:
      1. Governance check (via SelfImprovementGovernance)
      2. Verifier check (via VerifierMesh, optional)
      3. Constraint check (via ConstraintContext, optional)
      4. Quarantine — candidate is stored but carries NO production authority

    Promotion out of quarantine requires a separate, explicitly-governed action.
    """

    def __init__(
        self,
        governance: SelfImprovementGovernance,
        verifier_mesh: Optional[VerifierMesh] = None,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._governance = governance
        self._verifier_mesh = verifier_mesh
        self._ledger = ledger
        self._candidates: Dict[str, PolicySafeCandidate] = {}

    # ------------------------------------------------------------------
    # Synthesis pipeline
    # ------------------------------------------------------------------

    def synthesize(
        self,
        payload: CandidatePayload,
        authorization: SynthesisAuthorization,
        verifier_ids: Optional[List[str]] = None,
        constraint_context: Optional[ConstraintContext] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PolicySafeCandidate:
        """
        Synthesize a new policy-safe candidate through the governance pipeline.

        Steps:
          1. Create candidate in DRAFT
          2. Run governance check
          3. Run verifier checks (if verifier_ids provided)
          4. Run constraint checks (if constraint_context provided)
          5. Move to APPROVED and then QUARANTINED

        Args:
            payload: The proposed change.
            authorization: Explicit authority/proof inputs.
            verifier_ids: Optional list of verifier IDs to run.
            constraint_context: Optional constraint context for policy checks.
            metadata: Optional metadata.

        Returns:
            A PolicySafeCandidate in QUARANTINED state if all checks pass.

        Raises:
            GovernanceDeniedError: If governance denies the change.
            VerifierCheckFailedError: If a verifier fails.
            PolicyCheckFailedError: If constraint checks fail.
            AuthorityRequiredError: If required authorization is missing.
        """
        candidate = PolicySafeCandidate(
            candidate_id=_generate_id(),
            payload=payload,
            state=CandidateSynthesisState.DRAFT,
            authorization=authorization,
            metadata=metadata or {},
        )
        self._candidates[candidate.candidate_id] = candidate

        try:
            # Step 1: Governance check
            self._run_governance_check(candidate)

            # Step 2: Verifier checks (optional)
            if verifier_ids:
                self._run_verifier_checks(candidate, verifier_ids)

            # Step 3: Constraint checks (optional)
            if constraint_context is not None:
                self._run_constraint_checks(candidate, constraint_context)

            # Step 4: Approve and quarantine
            candidate.transition_to(CandidateSynthesisState.APPROVED)
            candidate.transition_to(CandidateSynthesisState.QUARANTINED)

            self._log_event(candidate, "candidate_quarantined", passed=True)
            return candidate

        except (
            GovernanceDeniedError,
            VerifierCheckFailedError,
            PolicyCheckFailedError,
        ) as e:
            candidate.error_message = str(e)
            candidate.transition_to(CandidateSynthesisState.REJECTED)
            self._log_event(candidate, "candidate_rejected", passed=False)
            raise

        except Exception as e:
            candidate.error_message = str(e)
            if candidate.state not in (
                CandidateSynthesisState.REJECTED,
                CandidateSynthesisState.PROMOTED,
                CandidateSynthesisState.QUARANTINED,
            ):
                candidate.transition_to(CandidateSynthesisState.FAILED)
            self._log_event(candidate, "candidate_failed", passed=False)
            raise CandidateSynthesisError(f"Synthesis failed: {e}") from e

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def _run_governance_check(self, candidate: PolicySafeCandidate) -> None:
        """Evaluate the candidate against self-improvement governance."""
        candidate.transition_to(CandidateSynthesisState.GOVERNANCE_CHECK)

        change_type = self._map_to_governance_change_type(candidate.payload)

        if (
            candidate.authorization is None
            or not candidate.authorization.authority_ref
        ):
            raise AuthorityRequiredError(
                "authority_ref is required for governance check"
            )

        decision = self._governance.evaluate_change(
            change_type=change_type,
            description=candidate.payload.description,
            proposed_by=candidate.authorization.authority_ref,
            authority_ref=candidate.authorization.authority_ref,
            payload={
                "candidate_id": candidate.candidate_id,
                "name": candidate.payload.name,
                "change_category": candidate.payload.change_category,
                "proposed_changes": candidate.payload.proposed_changes,
            },
            metadata=candidate.metadata,
        )

        candidate.governance_decision = decision

        if not decision.allowed:
            raise GovernanceDeniedError(candidate.candidate_id, decision.reason)

    def _run_verifier_checks(
        self,
        candidate: PolicySafeCandidate,
        verifier_ids: List[str],
    ) -> None:
        """Run verifier checks on the candidate."""
        candidate.transition_to(CandidateSynthesisState.VERIFIER_CHECK)

        if self._verifier_mesh is None:
            raise CandidateSynthesisError(
                "Cannot run verifier checks: no VerifierMesh configured"
            )

        for verifier_id in verifier_ids:
            try:
                run = self._verifier_mesh.run(verifier_id)
                candidate.verifier_runs.append(run)
                if not run.passed:
                    raise VerifierCheckFailedError(
                        candidate.candidate_id,
                        verifier_id,
                        run.stderr or "Verifier did not pass",
                    )
            except VerifierCheckFailedError:
                raise
            except Exception as e:
                run = VerifierRun(
                    verifier_id=verifier_id,
                    passed=False,
                    stderr=str(e),
                )
                candidate.verifier_runs.append(run)
                raise VerifierCheckFailedError(
                    candidate.candidate_id, verifier_id, str(e)
                ) from e

    def _run_constraint_checks(
        self,
        candidate: PolicySafeCandidate,
        context: ConstraintContext,
    ) -> None:
        """Run constraint policy checks on the candidate."""
        candidate.transition_to(CandidateSynthesisState.CONSTRAINT_CHECK)

        decisions: List[ConstraintDecision] = []

        # Cost check
        if context.cost > 0:
            max_cost = context.metadata.get("max_cost", context.cost)
            allowed = context.cost <= max_cost
            decisions.append(
                ConstraintDecision(
                    rule_id="synthesis_cost",
                    rule_type="max_cost",
                    allowed=allowed,
                    reason=(
                        f"Cost {context.cost} <= max_cost {max_cost}"
                        if allowed
                        else f"Cost {context.cost} > max_cost {max_cost}"
                    ),
                    details={"cost": context.cost, "max_cost": max_cost},
                )
            )

        # Risk check
        if context.risk_score > 0:
            max_risk = context.metadata.get("max_risk", 1.0)
            allowed = context.risk_score <= max_risk
            decisions.append(
                ConstraintDecision(
                    rule_id="synthesis_risk",
                    rule_type="deny_risk_above",
                    allowed=allowed,
                    reason=(
                        f"Risk {context.risk_score} <= max_risk {max_risk}"
                        if allowed
                        else f"Risk {context.risk_score} > max_risk {max_risk}"
                    ),
                    details={
                        "risk_score": context.risk_score,
                        "max_risk": max_risk,
                    },
                )
            )

        # Capability check
        if context.capabilities:
            required = set(
                context.metadata.get("required_capabilities", [])
            )
            if required:
                missing = required - context.capabilities
                decisions.append(
                    ConstraintDecision(
                        rule_id="synthesis_capability",
                        rule_type="require_capability",
                        allowed=len(missing) == 0,
                        reason=(
                            "All required capabilities present"
                            if not missing
                            else f"Missing capabilities: {sorted(missing)}"
                        ),
                        details={
                            "required": sorted(required),
                            "present": sorted(context.capabilities),
                            "missing": sorted(missing),
                        },
                    )
                )

        candidate.constraint_decisions = decisions

        # Fail if any constraint failed
        failed = [d for d in decisions if not d.allowed]
        if failed:
            raise PolicyCheckFailedError(
                candidate.candidate_id,
                [f"{d.rule_type}: {d.reason}" for d in failed],
            )

    # ------------------------------------------------------------------
    # Promotion from quarantine
    # ------------------------------------------------------------------

    def promote(
        self,
        candidate_id: str,
        authorization: SynthesisAuthorization,
    ) -> PolicySafeCandidate:
        """
        Promote a quarantined candidate to production.

        This is a separate, governed action. The candidate must be in
        QUARANTINED state and the promotion requires fresh authorization.

        Args:
            candidate_id: The candidate to promote.
            authorization: Fresh authorization for promotion.

        Returns:
            The promoted candidate.

        Raises:
            InvalidCandidateStateError: If candidate is not in QUARANTINED.
            GovernanceDeniedError: If governance denies the promotion.
            AuthorityRequiredError: If authorization is insufficient.
        """
        candidate = self.get(candidate_id)

        if candidate.state != CandidateSynthesisState.QUARANTINED:
            raise InvalidCandidateStateError(
                f"Candidate '{candidate_id}' is in state "
                f"'{candidate.state.value}', not 'quarantined'. Cannot promote."
            )

        if not authorization or not authorization.authority_ref:
            raise AuthorityRequiredError(
                "authorization is required for promotion"
            )

        change_type = self._map_to_governance_change_type(candidate.payload)
        decision = self._governance.evaluate_change(
            change_type=change_type,
            description=(
                f"Promoting quarantined candidate: "
                f"{candidate.payload.description}"
            ),
            proposed_by=authorization.authority_ref,
            authority_ref=authorization.authority_ref,
            payload={
                "candidate_id": candidate.candidate_id,
                "quarantined_at": candidate.quarantined_at,
            },
            metadata=candidate.metadata,
        )

        if not decision.allowed:
            raise GovernanceDeniedError(candidate_id, decision.reason)

        candidate.governance_decision = decision
        candidate.authorization = authorization
        candidate.transition_to(CandidateSynthesisState.PROMOTED)

        self._log_event(candidate, "candidate_promoted", passed=True)
        return candidate

    # ------------------------------------------------------------------
    # Candidate management
    # ------------------------------------------------------------------

    def get(self, candidate_id: str) -> PolicySafeCandidate:
        """Retrieve a candidate by ID.  Raises KeyError if not found."""
        if candidate_id not in self._candidates:
            raise KeyError(f"Candidate '{candidate_id}' not found")
        return self._candidates[candidate_id]

    def list_all(self) -> List[PolicySafeCandidate]:
        """List all candidates."""
        return list(self._candidates.values())

    def list_by_state(
        self, state: CandidateSynthesisState
    ) -> List[PolicySafeCandidate]:
        """List candidates in a given state."""
        return [c for c in self._candidates.values() if c.state == state]

    def list_quarantined(self) -> List[PolicySafeCandidate]:
        """List all quarantined candidates."""
        return self.list_by_state(CandidateSynthesisState.QUARANTINED)

    def reject(
        self, candidate_id: str, reason: str = ""
    ) -> PolicySafeCandidate:
        """Reject a candidate."""
        candidate = self.get(candidate_id)
        if candidate.state in (
            CandidateSynthesisState.REJECTED,
            CandidateSynthesisState.PROMOTED,
            CandidateSynthesisState.FAILED,
        ):
            raise InvalidCandidateStateError(
                f"Candidate '{candidate_id}' is already in terminal state "
                f"'{candidate.state.value}'"
            )
        candidate.error_message = reason
        candidate.transition_to(CandidateSynthesisState.REJECTED)
        self._log_event(candidate, "candidate_rejected", passed=False)
        return candidate

    def count_by_state(self, state: CandidateSynthesisState) -> int:
        """Count candidates in a given state."""
        return len(self.list_by_state(state))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _map_to_governance_change_type(
        self, payload: CandidatePayload
    ) -> str:
        """Map candidate change category to governance ChangeType."""
        category = payload.change_category
        if category == CandidateChangeCategory.INSTRUMENT.value:
            return ChangeType.INSTRUMENT_PROMOTION.value
        elif category == CandidateChangeCategory.POLICY.value:
            return ChangeType.POLICY_CHANGE.value
        elif category == CandidateChangeCategory.MEMORY.value:
            return ChangeType.MEMORY_WRITE.value
        elif category == CandidateChangeCategory.ROUTE.value:
            return ChangeType.SANDBOX_PROPOSAL.value
        elif category == CandidateChangeCategory.CONSTRAINT.value:
            return ChangeType.POLICY_CHANGE.value
        # Default: safest fallback
        return ChangeType.SANDBOX_PROPOSAL.value

    def _log_event(
        self,
        candidate: PolicySafeCandidate,
        event_type: str,
        passed: Optional[bool] = None,
    ) -> None:
        """Log a candidate lifecycle event to the causal ledger."""
        if self._ledger is None:
            return

        try:
            object_ref = make_object_ref(
                "constraint", candidate.candidate_id
            )
            authority_ref = (
                candidate.authorization.authority_ref
                if candidate.authorization
                else ""
            )
            self._ledger.append(
                event_type=f"candidate_synthesis.{event_type}",
                actor_id="policy_safe_candidate_synthesizer",
                intent_id=candidate.metadata.get("intent_id", ""),
                object_ref=object_ref,
                authority_ref=authority_ref,
                evidence={
                    "candidate_id": candidate.candidate_id,
                    "change_category": candidate.payload.change_category,
                    "change_type": candidate.payload.change_type,
                    "state": candidate.state.value,
                },
                passed=passed,
                metadata={"candidate_name": candidate.payload.name},
            )
        except Exception:
            # Best-effort logging; don't fail synthesis
            pass

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def candidate_to_dict(candidate: PolicySafeCandidate) -> Dict[str, Any]:
        """Serialize a candidate to a dict."""
        return candidate.to_dict()

    @staticmethod
    def candidate_from_dict(data: Dict[str, Any]) -> PolicySafeCandidate:
        """Deserialize a candidate from a dict."""
        return PolicySafeCandidate.from_dict(data)


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------


def create_instrument_candidate(
    name: str,
    description: str,
    manifest: Dict[str, Any],
    target_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> CandidatePayload:
    """Create a CandidatePayload for an instrument change."""
    return CandidatePayload(
        change_category=CandidateChangeCategory.INSTRUMENT.value,
        change_type="instrument_promotion",
        name=name,
        description=description,
        manifest=manifest,
        target_id=target_id,
        metadata=metadata or {},
    )


def create_policy_candidate(
    name: str,
    description: str,
    policy_definition: Dict[str, Any],
    target_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> CandidatePayload:
    """Create a CandidatePayload for a policy change."""
    return CandidatePayload(
        change_category=CandidateChangeCategory.POLICY.value,
        change_type="policy_change",
        name=name,
        description=description,
        policy_definition=policy_definition,
        target_id=target_id,
        metadata=metadata or {},
    )


def create_memory_candidate(
    name: str,
    description: str,
    proposed_changes: Dict[str, Any],
    target_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> CandidatePayload:
    """Create a CandidatePayload for a memory change."""
    return CandidatePayload(
        change_category=CandidateChangeCategory.MEMORY.value,
        change_type="memory_write",
        name=name,
        description=description,
        proposed_changes=proposed_changes,
        target_id=target_id,
        metadata=metadata or {},
    )
