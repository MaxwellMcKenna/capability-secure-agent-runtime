"""
Policy editing workflow: command-object-based policy change with proof,
simulation, approval, versioning, and rollback.

Treats every policy edit as an explicit command object that must pass
through a deterministic state machine:
    draft -> simulated -> approved -> applied
           |          |         |
           v          v         v
        rejected   rejected   rejected / rolled_back

All state transitions that touch authority, money, side effects, memory,
or cross‑peer communication require explicit grant, policy, and proof
inputs. The module integrates with CapabilityWallet, CausalLedger,
VerifierMesh, and (optionally) ConsequenceSimulator.
"""

from __future__ import annotations

import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.object_ref import make_object_ref

# Optional dependency
try:
    from agent_environment_lab.ai_native.consequence_simulator import (
        ConsequenceSimulator,
        ConsequenceSimulationResult,
    )
except ImportError:  # pragma: no cover
    ConsequenceSimulator = None  # type: ignore
    ConsequenceSimulationResult = None  # type: ignore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_EDIT_STATUSES = frozenset({
    "draft",
    "simulated",
    "approved",
    "applied",
    "rolled_back",
    "rejected",
})

_VALID_TRANSITIONS: Dict[str, frozenset[str]] = {
    "draft": frozenset({"simulated", "rejected"}),
    "simulated": frozenset({"approved", "rejected"}),
    "approved": frozenset({"applied", "rejected"}),
    "applied": frozenset({"rolled_back", "rejected"}),
    "rolled_back": frozenset(),
    "rejected": frozenset(),
}

# Actions requiring authority
ACTIONS_REQUIRE_AUTHORITY = frozenset({
    "approve",
    "apply",
    "reject",
    "rollback",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PolicyEditWorkflowError(Exception):
    """Base for policy editing workflow errors."""

class InvalidStatusTransitionError(PolicyEditWorkflowError):
    def __init__(self, edit_id: str, from_status: str, to_status: str) -> None:
        self.edit_id = edit_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition edit '{edit_id}' from '{from_status}' to '{to_status}'"
        )

class EditNotFoundError(PolicyEditWorkflowError):
    def __init__(self, edit_id: str) -> None:
        super().__init__(f"Policy edit '{edit_id}' not found")

class AuthorityDeniedError(PolicyEditWorkflowError):
    def __init__(self, reason: str) -> None:
        super().__init__(f"Authority denied: {reason}")

class VerificationFailedError(PolicyEditWorkflowError):
    def __init__(self, failed: List[str]) -> None:
        super().__init__(f"Verification failed: {failed}")

class RollbackNotPossibleError(PolicyEditWorkflowError):
    def __init__(self, edit_id: str) -> None:
        super().__init__(f"No previous version available for rollback of edit '{edit_id}'")

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class PolicyRuleVersion:
    """A single version of a policy rule."""
    rule_id: str
    version: int
    rule_data: Dict[str, Any]
    parent_version: Optional[int] = None
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PolicyEditRequest:
    """A policy editing command object."""
    edit_id: str
    rule_id: str
    new_rule_data: Dict[str, Any]
    reason: str
    required_verifiers: List[str]
    status: str = "draft"
    simulation_result: Optional[Dict[str, Any]] = None
    applied_version: Optional[int] = None
    source_data: Dict[str, Any] = field(default_factory=dict)  # pre-edit state
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edit_id": self.edit_id,
            "rule_id": self.rule_id,
            "new_rule_data": self.new_rule_data,
            "reason": self.reason,
            "required_verifiers": self.required_verifiers,
            "status": self.status,
            "simulation_result": self.simulation_result,
            "applied_version": self.applied_version,
            "source_data": self.source_data,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PolicyEditRequest:
        return cls(
            edit_id=data.get("edit_id", ""),
            rule_id=data.get("rule_id", ""),
            new_rule_data=data.get("new_rule_data", {}),
            reason=data.get("reason", ""),
            required_verifiers=data.get("required_verifiers", []),
            status=data.get("status", "draft"),
            simulation_result=data.get("simulation_result"),
            applied_version=data.get("applied_version"),
            source_data=data.get("source_data", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

# ---------------------------------------------------------------------------
# Policy Rule Store (versioned)
# ---------------------------------------------------------------------------

class PolicyRuleStore:
    """In-memory versioned policy rule store."""

    def __init__(self) -> None:
        self._rules: Dict[str, Dict[str, Any]] = {}
        self._versions: Dict[str, List[PolicyRuleVersion]] = {}

    def get_rule(self, rule_id: str) -> Optional[Dict[str, Any]]:
        return self._rules.get(rule_id)

    def get_versions(self, rule_id: str) -> List[PolicyRuleVersion]:
        return self._versions.get(rule_id, [])

    def current_version(self, rule_id: str) -> int:
        """Return current version number (0 if no versions)."""
        versions = self._versions.get(rule_id, [])
        return versions[-1].version if versions else 0

    def apply_edit(self, request: PolicyEditRequest) -> PolicyRuleVersion:
        """
        Apply an edit: create a new version and update the current rule.

        Returns the newly created version.  The request's ``applied_version``
        is also set by the caller.
        """
        rule_id = request.rule_id
        old_data = deepcopy(self._rules.get(rule_id, {}))
        new_data = deepcopy(request.new_rule_data)
        old_version = self.current_version(rule_id)
        new_version_num = old_version + 1

        version = PolicyRuleVersion(
            rule_id=rule_id,
            version=new_version_num,
            rule_data=old_data,  # stores the *previous* state
            parent_version=None,
            created_at=_now_iso(),
            metadata={"edit_id": request.edit_id, "reason": request.reason},
        )
        if rule_id not in self._versions:
            self._versions[rule_id] = []
        self._versions[rule_id].append(version)

        self._rules[rule_id] = new_data
        request.applied_version = new_version_num
        return version

    def rollback_to_version(self, request: PolicyEditRequest) -> PolicyRuleVersion:
        """
        Rollback to the version just before the current one.

        Raises RollbackNotPossibleError if the rule has fewer than 2 versions.

        Returns the rollback version (which contains the restored state).
        """
        rule_id = request.rule_id
        versions = self._versions.get(rule_id, [])
        if len(versions) < 2:
            raise RollbackNotPossibleError(request.edit_id)

        # The last version applied is the current state; we want the one before that
        previous_version = versions[-2]
        self._rules[rule_id] = deepcopy(previous_version.rule_data)

        # Record the rollback as a new version (stores the rolled‑back state)
        rollback_version = PolicyRuleVersion(
            rule_id=rule_id,
            version=self.current_version(rule_id) + 1,
            rule_data=deepcopy(previous_version.rule_data),
            parent_version=previous_version.version,
            created_at=_now_iso(),
            metadata={"edit_id": request.edit_id, "reason": "rollback"},
        )
        self._versions[rule_id].append(rollback_version)
        request.applied_version = rollback_version.version
        return rollback_version

# ---------------------------------------------------------------------------
# Policy Edition Workflow
# ---------------------------------------------------------------------------

class PolicyEditWorkflow:
    """
    Orchestrates policy editing as a command object with proof,
    simulation, approval, versioning, and rollback.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        verifier_mesh: VerifierMesh,
        rule_store: Optional[PolicyRuleStore] = None,
        ledger: Optional[CausalLedger] = None,
        consequence_simulator: Optional[Any] = None,
    ) -> None:
        self._wallet = wallet
        self._verifier_mesh = verifier_mesh
        self._store = rule_store or PolicyRuleStore()
        self._ledger = ledger
        self._simulator = consequence_simulator
        self._edits: Dict[str, PolicyEditRequest] = {}

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    def create_request(
        self,
        rule_id: str,
        new_rule_data: Dict[str, Any],
        reason: str,
        required_verifiers: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PolicyEditRequest:
        """
        Start a new policy edit request in ``draft`` status.

        The current rule data (from the store) is captured as
        ``source_data`` so that later simulation and rollback can
        operate on the pre‑edit state.
        """
        source = deepcopy(self._store.get_rule(rule_id) or {})
        edit_id = _generate_id()
        now = _now_iso()
        request = PolicyEditRequest(
            edit_id=edit_id,
            rule_id=rule_id,
            new_rule_data=deepcopy(new_rule_data),
            reason=reason,
            required_verifiers=list(required_verifiers or []),
            status="draft",
            source_data=source,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self._edits[edit_id] = request
        self._record_event("policy_edit.created", request)
        return request

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_request(self, edit_id: str) -> Optional[PolicyEditRequest]:
        return self._edits.get(edit_id)

    def require_request(self, edit_id: str) -> PolicyEditRequest:
        req = self.get_request(edit_id)
        if req is None:
            raise EditNotFoundError(edit_id)
        return req

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def simulate(
        self,
        edit_id: str,
        *,
        grant_id: Optional[str] = None,
        # Optional consequence simulator parameters
        action_type: str = "policy_edit",
        target: str = "",
        requester: str = "",
    ) -> PolicyEditRequest:
        """
        Run consequence simulation on the edit and mark it ``simulated``.

        If a ``ConsequenceSimulator`` is configured, it will use the
        provided parameters; otherwise a trivial pass is produced.

        Simulation does not require authority – it is a dry-run.
        """
        request = self.require_request(edit_id)
        self._enforce_transition(request, "simulated")

        sim_result: Dict[str, Any]
        if self._simulator is not None:
            result = self._simulator.simulate(
                intent_id=edit_id,
                action_type=action_type,
                target=target or request.rule_id,
                requester=requester,
                grant_id=grant_id or "",
                metadata={"edit_id": edit_id, "reason": request.reason},
            )
            sim_result = result.to_dict()
        else:
            # Default trivial simulation
            sim_result = {
                "overall_allowed": True,
                "overall_risk_score": 0.0,
                "authority_allowed": True,
                "reason": "Simulation not available – allowed by default",
            }
        request.simulation_result = sim_result
        request.status = "simulated"
        request.updated_at = _now_iso()
        self._record_event("policy_edit.simulated", request, {"simulation": sim_result})
        return request

    # ------------------------------------------------------------------
    # Approval
    # ------------------------------------------------------------------

    def approve(
        self,
        edit_id: str,
        *,
        grant_id: str,
    ) -> PolicyEditRequest:
        """
        Approve the edit, moving it to ``approved`` status.

        Requires a valid, active grant that authorises the action
        ``policy_edit:approve``.
        """
        request = self.require_request(edit_id)
        self._enforce_transition(request, "approved")
        self._check_authority(grant_id, "policy_edit:approve", request.rule_id)
        request.status = "approved"
        request.updated_at = _now_iso()
        self._record_event("policy_edit.approved", request, {"grant_id": grant_id})
        return request

    # ------------------------------------------------------------------
    # Apply (with verifier gating)
    # ------------------------------------------------------------------

    def apply(
        self,
        edit_id: str,
        *,
        grant_id: str,
    ) -> PolicyEditRequest:
        """
        Apply the approved edit to the policy store.

        This finalises the change:
        1. Authority is verified (action ``policy_edit:apply``).
        2. All required verifiers are run; if any fail a
           ``VerificationFailedError`` is raised.
        3. The policy store records a new version and the request
           is set to ``applied``.
        """
        request = self.require_request(edit_id)
        self._enforce_transition(request, "applied")
        self._check_authority(grant_id, "policy_edit:apply", request.rule_id)

        # --- Verifier gating -------------------------------------------------
        if request.required_verifiers:
            failed: List[str] = []
            for vid in request.required_verifiers:
                try:
                    run = self._verifier_mesh.run(vid)
                except Exception:
                    failed.append(vid)
                    continue
                if not run.passed:
                    failed.append(vid)
            if failed:
                raise VerificationFailedError(failed)

        # --- Apply in store --------------------------------------------------
        self._store.apply_edit(request)
        request.status = "applied"
        request.updated_at = _now_iso()
        self._record_event(
            "policy_edit.applied",
            request,
            {
                "grant_id": grant_id,
                "applied_version": request.applied_version,
            },
        )
        return request

    # ------------------------------------------------------------------
    # Reject
    # ------------------------------------------------------------------

    def reject(
        self,
        edit_id: str,
        *,
        grant_id: str,
        reason: str = "",
    ) -> PolicyEditRequest:
        """Reject the edit, setting ``rejected`` status."""
        request = self.require_request(edit_id)
        self._enforce_transition(request, "rejected")
        self._check_authority(grant_id, "policy_edit:reject", request.rule_id)
        request.status = "rejected"
        request.updated_at = _now_iso()
        if reason:
            request.metadata["rejection_reason"] = reason
        self._record_event(
            "policy_edit.rejected",
            request,
            {"grant_id": grant_id, "reason": reason},
        )
        return request

    # ------------------------------------------------------------------
    # Rollback
    # ------------------------------------------------------------------

    def rollback(
        self,
        edit_id: str,
        *,
        grant_id: str,
    ) -> PolicyEditRequest:
        """
        Rollback the applied edit to the previous version.

        Requires authority for ``policy_edit:rollback`` and at least
        one previous version in the store.
        """
        request = self.require_request(edit_id)
        self._enforce_transition(request, "rolled_back")
        self._check_authority(grant_id, "policy_edit:rollback", request.rule_id)
        self._store.rollback_to_version(request)
        request.status = "rolled_back"
        request.updated_at = _now_iso()
        self._record_event(
            "policy_edit.rolled_back",
            request,
            {"grant_id": grant_id, "rolled_to_version": request.applied_version},
        )
        return request

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _enforce_transition(request: PolicyEditRequest, target: str) -> None:
        allowed = _VALID_TRANSITIONS.get(request.status, frozenset())
        if target not in allowed:
            raise InvalidStatusTransitionError(request.edit_id, request.status, target)

    def _check_authority(self, grant_id: str, action: str, target: str) -> None:
        try:
            grant = self._wallet.require(grant_id)
        except KeyError:
            raise AuthorityDeniedError(f"Grant '{grant_id}' not found")
        if grant.status != "active":
            raise AuthorityDeniedError(f"Grant '{grant_id}' is not active (status={grant.status})")
        if "*" not in grant.allowed_actions and action not in grant.allowed_actions:
            raise AuthorityDeniedError(f"Grant '{grant_id}' does not allow action '{action}'")
        # Expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                raise AuthorityDeniedError(f"Grant '{grant_id}' expired at {grant.expires_at}")
        except (ValueError, AttributeError):
            raise AuthorityDeniedError(f"Grant '{grant_id}' has malformed expiry")

    def _record_event(
        self,
        event_type: str,
        request: PolicyEditRequest,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            event_type=event_type,
            actor_id=extra.get("actor", "") if extra else "",
            intent_id="",
            object_ref=make_object_ref("commit", request.edit_id),
            authority_ref=make_object_ref("capability", extra.get("grant_id", "")) if extra else "",
            evidence={
                "edit_id": request.edit_id,
                "rule_id": request.rule_id,
                "status": request.status,
            },
            after_state={"status": request.status, "applied_version": request.applied_version},
            metadata={"edit_id": request.edit_id, **(extra or {})},
        )

    def close(self) -> None:
        """Close underlying resources (no‑op)."""
        pass
