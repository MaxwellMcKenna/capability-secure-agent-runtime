"""
Command object protocol for human command plane.

Defines typed command objects for goals, constraints, approvals,
policies, budgets, memories, stops, and reviews with explicit
state transitions, validations, and required authority inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CommandObjectError(Exception):
    """Base exception for command object errors."""


class InvalidCommandTransitionError(CommandObjectError):
    def __init__(self, kind: str, command_id: str, from_status: str, to_status: str) -> None:
        self.kind = kind
        self.command_id = command_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Invalid transition of {kind} '{command_id}' from '{from_status}' to '{to_status}'"
        )


class CommandAuthorityDeniedError(CommandObjectError):
    def __init__(self, kind: str, command_id: str, reason: str) -> None:
        self.kind = kind
        self.command_id = command_id
        self.reason = reason
        super().__init__(f"Authority denied for {kind} '{command_id}': {reason}")


class CommandValidationError(CommandObjectError):
    def __init__(self, kind: str, errors: List[str]) -> None:
        self.kind = kind
        self.errors = errors
        super().__init__(f"Validation failed for {kind}: {'; '.join(errors)}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Base Command Object
# ---------------------------------------------------------------------------

class CommandObject:
    """Base class for command objects with state machine and authority gating."""

    def __init__(
        self,
        command_id: str = "",
        kind: str = "",
        status: str = "pending",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.command_id = command_id or _generate_id()
        self.kind = kind
        self.status = status
        self.created_at = created_at or _now_iso()
        self.updated_at = updated_at or self.created_at
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "command_id": self.command_id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CommandObject":
        """Deserialize from dict, routing to the correct subclass."""
        kind = data.get("kind", "")
        klass = KIND_TO_CLASS.get(kind)
        if klass is None:
            raise ValueError(f"Unknown command object kind: {kind!r}")
        return klass.from_dict(data)

    def validate(self) -> Tuple[bool, List[str]]:
        """
        Validate internal consistency.

        Returns (is_valid, list of error messages).
        """
        errors = []
        if not self.command_id:
            errors.append("command_id is required")
        if not self.kind:
            errors.append("kind is required")
        if self.status not in self.valid_statuses:
            errors.append(
                f"Invalid status '{self.status}' for kind '{self.kind}'. "
                f"Valid: {sorted(self.valid_statuses)}"
            )
        return len(errors) == 0, errors

    def can_transition(self, new_status: str) -> bool:
        """Check if transition is allowed by the state machine regardless of authority."""
        allowed = self.valid_transitions.get(self.status, set())
        return new_status in allowed

    def transition(
        self,
        new_status: str,
        *,
        grant_id: Optional[str] = None,
        proof: Optional[Any] = None,
        authority_checker: Optional[Callable[[str, str, str], bool]] = None,
    ) -> None:
        """
        Attempt to transition to a new status.

        Requires explicit authority inputs:
        - authority_checker: a function (grant_id, action, target) -> bool.
          If None, transitions to "active" or "executed" states are denied.

        Args:
            new_status: Target status.
            grant_id: Optional grant identifier.
            proof: Optional proof token (not used by default).
            authority_checker: Optional callable for authority verification.

        Raises:
            InvalidCommandTransitionError: if transition not allowed.
            CommandAuthorityDeniedError: if authority check fails.
        """
        if not self.can_transition(new_status):
            raise InvalidCommandTransitionError(
                self.kind, self.command_id, self.status, new_status
            )

        if self._transition_requires_authority(new_status):
            if authority_checker is None:
                raise CommandAuthorityDeniedError(
                    self.kind,
                    self.command_id,
                    "authority_checker is required for this transition",
                )
            action = f"{self.kind}:transition"
            if not authority_checker(grant_id or "", action, self.command_id):
                raise CommandAuthorityDeniedError(
                    self.kind,
                    self.command_id,
                    f"Authority check failed for grant {grant_id!r}",
                )

        self.status = new_status
        self.updated_at = _now_iso()

    def _transition_requires_authority(self, new_status: str) -> bool:
        """Return True if the transition to new_status requires explicit authority."""
        return new_status in {"approved", "active", "executed", "completed", "triggered"}

    # ------------------------------------------------------------------
    # Abstract-like properties to be overridden
    # ------------------------------------------------------------------
    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        """Mapping from current status to allowed next statuses."""
        return {}

    @property
    def valid_statuses(self) -> Set[str]:
        """All possible status values for validation."""
        return {"pending"}


# ---------------------------------------------------------------------------
# Concrete command objects
# ---------------------------------------------------------------------------

class GoalCommand(CommandObject):
    """Command object for a goal (intent/mission)."""
    kind = "goal"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        goal_id: str = "",
        description: str = "",
        priority: str = "normal",
        success_criteria: str = "",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.goal_id = goal_id or self.command_id
        self.description = description
        self.priority = priority
        self.success_criteria = success_criteria

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "goal_id": self.goal_id,
            "description": self.description,
            "priority": self.priority,
            "success_criteria": self.success_criteria,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GoalCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            goal_id=data.get("goal_id", ""),
            description=data.get("description", ""),
            priority=data.get("priority", "normal"),
            success_criteria=data.get("success_criteria", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.description:
            errors.append("description is required")
        if self.priority not in {"low", "normal", "high", "critical"}:
            errors.append(f"Invalid priority '{self.priority}'")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"approved", "cancelled"},
            "approved": {"active", "cancelled"},
            "active": {"completed", "failed", "paused", "cancelled"},
            "paused": {"active", "cancelled"},
            "completed": set(),
            "failed": {"pending"},  # retry
            "cancelled": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "approved", "active", "paused", "completed", "failed", "cancelled"}


class ConstraintCommand(CommandObject):
    """Command object for a constraint/rule."""
    kind = "constraint"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        constraint_type: str = "",
        config: Optional[Dict[str, Any]] = None,
        description: str = "",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.constraint_type = constraint_type
        self.config = config or {}
        self.description = description

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "constraint_type": self.constraint_type,
            "config": self.config,
            "description": self.description,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            constraint_type=data.get("constraint_type", ""),
            config=data.get("config", {}),
            description=data.get("description", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.constraint_type:
            errors.append("constraint_type is required")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"active", "rejected"},
            "active": {"disabled", "revoked"},
            "disabled": {"active"},
            "revoked": set(),
            "rejected": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "active", "disabled", "revoked", "rejected"}


class ApprovalCommand(CommandObject):
    """Command object for an approval request/decision."""
    kind = "approval"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        target_command_id: str = "",
        decision: str = "pending",
        reason: str = "",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.target_command_id = target_command_id
        self.decision = decision
        self.reason = reason

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "target_command_id": self.target_command_id,
            "decision": self.decision,
            "reason": self.reason,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ApprovalCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            target_command_id=data.get("target_command_id", ""),
            decision=data.get("decision", "pending"),
            reason=data.get("reason", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.target_command_id:
            errors.append("target_command_id is required")
        if self.decision not in {"pending", "approved", "denied"}:
            errors.append("decision must be pending, approved, or denied")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"approved", "denied"},
            "approved": set(),
            "denied": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "approved", "denied"}

    def _transition_requires_authority(self, new_status: str) -> bool:
        return new_status in {"approved", "denied"}


class PolicyCommand(CommandObject):
    """Command object for a policy rule."""
    kind = "policy"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        policy_name: str = "",
        domain: str = "",
        rule_spec: Optional[Dict[str, Any]] = None,
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.policy_name = policy_name
        self.domain = domain
        self.rule_spec = rule_spec or {}

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "policy_name": self.policy_name,
            "domain": self.domain,
            "rule_spec": self.rule_spec,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PolicyCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            policy_name=data.get("policy_name", ""),
            domain=data.get("domain", ""),
            rule_spec=data.get("rule_spec", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.policy_name:
            errors.append("policy_name is required")
        if self.domain not in {"command", "market", "mesh", "memory", "commit"}:
            errors.append(f"Invalid domain '{self.domain}'")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"active", "rejected"},
            "active": {"disabled", "revoked"},
            "disabled": {"active"},
            "revoked": set(),
            "rejected": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "active", "disabled", "revoked", "rejected"}


class BudgetCommand(CommandObject):
    """Command object for a budget allocation."""
    kind = "budget"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        intent_id: str = "",
        amount: float = 0.0,
        currency: str = "credits",
        allocation_type: str = "subcontract",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.intent_id = intent_id
        self.amount = amount
        self.currency = currency
        self.allocation_type = allocation_type

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "intent_id": self.intent_id,
            "amount": self.amount,
            "currency": self.currency,
            "allocation_type": self.allocation_type,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BudgetCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            intent_id=data.get("intent_id", ""),
            amount=float(data.get("amount", 0.0)),
            currency=data.get("currency", "credits"),
            allocation_type=data.get("allocation_type", "subcontract"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.intent_id:
            errors.append("intent_id is required")
        if self.amount < 0:
            errors.append("amount must be non-negative")
        if self.allocation_type not in {"subcontract", "route"}:
            errors.append("allocation_type must be 'subcontract' or 'route'")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"committed", "rejected"},
            "committed": {"released", "revoked"},
            "released": set(),
            "rejected": set(),
            "revoked": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "committed", "released", "rejected", "revoked"}


class MemoryCommand(CommandObject):
    """Command object for a memory node or insight."""
    kind = "memory"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        label: str = "",
        content: Optional[Dict[str, Any]] = None,
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.label = label
        self.content = content or {}

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "label": self.label,
            "content": self.content,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            label=data.get("label", ""),
            content=data.get("content", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.label:
            errors.append("label is required")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"active", "rejected"},
            "active": {"archived", "revoked"},
            "archived": set(),
            "revoked": set(),
            "rejected": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "active", "archived", "revoked", "rejected"}


class StopCommand(CommandObject):
    """Command object for a stop condition."""
    kind = "stop"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        stop_type: str = "",
        threshold: Any = None,
        description: str = "",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.stop_type = stop_type
        self.threshold = threshold
        self.description = description

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "stop_type": self.stop_type,
            "threshold": self.threshold,
            "description": self.description,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StopCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            stop_type=data.get("stop_type", ""),
            threshold=data.get("threshold"),
            description=data.get("description", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.stop_type:
            errors.append("stop_type is required")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"active", "rejected"},
            "active": {"triggered", "disabled"},
            "triggered": {"resolved"},
            "disabled": {"active"},
            "resolved": set(),
            "rejected": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "active", "triggered", "disabled", "resolved", "rejected"}


class ReviewCommand(CommandObject):
    """Command object for a review request/outcome."""
    kind = "review"

    def __init__(
        self,
        command_id: str = "",
        status: str = "pending",
        target_command_id: str = "",
        review_type: str = "",
        decision: str = "pending",
        created_at: str = "",
        updated_at: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            command_id=command_id or _generate_id(),
            kind=self.kind,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            metadata=metadata,
        )
        self.target_command_id = target_command_id
        self.review_type = review_type
        self.decision = decision

    def to_dict(self) -> Dict[str, Any]:
        d = super().to_dict()
        d.update({
            "target_command_id": self.target_command_id,
            "review_type": self.review_type,
            "decision": self.decision,
        })
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewCommand":
        return cls(
            command_id=data.get("command_id", ""),
            status=data.get("status", "pending"),
            target_command_id=data.get("target_command_id", ""),
            review_type=data.get("review_type", ""),
            decision=data.get("decision", "pending"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    def validate(self) -> Tuple[bool, List[str]]:
        valid, errors = super().validate()
        if not self.target_command_id:
            errors.append("target_command_id is required")
        if self.decision not in {"pending", "approved", "changes_requested", "rejected"}:
            errors.append("decision must be one of: pending, approved, changes_requested, rejected")
        return len(errors) == 0, errors

    @property
    def valid_transitions(self) -> Dict[str, Set[str]]:
        return {
            "pending": {"approved", "changes_requested", "rejected"},
            "approved": set(),
            "changes_requested": {"approved", "rejected"},
            "rejected": set(),
        }

    @property
    def valid_statuses(self) -> Set[str]:
        return {"pending", "approved", "changes_requested", "rejected"}

    def _transition_requires_authority(self, new_status: str) -> bool:
        return new_status in {"approved", "changes_requested", "rejected"}


# ---------------------------------------------------------------------------
# Registry for deserialization
# ---------------------------------------------------------------------------

KIND_TO_CLASS: Dict[str, type] = {
    "goal": GoalCommand,
    "constraint": ConstraintCommand,
    "approval": ApprovalCommand,
    "policy": PolicyCommand,
    "budget": BudgetCommand,
    "memory": MemoryCommand,
    "stop": StopCommand,
    "review": ReviewCommand,
}
