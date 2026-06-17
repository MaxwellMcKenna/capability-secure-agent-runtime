"""
Authority Calculus: reason about authority with principals, objects, actions,
scopes, caveats, expiry, delegation, proof, and revocation.

Provides a deterministic engine for modelling grants, delegation chains,
revocation, and evaluating whether a principal holds sufficient authority
for a requested action.
"""

from __future__ import annotations

import re
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _generate_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AuthorityCalculusError(Exception):
    """Base exception for authority calculus errors."""
    pass


class InvalidGrantError(AuthorityCalculusError):
    """Raised when a grant is invalid."""
    pass


class InvalidDelegationError(AuthorityCalculusError):
    """Raised when a delegation is invalid."""
    pass


class RevocationError(AuthorityCalculusError):
    """Raised when a revocation cannot be performed."""
    pass


class AuthorizationDeniedError(AuthorityCalculusError):
    """Raised when an authorization check is denied."""
    pass


# Provide a snake_case alias for consumers that expect it
authorization_denied_error = AuthorizationDeniedError


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    """An entity that can hold authority."""
    principal_id: str
    type: str = "agent"  # agent, user, system


@dataclass(frozen=True)
class Object:
    """A target of an action, identified by a canonical ai:// reference."""
    ref: str
    kind: str = ""


@dataclass(frozen=True)
class Action:
    """An action that a principal may attempt."""
    kind: str           # e.g., "filesystem:read"
    target: str = ""    # object reference
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Scope:
    """Describes the extent of authority:
    - actions: allowed action kinds (None means all, "*" explicit all)
    - objects: allowed object references (None means all)
    - params_constraints: required equality on action parameters
    """
    actions: Optional[Tuple[str, ...]] = None
    objects: Optional[Tuple[str, ...]] = None
    params_constraints: Optional[Dict[str, Any]] = None

    def allows_action_kind(self, action_kind: str) -> bool:
        if self.actions is None:
            return True
        for ak in self.actions:
            if ak == "*" or ak == action_kind:
                return True
            # Simple glob-like matching: prefix "*"
            if ak.endswith(":*") and action_kind.startswith(ak[:-1]):
                return True
        return False

    def allows_object(self, object_ref: str) -> bool:
        if self.objects is None:
            return True
        for obj in self.objects:
            if obj == "*" or obj == object_ref:
                return True
        return False

    def is_narrower_than(self, other: Scope) -> bool:
        """Return True if this scope is a subset of other."""
        # For actions, either other.actions is None (meaning all) or this.actions is
        # a subset of other.actions (considering '*' as all).
        if other.actions is not None:
            if self.actions is None:
                # self is all actions, cannot be narrower than other unless other also all
                return False
            for my_action in self.actions:
                if not other.allows_action_kind(my_action):
                    return False
        # For objects, similar
        if other.objects is not None:
            if self.objects is None:
                return False
            for my_obj in self.objects:
                if not other.allows_object(my_obj):
                    return False
        # Params constraints: we require that self.params_constraints be a superset
        # of other.params_constraints? Actually, narrower would mean more restricted.
        if other.params_constraints is not None:
            if self.params_constraints is None:
                return False
            for key, value in other.params_constraints.items():
                if self.params_constraints.get(key) != value:
                    return False
        return True


@dataclass(frozen=True)
class Caveat:
    """A restriction on the exercise of authority.
    The `predicate` is a string encoding the condition; semantics are
    defined externally (e.g., "deny_action:delete", "require_param:key=val",
    "max_actions:5").
    """
    predicate: str = ""


@dataclass(frozen=True)
class Proof:
    """A piece of evidence supporting a claim (simplified)."""
    proof_id: str = ""
    claim: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0

    def __post_init__(self):
        if not self.proof_id:
            object.__setattr__(self, "proof_id", _generate_id("prf_"))


@dataclass(frozen=True)
class Revocation:
    """A record that revokes a previously issued authority."""
    revocation_id: str = ""
    target_id: str = ""     # the grant_id or delegation_id being revoked
    reason: str = ""
    created_at: str = ""

    def __post_init__(self):
        if not self.revocation_id:
            object.__setattr__(self, "revocation_id", _generate_id("rev_"))
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())


# ---------------------------------------------------------------------------
# Core grant and delegation types
# ---------------------------------------------------------------------------


@dataclass
class AuthorityGrant:
    """A direct grant of authority from an issuer to a holder."""
    grant_id: str = ""
    issuer: str = ""
    holder: str = ""
    scope: Scope = field(default_factory=Scope)
    caveats: Tuple[Caveat, ...] = field(default_factory=tuple)
    expiry: Optional[str] = None
    delegable: bool = False
    proof_refs: Tuple[str, ...] = field(default_factory=tuple)
    created_at: str = ""

    def __post_init__(self):
        if not self.grant_id:
            self.grant_id = _generate_id("gr_")
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class Delegation:
    """A delegation of authority from one principal to another.
    Links to a parent grant or parent delegation.
    """
    delegation_id: str = ""
    base_grant_id: str = ""          # the original grant this delegation stems from
    parent_delegation_id: Optional[str] = None  # immediate parent in chain, if any
    delegator: str = ""              # principal granting this delegation
    delegatee: str = ""              # principal receiving authority
    scope: Scope = field(default_factory=Scope)  # effective scope (must be narrower than parent)
    caveats: Tuple[Caveat, ...] = field(default_factory=tuple)
    expiry: Optional[str] = None
    proof_refs: Tuple[str, ...] = field(default_factory=tuple)
    created_at: str = ""

    def __post_init__(self):
        if not self.delegation_id:
            self.delegation_id = _generate_id("dl_")
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# Authority Calculus engine
# ---------------------------------------------------------------------------


class AuthorityCalculus:
    """Deterministic authority model with grants, delegations, and revocations.

    Supports:
    - issuing direct authority grants
    - creating delegation chains (subject to scope narrowing)
    - revoking grants or delegations (which cascades)
    - evaluating whether a principal can perform an action

    All state transitions are explicit and can be serialized for replay.
    """

    def __init__(self) -> None:
        self._grants: Dict[str, AuthorityGrant] = {}
        self._delegations: Dict[str, Delegation] = {}
        self._revocations: Dict[str, Revocation] = {}

    # --- Issuing ---

    def issue_grant(
        self,
        issuer: str,
        holder: str,
        scope: Scope,
        *,
        caveats: Sequence[Caveat] = (),
        expiry: Optional[str] = None,
        delegable: bool = False,
        proof_refs: Sequence[str] = (),
    ) -> AuthorityGrant:
        """Issue a new direct authority grant."""
        grant = AuthorityGrant(
            issuer=issuer,
            holder=holder,
            scope=scope,
            caveats=tuple(caveats),
            expiry=expiry,
            delegable=delegable,
            proof_refs=tuple(proof_refs),
        )
        self._grants[grant.grant_id] = grant
        return grant

    def delegate(
        self,
        base_grant_id: str,
        delegator: str,
        delegatee: str,
        scope: Scope,
        *,
        caveats: Sequence[Caveat] = (),
        expiry: Optional[str] = None,
        proof_refs: Sequence[str] = (),
        parent_delegation_id: Optional[str] = None,
    ) -> Delegation:
        """Create a delegation from an existing grant or a previous delegation.

        The new scope must be narrower than the effective authority from
        the parent chain at this point.
        """
        # Determine the effective authority of the delegator based on the parent chain,
        # considering the current time.
        now = _now_iso()
        effective_scope, parent_expiry, parent_caveats = self._effective_authority_for(
            delegator, base_grant_id, parent_delegation_id, now
        )

        if effective_scope is None:
            raise InvalidDelegationError(
                f"Delegator {delegator} does not hold valid effective authority from grant "
                f"{base_grant_id} (chain {parent_delegation_id or 'direct'})"
            )

        # Ensure new scope is narrower
        if not scope.is_narrower_than(effective_scope):
            raise InvalidDelegationError("Delegated scope must be narrower than parent effective scope")

        # Ensure new expiry is not later than parent expiry
        if parent_expiry is not None and expiry is not None:
            parent_dt = _parse_iso(parent_expiry)
            new_dt = _parse_iso(expiry)
            if new_dt > parent_dt:
                raise InvalidDelegationError("Delegated expiry must not exceed parent expiry")
        if expiry is None and parent_expiry is not None:
            expiry = parent_expiry

        # Caveats must be a superset? Actually delegation adds additional caveats.
        # We'll just combine them (parent caveats + new ones) as effective; for
        # correctness, any parent caveat must be satisfied, so they are automatically
        # propagated. We don't need to store parent caveats in the delegation.
        delegation = Delegation(
            base_grant_id=base_grant_id,
            parent_delegation_id=parent_delegation_id,
            delegator=delegator,
            delegatee=delegatee,
            scope=scope,
            caveats=tuple(caveats),
            expiry=expiry,
            proof_refs=tuple(proof_refs),
        )
        self._delegations[delegation.delegation_id] = delegation
        return delegation

    # --- Revocation ---

    def revoke_grant(self, grant_id: str, reason: str = "") -> Revocation:
        """Revoke a direct grant and all delegations derived from it."""
        if grant_id not in self._grants:
            raise RevocationError(f"Grant {grant_id} not found")
        rev = Revocation(target_id=grant_id, reason=reason)
        self._revocations[rev.revocation_id] = rev
        return rev

    def revoke_delegation(self, delegation_id: str, reason: str = "") -> Revocation:
        """Revoke a specific delegation."""
        if delegation_id not in self._delegations:
            raise RevocationError(f"Delegation {delegation_id} not found")
        rev = Revocation(target_id=delegation_id, reason=reason)
        self._revocations[rev.revocation_id] = rev
        return rev

    def is_revoked(self, grant_or_delegation_id: str) -> bool:
        """Check if a grant or delegation is explicitly revoked."""
        return any(r.target_id == grant_or_delegation_id for r in self._revocations.values())

    # --- Authorization ---

    def authorize(
        self,
        principal: str,
        action: Action,
        current_time: Optional[str] = None,
    ) -> bool:
        """Determine if a principal is authorized to perform the action.

        Checks direct grants held by the principal, and any delegation chain
        where principal is the ultimate delegatee. All parent grants/delegations
        must be non-expired, non-revoked, and their scopes and caveats satisfied.

        Args:
            principal: the id of the principal requesting the action
            action: the action to check
            current_time: ISO timestamp to compare against expiry (default now)

        Returns:
            True if authorized, False otherwise.

        Raises:
            AuthorizationDeniedError: can be caught if needed.
        """
        now = current_time or _now_iso()

        # Check direct grants
        for grant in self._grants.values():
            if grant.holder == principal:
                if self._grant_valid(grant, now) and self._scope_satisfied(grant.scope, action):
                    if self._caveats_satisfied(grant.caveats, action):
                        return True

        # Check delegation chains where principal is ultimate delegatee
        for delegation in self._delegations.values():
            if delegation.delegatee != principal:
                continue
            base_grant_id = delegation.base_grant_id
            # Compute effective authority for this chain up to this delegation
            effective_scope, effective_expiry, effective_caveats = self._effective_authority_for(
                principal, base_grant_id, delegation.delegation_id, now
            )
            if effective_scope is None:
                continue  # chain invalid
            # effective_authority_for already verified all links are valid.
            if self._scope_satisfied(effective_scope, action) and self._caveats_satisfied(effective_caveats, action):
                return True

        return False

    def _grant_valid(self, grant: AuthorityGrant, now: str) -> bool:
        """Check expiry and revocation for a grant."""
        if self.is_revoked(grant.grant_id):
            return False
        if grant.expiry is not None:
            try:
                expires = _parse_iso(grant.expiry)
                if expires <= _parse_iso(now):
                    return False
            except ValueError:
                return False
        return True

    def _delegation_valid(self, delegation: Delegation, now: str) -> bool:
        """Check revocation and expiry for a single delegation."""
        if self.is_revoked(delegation.delegation_id):
            return False
        if delegation.expiry is not None:
            try:
                expires = _parse_iso(delegation.expiry)
                if expires <= _parse_iso(now):
                    return False
            except ValueError:
                return False
        return True

    def _scope_satisfied(self, scope: Scope, action: Action) -> bool:
        """Check if action falls within the given scope."""
        if not scope.allows_action_kind(action.kind):
            return False
        if action.target and not scope.allows_object(action.target):
            return False
        if scope.params_constraints:
            for key, value in scope.params_constraints.items():
                if action.params.get(key) != value:
                    return False
        return True

    def _caveats_satisfied(self, caveats: Tuple[Caveat, ...], action: Action) -> bool:
        """Evaluate all caveats against the action."""
        for caveat in caveats:
            if not self._evaluate_caveat(caveat.predicate, action):
                return False
        return True

    def _evaluate_caveat(self, predicate: str, action: Action) -> bool:
        """Simple caveat interpreter (extensible)."""
        if predicate == "*":
            return True
        if predicate.startswith("deny_action:"):
            denied_kind = predicate.split(":", 1)[1]
            if action.kind == denied_kind:
                return False
            return True
        if predicate.startswith("require_param:"):
            spec = predicate.split(":", 1)[1]
            if "=" not in spec:
                return False  # malformed
            key, expected = spec.split("=", 1)
            return str(action.params.get(key, "")).lower() == expected.lower()
        if predicate.startswith("max_actions:"):
            # Placeholder: we don't track usage counts yet; always allow
            return True
        # Unknown caveat: deny by default (fail-safe)
        return False

    # ------------------------------------------------------------------
    # Effective authority computation (used by delegation and authorization)
    # ------------------------------------------------------------------

    def _effective_authority_for(
        self,
        holder: str,
        base_grant_id: str,
        parent_delegation_id: Optional[str],
        now: str,
    ) -> Tuple[Optional[Scope], Optional[str], Tuple[Caveat, ...]]:
        """Compute the effective scope, expiry, and caveats that holder has
        from the chain defined by base_grant_id and optional parent_delegation_id,
        at the given *now* time.

        Returns (scope, expiry, caveats) or (None, None, ()) if not found or
        any link in the chain is revoked/expired.
        """
        # Find the grant
        grant = self._grants.get(base_grant_id)
        if grant is None or not self._grant_valid(grant, now):
            return None, None, ()

        if grant.holder != holder:
            # If parent_delegation_id is None, holder must be grant.holder,
            # otherwise we need to follow chain up to that delegation.
            if parent_delegation_id is None:
                return None, None, ()
            chain = self._collect_chain(base_grant_id, parent_delegation_id)
            if not chain:
                return None, None, ()
            last = chain[-1]
            if last.delegatee != holder:
                return None, None, ()
        # else holder is grant.holder and parent_delegation_id must be None

        # Build effective scope, expiry, caveats from grant
        effective_scope = grant.scope
        effective_expiry = grant.expiry
        effective_caveats = list(grant.caveats)

        # If there is a chain, intersect each delegation's scope and add caveats,
        # and ensure each delegation is valid.
        if parent_delegation_id is not None:
            chain = self._collect_chain(base_grant_id, parent_delegation_id)
            if not chain:
                return None, None, ()
            for delegation in chain:
                if not self._delegation_valid(delegation, now):
                    return None, None, ()
                # Intersect scope
                effective_scope = _intersect_scopes(effective_scope, delegation.scope)
                if effective_scope is None:
                    return None, None, ()
                # Update expiry to earliest
                if delegation.expiry is not None:
                    if effective_expiry is None or _parse_iso(delegation.expiry) < _parse_iso(effective_expiry):
                        effective_expiry = delegation.expiry
                # Add delegation's caveats
                effective_caveats.extend(delegation.caveats)

        return effective_scope, effective_expiry, tuple(effective_caveats)

    def _collect_chain(
        self,
        base_grant_id: str,
        end_delegation_id: Optional[str],
    ) -> List[Delegation]:
        """Return ordered list of Delegations from grant to end_delegation_id.

        Walks from parent_delegation_id=None to the specified end_delegation_id.
        If end_delegation_id is None, returns all delegations in the first
        chain found (should not be used for authority checks).
        """
        chain: List[Delegation] = []
        current_parent: Optional[str] = None
        while True:
            found = None
            for d in self._delegations.values():
                if d.base_grant_id == base_grant_id and d.parent_delegation_id == current_parent:
                    found = d
                    break
            if found is None:
                break
            chain.append(found)
            if end_delegation_id is not None and found.delegation_id == end_delegation_id:
                return chain
            current_parent = found.delegation_id
        if end_delegation_id is not None:
            # Did not find the target delegation in the chain
            return []
        return chain

    # --- Helpers for serialization ---

    def list_grants(self) -> List[AuthorityGrant]:
        return list(self._grants.values())

    def list_delegations(self) -> List[Delegation]:
        return list(self._delegations.values())

    def list_revocations(self) -> List[Revocation]:
        return list(self._revocations.values())


# ---------------------------------------------------------------------------
# Scope utilities
# ---------------------------------------------------------------------------


def _expand_wildcard_actions(actions: Tuple[str, ...]) -> Optional[Set[str]]:
    """Expand a tuple of actions, interpreting '*' as all and 'prefix:*'
    as matching any action with that prefix. Returns None to represent
    the universe of all actions (when '*' is present without prefix)."""
    if actions is None:
        return None
    expanded: Set[str] = set()
    for ak in actions:
        if ak == "*":
            return None  # Universe
        expanded.add(ak)
    return expanded


def _action_matches_any(action: str, patterns: Tuple[str, ...]) -> bool:
    """Check if action matches any pattern in the tuple.
    Patterns may be exact, '*', or 'prefix:*'."""
    for pat in patterns:
        if pat == "*":
            return True
        if pat == action:
            return True
        if pat.endswith(":*") and action.startswith(pat[:-1]):
            return True
    return False


def _intersect_scopes(a: Scope, b: Scope) -> Optional[Scope]:
    """Intersect two scopes; if incompatible, return None.

    Handles wildcards including prefix wildcards like 'filesystem:*'.
    """
    # Intersect actions
    if a.actions is None:
        actions = b.actions
    elif b.actions is None:
        actions = a.actions
    else:
        # Both have explicit lists; intersect with wildcard awareness
        set_a = set(a.actions)
        set_b = set(b.actions)

        # If either contains "*", the intersection is the other's actions
        if "*" in set_a:
            actions = b.actions
        elif "*" in set_b:
            actions = a.actions
        else:
            # Expand prefix wildcards: an action in one set matches a prefix
            # wildcard in the other if it starts with the prefix (minus ':*')
            intersection: Set[str] = set()
            for action_a in set_a:
                for action_b in set_b:
                    # Check if they match each other (one may be a prefix wildcard)
                    a_matches_b = _action_matches_any(action_b, (action_a,))
                    b_matches_a = _action_matches_any(action_a, (action_b,))
                    if a_matches_b and b_matches_a:
                        # They are compatible; add the more specific one
                        if action_a.endswith(":*"):
                            intersection.add(action_b)
                        elif action_b.endswith(":*"):
                            intersection.add(action_a)
                        else:
                            intersection.add(action_a)  # both exact, same
                    elif a_matches_b:
                        # action_a is a prefix wildcard and action_b is more specific
                        intersection.add(action_b)
                    elif b_matches_a:
                        intersection.add(action_a)
            if not intersection:
                return None
            actions = tuple(sorted(intersection))

    # Intersect objects
    if a.objects is None:
        objects = b.objects
    elif b.objects is None:
        objects = a.objects
    else:
        set_a_obj = set(a.objects)
        set_b_obj = set(b.objects)
        if "*" in set_a_obj:
            objects = b.objects
        elif "*" in set_b_obj:
            objects = a.objects
        else:
            objects = tuple(sorted(set_a_obj & set_b_obj))
            if not objects:
                return None

    # Params: merge constraints (both must hold)
    params: Dict[str, Any] = {}
    if a.params_constraints:
        params.update(a.params_constraints)
    if b.params_constraints:
        for key, value in b.params_constraints.items():
            if key in params and params[key] != value:
                return None  # incompatible
            params[key] = value

    return Scope(
        actions=actions,
        objects=objects,
        params_constraints=params if params else None,
    )


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def _parse_iso(timestamp: str) -> datetime:
    """Parse ISO 8601 string to UTC datetime, raising ValueError on failure."""
    # Remove trailing Z and replace with +00:00
    clean = timestamp.replace("Z", "+00:00")
    dt = datetime.fromisoformat(clean)
    if dt.tzinfo is None:
        raise ValueError("timestamp missing timezone")
    return dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Serialization helpers (for tests)
# ---------------------------------------------------------------------------


def grant_to_dict(grant: AuthorityGrant) -> Dict[str, Any]:
    return {
        "grant_id": grant.grant_id,
        "issuer": grant.issuer,
        "holder": grant.holder,
        "scope": {
            "actions": list(grant.scope.actions) if grant.scope.actions is not None else None,
            "objects": list(grant.scope.objects) if grant.scope.objects is not None else None,
            "params_constraints": grant.scope.params_constraints,
        },
        "caveats": [c.predicate for c in grant.caveats],
        "expiry": grant.expiry,
        "delegable": grant.delegable,
        "proof_refs": list(grant.proof_refs),
        "created_at": grant.created_at,
    }


def grant_from_dict(data: Dict[str, Any]) -> AuthorityGrant:
    actions = tuple(data["scope"]["actions"]) if data["scope"]["actions"] is not None else None
    objects = tuple(data["scope"]["objects"]) if data["scope"]["objects"] is not None else None
    scope = Scope(
        actions=actions,
        objects=objects,
        params_constraints=data["scope"].get("params_constraints"),
    )
    return AuthorityGrant(
        grant_id=data["grant_id"],
        issuer=data["issuer"],
        holder=data["holder"],
        scope=scope,
        caveats=tuple(Caveat(p) for p in data.get("caveats", [])),
        expiry=data.get("expiry"),
        delegable=data.get("delegable", False),
        proof_refs=tuple(data.get("proof_refs", [])),
        created_at=data.get("created_at", ""),
    )


def delegation_to_dict(delegation: Delegation) -> Dict[str, Any]:
    return {
        "delegation_id": delegation.delegation_id,
        "base_grant_id": delegation.base_grant_id,
        "parent_delegation_id": delegation.parent_delegation_id,
        "delegator": delegation.delegator,
        "delegatee": delegation.delegatee,
        "scope": {
            "actions": list(delegation.scope.actions) if delegation.scope.actions is not None else None,
            "objects": list(delegation.scope.objects) if delegation.scope.objects is not None else None,
            "params_constraints": delegation.scope.params_constraints,
        },
        "caveats": [c.predicate for c in delegation.caveats],
        "expiry": delegation.expiry,
        "proof_refs": list(delegation.proof_refs),
        "created_at": delegation.created_at,
    }


def delegation_from_dict(data: Dict[str, Any]) -> Delegation:
    actions = tuple(data["scope"]["actions"]) if data["scope"]["actions"] is not None else None
    objects = tuple(data["scope"]["objects"]) if data["scope"]["objects"] is not None else None
    scope = Scope(
        actions=actions,
        objects=objects,
        params_constraints=data["scope"].get("params_constraints"),
    )
    return Delegation(
        delegation_id=data["delegation_id"],
        base_grant_id=data["base_grant_id"],
        parent_delegation_id=data.get("parent_delegation_id"),
        delegator=data["delegator"],
        delegatee=data["delegatee"],
        scope=scope,
        caveats=tuple(Caveat(p) for p in data.get("caveats", [])),
        expiry=data.get("expiry"),
        proof_refs=tuple(data.get("proof_refs", [])),
        created_at=data.get("created_at", ""),
    )


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------


__all__ = [
    "Principal",
    "Object",
    "Action",
    "Scope",
    "Caveat",
    "Proof",
    "Revocation",
    "AuthorityGrant",
    "Delegation",
    "AuthorityCalculus",
    "InvalidGrantError",
    "InvalidDelegationError",
    "RevocationError",
    "AuthorizationDeniedError",
    "authorization_denied_error",
    "grant_to_dict",
    "grant_from_dict",
    "delegation_to_dict",
    "delegation_from_dict",
]
