"""
Trust Domain Topology: model local, personal, team, enterprise, verifier, contractor, and
public trust domains. Defines domain hierarchy, delegation rules, and explicit state
transitions for cross-domain interactions. Requires explicit policy/capability/proof
inputs for authority operations.

State transitions:
- CrossDomainDelegation: PENDING -> APPROVED/REJECTED -> REVOKED (from APPROVED)
  Rejected is terminal. Revoked is also terminal.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

class DomainType(Enum):
    """Trust domain types ordered roughly by scope of trust."""
    LOCAL = "local"
    PERSONAL = "personal"
    TEAM = "team"
    ENTERPRISE = "enterprise"
    VERIFIER = "verifier"
    CONTRACTOR = "contractor"
    PUBLIC = "public"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TrustDomainError(Exception):
    """Base exception for trust domain topology errors."""
    pass


class UnknownDomainError(TrustDomainError):
    """Raised when an unknown domain is referenced."""
    def __init__(self, domain: str) -> None:
        super().__init__(f"Unknown trust domain: {domain!r}")


class InvalidTransitionError(TrustDomainError):
    """Raised when an invalid state transition is attempted."""
    pass


class DelegationDeniedError(TrustDomainError):
    """Raised when a delegation request is denied by policy."""
    pass


# ---------------------------------------------------------------------------
# Trust domain node
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrustDomainNode:
    """Defines properties and allowed relationships for a trust domain."""
    domain: DomainType
    parent: Optional[DomainType] = None
    allowed_delegation_targets: FrozenSet[DomainType] = field(default_factory=frozenset)
    trust_level: int = 0  # 0-10, higher is more trusted
    description: str = ""


# ---------------------------------------------------------------------------
# Delegation policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DelegationPolicy:
    """
    Explicit policy input for cross-domain delegation.

    Requirements:
      - required_proof_refs: list of ai://proof/<id> references that must be verified.
      - required_capability_refs: list of ai://capability/<id> references that must be held.
      - min_trust_level: minimum trust level of the source domain for the delegation to be allowed.
      - allow_chain_delegation: if True, delegation through intermediate trusted domains is allowed.
    """
    required_proof_refs: FrozenSet[str] = field(default_factory=frozenset)
    required_capability_refs: FrozenSet[str] = field(default_factory=frozenset)
    min_trust_level: int = 0
    allow_chain_delegation: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "required_proof_refs": sorted(self.required_proof_refs),
            "required_capability_refs": sorted(self.required_capability_refs),
            "min_trust_level": self.min_trust_level,
            "allow_chain_delegation": self.allow_chain_delegation,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DelegationPolicy:
        return cls(
            required_proof_refs=frozenset(data.get("required_proof_refs", [])),
            required_capability_refs=frozenset(data.get("required_capability_refs", [])),
            min_trust_level=data.get("min_trust_level", 0),
            allow_chain_delegation=data.get("allow_chain_delegation", False),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Cross-domain delegation record
# ---------------------------------------------------------------------------

class DelegationState(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVOKED = "revoked"


# Valid transitions from each state
_VALID_DELEGATION_TRANSITIONS: Dict[DelegationState, Set[DelegationState]] = {
    DelegationState.PENDING: {DelegationState.APPROVED, DelegationState.REJECTED},
    DelegationState.APPROVED: {DelegationState.REVOKED},
    DelegationState.REJECTED: set(),
    DelegationState.REVOKED: set(),
}


@dataclass(frozen=True)
class CrossDomainDelegation:
    """
    Record of a cross-domain delegation request/approval.

    All authorities (proofs, capabilities) must be explicitly recorded.
    """
    delegation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_domain: DomainType = DomainType.LOCAL
    target_domain: DomainType = DomainType.LOCAL
    principal_id: str = ""
    state: DelegationState = DelegationState.PENDING
    policy: DelegationPolicy = field(default_factory=DelegationPolicy)
    approved_at: Optional[str] = None
    revoked_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "delegation_id": self.delegation_id,
            "source_domain": self.source_domain.value,
            "target_domain": self.target_domain.value,
            "principal_id": self.principal_id,
            "state": self.state.value,
            "policy": self.policy.to_dict(),
            "approved_at": self.approved_at,
            "revoked_at": self.revoked_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CrossDomainDelegation:
        return cls(
            delegation_id=data.get("delegation_id", ""),
            source_domain=DomainType(data["source_domain"]),
            target_domain=DomainType(data["target_domain"]),
            principal_id=data.get("principal_id", ""),
            state=DelegationState(data.get("state", "pending")),
            policy=DelegationPolicy.from_dict(data.get("policy", {})),
            approved_at=data.get("approved_at"),
            revoked_at=data.get("revoked_at"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Default topology
# ---------------------------------------------------------------------------

_DEFAULT_DOMAINS: Dict[DomainType, TrustDomainNode] = {
    DomainType.LOCAL: TrustDomainNode(
        domain=DomainType.LOCAL,
        parent=None,
        allowed_delegation_targets=frozenset({DomainType.PERSONAL}),
        trust_level=1,
        description="Local machine / single process trust domain",
    ),
    DomainType.PERSONAL: TrustDomainNode(
        domain=DomainType.PERSONAL,
        parent=DomainType.LOCAL,
        allowed_delegation_targets=frozenset({DomainType.TEAM, DomainType.LOCAL}),
        trust_level=2,
        description="Personal devices and agents under one identity",
    ),
    DomainType.TEAM: TrustDomainNode(
        domain=DomainType.TEAM,
        parent=DomainType.PERSONAL,
        allowed_delegation_targets=frozenset({DomainType.ENTERPRISE, DomainType.PERSONAL}),
        trust_level=4,
        description="Team-level trust domain spanning multiple identities",
    ),
    DomainType.ENTERPRISE: TrustDomainNode(
        domain=DomainType.ENTERPRISE,
        parent=DomainType.TEAM,
        allowed_delegation_targets=frozenset({DomainType.VERIFIER, DomainType.TEAM}),
        trust_level=6,
        description="Enterprise-wide trust domain with organizational authority",
    ),
    DomainType.VERIFIER: TrustDomainNode(
        domain=DomainType.VERIFIER,
        parent=None,
        allowed_delegation_targets=frozenset({DomainType.ENTERPRISE, DomainType.TEAM, DomainType.PERSONAL, DomainType.LOCAL}),
        trust_level=8,
        description="Verifier domain for independent verification and audit",
    ),
    DomainType.CONTRACTOR: TrustDomainNode(
        domain=DomainType.CONTRACTOR,
        parent=None,
        allowed_delegation_targets=frozenset({DomainType.TEAM}),
        trust_level=2,
        description="External contractor with limited temporary trust",
    ),
    DomainType.PUBLIC: TrustDomainNode(
        domain=DomainType.PUBLIC,
        parent=None,
        allowed_delegation_targets=frozenset(),
        trust_level=0,
        description="Public domain, no inherent trust",
    ),
}


# ---------------------------------------------------------------------------
# TrustDomainTopology
# ---------------------------------------------------------------------------

class TrustDomainTopology:
    """
    Registry of trust domains and rules for cross-domain interactions.

    Provides methods to query domain relationships and enforce delegation policies.
    """

    def __init__(
        self,
        domains: Optional[Dict[DomainType, TrustDomainNode]] = None,
    ) -> None:
        self._domains: Dict[DomainType, TrustDomainNode] = dict(domains or _DEFAULT_DOMAINS)

    def get(self, domain: DomainType) -> TrustDomainNode:
        """Return the node for a domain, raising UnknownDomainError if not registered."""
        node = self._domains.get(domain)
        if node is None:
            raise UnknownDomainError(domain.value)
        return node

    def is_subdomain(self, domain: DomainType, of_domain: DomainType) -> bool:
        """Check if `domain` is a subdomain of `of_domain` by following parent chain."""
        current = domain
        while current is not None:
            if current == of_domain:
                return True
            node = self._domains.get(current)
            if node is None:
                return False
            current = node.parent
        return False

    def trust_level(self, domain: DomainType) -> int:
        """Return the trust level of a domain."""
        return self.get(domain).trust_level

    def can_delegate(
        self,
        source: DomainType,
        target: DomainType,
        policy: DelegationPolicy,
    ) -> bool:
        """
        Determine if a principal from `source` domain can delegate authority to `target` domain.

        The inspection considers:
        - source's allowed_delegation_targets (direct).
        - If policy.allow_chain_delegation is True, also checks if source can delegate through
          an intermediate domain that can delegate to target (transitive trust).
        - Policy's min_trust_level must be met by the source domain.
        - Policy's required_proof_refs and required_capability_refs are NOT evaluated here;
          they are checked by the caller who must provide verified proofs. This method only
          checks domain topology and trust level constraints.

        Returns True if the delegation is allowed by the domain topology and policy constraints,
        otherwise False.
        """
        source_node = self.get(source)
        target_node = self.get(target)

        # Trust level check
        if source_node.trust_level < policy.min_trust_level:
            return False

        # Direct delegation
        if target in source_node.allowed_delegation_targets:
            return True

        # Chain delegation
        if policy.allow_chain_delegation:
            # Depth-first search for a path from source to target through allowed delegation
            visited: Set[DomainType] = set()
            stack: list[DomainType] = [source]
            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                if current == target:
                    return True
                node = self._domains.get(current)
                if node is None:
                    continue
                for next_domain in node.allowed_delegation_targets:
                    if next_domain not in visited:
                        stack.append(next_domain)

        return False

    def to_dict(self) -> Dict[str, Any]:
        """Export topology as a dict for serialization."""
        domains_dict = {}
        for domain, node in self._domains.items():
            domains_dict[domain.value] = {
                "parent": node.parent.value if node.parent else None,
                "allowed_delegation_targets": sorted([d.value for d in node.allowed_delegation_targets]),
                "trust_level": node.trust_level,
                "description": node.description,
            }
        return {
            "domains": domains_dict,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TrustDomainTopology:
        """Import topology from a dict (e.g., for replay)."""
        domains: Dict[DomainType, TrustDomainNode] = {}
        for domain_str, node_data in data.get("domains", {}).items():
            domain = DomainType(domain_str)
            parent = DomainType(node_data["parent"]) if node_data["parent"] else None
            targets = frozenset(DomainType(d) for d in node_data["allowed_delegation_targets"])
            domains[domain] = TrustDomainNode(
                domain=domain,
                parent=parent,
                allowed_delegation_targets=targets,
                trust_level=node_data["trust_level"],
                description=node_data.get("description", ""),
            )
        return cls(domains)

    def list_domains(self) -> Tuple[DomainType, ...]:
        """Return all registered domain types."""
        return tuple(self._domains.keys())


# ---------------------------------------------------------------------------
# Delegation store (in-memory, for recording state transitions)
# ---------------------------------------------------------------------------

class DelegationStore:
    """In-memory store for CrossDomainDelegation records with state transition enforcement."""

    def __init__(self) -> None:
        self._records: Dict[str, CrossDomainDelegation] = {}

    def create_delegation(
        self,
        source: DomainType,
        target: DomainType,
        principal_id: str,
        policy: Optional[DelegationPolicy] = None,
        delegation_id: Optional[str] = None,
    ) -> CrossDomainDelegation:
        """Create a new pending cross-domain delegation record.

        Requires a unique delegation_id (auto-generated if None).
        Returns the new record.
        """
        if delegation_id is None:
            delegation_id = str(uuid.uuid4())
        if delegation_id in self._records:
            raise ValueError(f"Delegation ID {delegation_id!r} already exists")
        record = CrossDomainDelegation(
            delegation_id=delegation_id,
            source_domain=source,
            target_domain=target,
            principal_id=principal_id,
            policy=policy or DelegationPolicy(),
            state=DelegationState.PENDING,
        )
        self._records[delegation_id] = record
        return record

    def get(self, delegation_id: str) -> Optional[CrossDomainDelegation]:
        """Retrieve a delegation record by id."""
        return self._records.get(delegation_id)

    def require(self, delegation_id: str) -> CrossDomainDelegation:
        """Retrieve a delegation record, raising KeyError if not found."""
        record = self._records.get(delegation_id)
        if record is None:
            raise KeyError(f"Delegation {delegation_id!r} not found")
        return record

    def approve(self, delegation_id: str, timestamp: Optional[str] = None) -> CrossDomainDelegation:
        """Transition a pending delegation to APPROVED."""
        record = self.require(delegation_id)
        if record.state != DelegationState.PENDING:
            raise InvalidTransitionError(
                f"Cannot approve delegation {delegation_id} from state {record.state.value}"
            )
        approved_at = timestamp or _utc_now()
        new_record = replace(record, state=DelegationState.APPROVED, approved_at=approved_at)
        self._records[delegation_id] = new_record
        return new_record

    def reject(self, delegation_id: str, timestamp: Optional[str] = None) -> CrossDomainDelegation:
        """Transition a pending delegation to REJECTED (terminal)."""
        record = self.require(delegation_id)
        if record.state != DelegationState.PENDING:
            raise InvalidTransitionError(
                f"Cannot reject delegation {delegation_id} from state {record.state.value}"
            )
        rejected_at = timestamp or _utc_now()
        new_record = replace(record, state=DelegationState.REJECTED, revoked_at=rejected_at)  # using revoked_at as reject time
        self._records[delegation_id] = new_record
        return new_record

    def revoke(self, delegation_id: str, timestamp: Optional[str] = None) -> CrossDomainDelegation:
        """Transition an approved delegation to REVOKED (terminal)."""
        record = self.require(delegation_id)
        if record.state != DelegationState.APPROVED:
            raise InvalidTransitionError(
                f"Cannot revoke delegation {delegation_id} from state {record.state.value}"
            )
        revoked_at = timestamp or _utc_now()
        new_record = replace(record, state=DelegationState.REVOKED, revoked_at=revoked_at)
        self._records[delegation_id] = new_record
        return new_record

    def list_by_domain(self, domain: DomainType) -> Tuple[CrossDomainDelegation, ...]:
        """Return all delegation records originating from a given domain."""
        return tuple(
            rec for rec in self._records.values()
            if rec.source_domain == domain
        )

    def to_list(self) -> Tuple[CrossDomainDelegation, ...]:
        """Return all delegation records."""
        return tuple(self._records.values())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat() + "Z"
