"""
Non-app computer comparison: compare AI-native substrate primitives against
traditional computing concepts (files, apps, browser, APIs, OS processes,
permissions, logs, and SaaS workflows).

All comparisons are traceable via the causal ledger and require explicit
authority/proof inputs for verification or coverage assessment.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NonAppComparisonError(Exception):
    """Base exception for non-app comparison errors."""


class AuthorityDeniedError(NonAppComparisonError):
    """Raised when the required authority grant is missing or invalid."""


class InvalidProofError(NonAppComparisonError):
    """Raised when a proof is invalid or missing."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Action and Decision models (lightweight)
# ---------------------------------------------------------------------------


@dataclass
class Action:
    kind: str
    target_id: str


@dataclass
class Decision:
    allowed: bool
    reason: str = ""


# ---------------------------------------------------------------------------
# Comparison entry state
# ---------------------------------------------------------------------------


class ComparisonState(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"


# ---------------------------------------------------------------------------
# Comparison Entry
# ---------------------------------------------------------------------------


@dataclass
class ComparisonEntry:
    """A single mapping between an AI-native substrate primitive and a traditional computing concept."""

    entry_id: str
    substrate_primitive: str
    traditional_equivalent: str
    description: str
    state: str = ComparisonState.UNVERIFIED.value
    proof: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ComparisonEntry:
        return cls(
            entry_id=data.get("entry_id", ""),
            substrate_primitive=data.get("substrate_primitive", ""),
            traditional_equivalent=data.get("traditional_equivalent", ""),
            description=data.get("description", ""),
            state=data.get("state", ComparisonState.UNVERIFIED.value),
            proof=data.get("proof"),
            evidence=data.get("evidence", {}),
        )


# ---------------------------------------------------------------------------
# Predefined comparisons
# ---------------------------------------------------------------------------


NON_APP_COMPARISONS: List[ComparisonEntry] = [
    ComparisonEntry(
        entry_id="intent_cell_vs_app",
        substrate_primitive="IntentCell",
        traditional_equivalent="Application",
        description="IntentCell replaces traditional apps as a persistent goal-driven actor.",
    ),
    ComparisonEntry(
        entry_id="state_capsule_vs_file",
        substrate_primitive="StateCapsule",
        traditional_equivalent="File/Folder",
        description="StateCapsule replaces files with transferable live work state.",
    ),
    ComparisonEntry(
        entry_id="capability_wallet_vs_acl",
        substrate_primitive="CapabilityWallet",
        traditional_equivalent="Permissions/ACL",
        description="CapabilityWallet replaces static permission systems with unforgeable authority grants.",
    ),
    ComparisonEntry(
        entry_id="agent_port_vs_network",
        substrate_primitive="AgentPort",
        traditional_equivalent="Network Port/API",
        description="AgentPort replaces network APIs with signed agent communication channels.",
    ),
    ComparisonEntry(
        entry_id="contract_vs_contract_sla",
        substrate_primitive="Contract",
        traditional_equivalent="Contract/SLA",
        description="Contract models work between principals as a state machine.",
    ),
    ComparisonEntry(
        entry_id="instrument_vs_api",
        substrate_primitive="Instrument",
        traditional_equivalent="Executable/API",
        description="Instrument is a reusable executable power with verifiable safety.",
    ),
    ComparisonEntry(
        entry_id="causal_ledger_vs_logs",
        substrate_primitive="CausalLedger",
        traditional_equivalent="Logs",
        description="CausalLedger replaces ordinary logs with a causal, replayable event history.",
    ),
    ComparisonEntry(
        entry_id="commit_protocol_vs_git",
        substrate_primitive="CommitProtocol",
        traditional_equivalent="Version Control Commit",
        description="Commit gating with verifiers replaces raw git commits.",
    ),
    ComparisonEntry(
        entry_id="constraint_field_vs_policy",
        substrate_primitive="ConstraintField",
        traditional_equivalent="Policy Engine",
        description="ConstraintField replaces static policies with composable constraint rules.",
    ),
    ComparisonEntry(
        entry_id="market_vs_marketplace",
        substrate_primitive="AgentMarket",
        traditional_equivalent="Marketplace",
        description="AgentMarket enables a fake-credit economy for AI-native capabilities.",
    ),
]


# ---------------------------------------------------------------------------
# Non-app comparison analyzer
# ---------------------------------------------------------------------------


class NonAppComparisonAnalyzer:
    """Analyze and verify the alignment of substrate primitives to traditional computing concepts.

    Requires explicit authority for assessment and verification operations.
    State transitions are recorded in a causal ledger when provided.
    """

    def __init__(
        self,
        ledger: Optional[Any] = None,
        wallet: Optional[Any] = None,
        comparisons: Optional[List[ComparisonEntry]] = None,
    ) -> None:
        """Initialize the analyzer.

        Args:
            ledger: Optional causal ledger to record events (must provide ``append``).
            wallet: Optional capability wallet for authority checks (must provide ``authorize_action``).
            comparisons: If provided, overrides the built-in comparison list.
        """
        self._ledger = ledger
        self._wallet = wallet
        if comparisons is None:
            self._comparisons: List[ComparisonEntry] = [
                ComparisonEntry(**c.to_dict()) for c in NON_APP_COMPARISONS
            ]
        else:
            self._comparisons = [ComparisonEntry(**c.to_dict()) for c in comparisons]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_comparisons(self) -> List[ComparisonEntry]:
        """Return a copy of the current comparisons."""
        return [ComparisonEntry(**c.to_dict()) for c in self._comparisons]

    def assess_coverage(self, grant_id: str) -> Dict[str, Any]:
        """Assess the coverage of comparisons and record the result.

        Requires authority to access memory (causal ledger) and write event.

        Args:
            grant_id: Active capability grant that authorizes ``comparison:assess``.

        Returns:
            A dict with keys ``total``, ``verified``, and ``coverage``.

        Raises:
            AuthorityDeniedError: If the grant is missing, invalid, or denies the action.
        """
        self._require_authority(grant_id, "comparison:assess", "coverage")

        total = len(self._comparisons)
        verified = sum(1 for c in self._comparisons if c.state == ComparisonState.VERIFIED.value)
        coverage = verified / max(total, 1)

        self._record_event(
            event_type="non_app_comparison.coverage_assessed",
            actor_id="analyzer",
            intent_id="non_app_comparison",
            object_ref=f"ai://comparison/coverage-{_generate_id()}",
            authority_ref=grant_id,
            before_state={"coverage": None},
            after_state={"total": total, "verified": verified, "coverage": coverage},
            passed=True,
            metadata={"grant_id": grant_id},
        )
        return {"total": total, "verified": verified, "coverage": coverage}

    def verify_comparison(self, entry_id: str, grant_id: str, proof: str) -> ComparisonEntry:
        """Mark a specific comparison as verified with a proof.

        Requires authority to modify comparison state and a non‑empty proof.
        The proof should be a reference (e.g., an attestation ID) that supports
        the mapping claim.

        Args:
            entry_id: The ``entry_id`` of a comparison in the list.
            grant_id: Active grant authorizing ``comparison:verify``.
            proof: A non‑empty proof string.

        Returns:
            The updated ComparisonEntry (always verified after successful call).

        Raises:
            AuthorityDeniedError: If the grant is missing, invalid, or denies the action.
            InvalidProofError: If ``proof`` is empty or whitespace‑only.
            ValueError: If no comparison with the given ``entry_id`` exists.
        """
        if not proof or not proof.strip():
            raise InvalidProofError("Proof must be a non-empty string")

        self._require_authority(grant_id, "comparison:verify", entry_id)

        entry = None
        for c in self._comparisons:
            if c.entry_id == entry_id:
                entry = c
                break
        if entry is None:
            raise ValueError(f"Comparison entry '{entry_id}' not found")

        if entry.state == ComparisonState.VERIFIED.value:
            # Already verified; idempotent, no new event
            return ComparisonEntry(**entry.to_dict())

        before_state = entry.to_dict()
        entry.state = ComparisonState.VERIFIED.value
        entry.proof = proof
        after_state = entry.to_dict()

        self._record_event(
            event_type="non_app_comparison.comparison_verified",
            actor_id="analyzer",
            intent_id="non_app_comparison",
            object_ref=f"ai://comparison/{entry_id}",
            authority_ref=grant_id,
            before_state=before_state,
            after_state=after_state,
            passed=True,
            metadata={"proof": proof, "grant_id": grant_id},
        )
        return ComparisonEntry(**entry.to_dict())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        """Check that the wallet authorizes the requested action.

        Raises AuthorityDeniedError on any failure.
        """
        if self._wallet is None:
            raise AuthorityDeniedError(
                "No capability wallet configured; authority checks not available."
            )
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=Action(kind=action_kind, target_id=target),
                adapter_name="non_app_comparison",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason!r}"
                )
        except AttributeError:
            raise AuthorityDeniedError(
                "Capability wallet does not support authorize_action."
            )

    def _record_event(
        self,
        event_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
        authority_ref: str,
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
        passed: bool,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Optionally record a state transition in the causal ledger."""
        if self._ledger is None:
            return
        self._ledger.append(
            event_type=event_type,
            actor_id=actor_id,
            intent_id=intent_id,
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence={},
            before_state=before_state,
            after_state=after_state,
            verifier="non_app_comparison",
            passed=passed,
            metadata=metadata or {},
        )
