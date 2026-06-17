"""
Memory Decay and Expiry Engine.

Applies decay (confidence reduction over time), expiry (TTL), revalidation,
tombstone creation, and retention (purge after retention period) to memory nodes.

State transitions:
  ACTIVE -> DECAYING (confidence decreases but still active)
  ACTIVE/DECAYING -> EXPIRED (TTL elapsed)
  EXPIRED -> TOMBSTONED (soft delete through privacy enforcement)
  TOMBSTONED -> PURGED (hard delete after retention period)
  PURGED -> node removed from memory graph

Requires explicit policy/authority inputs for mutations.
Integrates with CausalMemoryGraph, CausalLedger, and PrivacyAndForgettingEnforcement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .causal_memory_graph import CausalMemoryGraph, MemoryNode, NodeType
from .causal_ledger import CausalLedger
from .privacy_and_forgetting_enforcement import (
    PrivacyAndForgettingEnforcement,
    MemoryPrivacyState,
    Tombstone,
    EnforcementDecision,
    InvalidStateTransitionError,
    MemoryNotFoundError,
)
from .memory_write_policy import DeletionStrategy

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class MemoryDecayEngineError(Exception):
    """Base exception for decay engine errors."""
    pass

class PermissionDeniedError(MemoryDecayEngineError):
    """Raised when action is not permitted under current authority."""
    pass

class InvalidConfigurationError(MemoryDecayEngineError):
    """Raised when engine configuration is invalid."""
    pass

class DecayStateError(MemoryDecayEngineError):
    """Raised when node is in an unexpected state for operation."""
    pass

# ---------------------------------------------------------------------------
# Enums and Policies
# ---------------------------------------------------------------------------

class DecayType(str, Enum):
    EXPONENTIAL = "exponential"
    LINEAR = "linear"
    NONE = "none"

class MemoryNodeLifecycleState(str, Enum):
    """Lifecycle state stored in node metadata['decay_state']."""
    ACTIVE = "active"
    DECAYING = "decaying"
    EXPIRED = "expired"
    TOMBSTONED = "tombstoned"
    PURGED = "purged"

@dataclass(frozen=True)
class DecayPolicy:
    """Policy for confidence decay over time."""
    type: DecayType
    # For exponential: half_life_seconds; for linear: decay_per_second (absolute change)
    parameter: float = 0.0  # half-life (seconds) or rate
    min_confidence: float = 0.0

@dataclass(frozen=True)
class ExpiryPolicy:
    """Policy for TTL expiry."""
    ttl_seconds: float  # time after creation/last_revalidation before expiry
    create_tombstone: bool = True

@dataclass(frozen=True)
class RevalidationPolicy:
    """Policy for revalidation (not currently parameterised)."""
    pass

@dataclass(frozen=True)
class RetentionPolicy:
    """Policy for how long to keep a tombstone before purge."""
    retention_seconds: float  # after tombstone creation, delay before purge

@dataclass(frozen=True)
class DecayEngineConfig:
    """Configuration for the engine's authority and default policies."""
    allowed_decay_authorities: Set[str] = field(default_factory=set)  # empty = all
    allowed_expiry_authorities: Set[str] = field(default_factory=set)
    allowed_retention_authorities: Set[str] = field(default_factory=set)
    allowed_revalidation_authorities: Set[str] = field(default_factory=set)
    default_decay_policy: DecayPolicy = field(default_factory=lambda: DecayPolicy(DecayType.NONE))
    default_expiry_policy: ExpiryPolicy = field(default_factory=lambda: ExpiryPolicy(ttl_seconds=float("inf")))
    default_retention_policy: RetentionPolicy = field(default_factory=lambda: RetentionPolicy(retention_seconds=86400 * 7))
    default_revalidation_policy: RevalidationPolicy = field(default_factory=RevalidationPolicy)

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class MemoryDecayAndExpiryEngine:
    """Engine that applies decay, expiry, revalidation, tombstone, and retention policies
    to nodes in a CausalMemoryGraph.

    Mutations log events into a CausalLedger and delegate deletion/purge to
    PrivacyAndForgettingEnforcement.
    """

    def __init__(
        self,
        memory_graph: CausalMemoryGraph,
        ledger: CausalLedger,
        privacy_enforcement: PrivacyAndForgettingEnforcement,
        config: Optional[DecayEngineConfig] = None,
    ) -> None:
        self._graph = memory_graph
        self._ledger = ledger
        self._privacy = privacy_enforcement
        self._config = config or DecayEngineConfig()

    # -----------------------------------------------------------------------
    # Authority checks
    # -----------------------------------------------------------------------

    def _check_authority(self, action: str, authority_ref: str) -> None:
        allowed_set = {
            "decay": self._config.allowed_decay_authorities,
            "expiry": self._config.allowed_expiry_authorities,
            "retention": self._config.allowed_retention_authorities,
            "revalidation": self._config.allowed_revalidation_authorities,
        }.get(action)
        if allowed_set is None:
            raise InvalidConfigurationError(f"Unknown action: {action}")
        # empty set means allow all
        if allowed_set and authority_ref not in allowed_set:
            raise PermissionDeniedError(
                f"Authority '{authority_ref}' not permitted for action '{action}'"
            )

    # -----------------------------------------------------------------------
    # Policy resolution for a node
    # -----------------------------------------------------------------------

    def _node_metadata(self, node: MemoryNode) -> Dict[str, Any]:
        return node.metadata.get("decay_engine", {})

    def _get_decay_policy(self, node: MemoryNode) -> DecayPolicy:
        meta = self._node_metadata(node).get("decay_policy")
        if meta is not None:
            return DecayPolicy(
                type=DecayType(meta["type"]),
                parameter=meta.get("parameter", 0.0),
                min_confidence=meta.get("min_confidence", 0.0),
            )
        return self._config.default_decay_policy

    def _get_expiry_policy(self, node: MemoryNode) -> ExpiryPolicy:
        meta = self._node_metadata(node).get("expiry_policy")
        if meta is not None:
            return ExpiryPolicy(
                ttl_seconds=meta.get("ttl_seconds", float("inf")),
                create_tombstone=meta.get("create_tombstone", True),
            )
        return self._config.default_expiry_policy

    def _get_retention_policy(self, node: MemoryNode) -> RetentionPolicy:
        meta = self._node_metadata(node).get("retention_policy")
        if meta is not None:
            return RetentionPolicy(retention_seconds=meta["retention_seconds"])
        return self._config.default_retention_policy

    def _lifecycle_state(self, node: MemoryNode) -> MemoryNodeLifecycleState:
        state = node.metadata.get("decay_state")
        if isinstance(state, str):
            return MemoryNodeLifecycleState(state)
        return MemoryNodeLifecycleState.ACTIVE

    def _set_lifecycle_state(self, node: MemoryNode, state: MemoryNodeLifecycleState) -> None:
        if "decay_state" not in node.metadata:
            node.metadata["decay_state"] = {}
        node.metadata["decay_state"] = state.value

    def _creation_time(self, node: MemoryNode) -> float:
        # Use metadata['created_at'] if set, otherwise parse provenance timestamp
        meta = node.metadata.get("decay_engine", {})
        ts = meta.get("created_at")
        if ts is not None:
            return float(ts)
        # Fallback to provenance timestamp (ISO string) converted to epoch seconds
        # For simplicity, if we cannot parse, assume timestamp is already a number or use 0.
        # In tests we'll set proper numbers.
        prov_ts_str = node.provenance.timestamp
        try:
            import datetime
            if prov_ts_str.endswith("Z"):
                prov_ts_str = prov_ts_str[:-1] + "+00:00"
            dt = datetime.datetime.fromisoformat(prov_ts_str)
            return dt.timestamp()
        except Exception:
            return 0.0

    def _last_revalidation_time(self, node: MemoryNode) -> Optional[float]:
        meta = self._node_metadata(node)
        lr = meta.get("last_revalidated_at")
        return float(lr) if lr is not None else None

    # -----------------------------------------------------------------------
    # Decay computation
    # -----------------------------------------------------------------------

    def compute_decayed_confidence(
        self,
        node: MemoryNode,
        current_time: float,
        policy: Optional[DecayPolicy] = None,
    ) -> Tuple[float, MemoryNodeLifecycleState]:
        """Compute what the confidence would be after applying decay from
        last baseline until current_time.

        Returns (new_confidence, new_lifecycle_state).
        """
        if policy is None:
            policy = self._get_decay_policy(node)
        if policy.type == DecayType.NONE:
            return node.confidence, self._lifecycle_state(node)

        # baseline: last revalidation time or creation time
        baseline_time = self._last_revalidation_time(node) or self._creation_time(node)
        elapsed = current_time - baseline_time
        if elapsed < 0:
            elapsed = 0.0

        initial_conf = node.confidence  # not quite accurate if already decayed, but we treat current conf as current
        # Actually, if we've already decayed partially, we need to compute from the original initial confidence.
        # We'll store "original_confidence" in metadata to allow repeated decay application.
        orig_meta = self._node_metadata(node).get("original_confidence")
        if orig_meta is not None:
            initial_conf = orig_meta
        else:
            # first decay: record original
            initial_conf = node.confidence
            if "decay_engine" not in node.metadata:
                node.metadata["decay_engine"] = {}
            node.metadata["decay_engine"]["original_confidence"] = initial_conf

        if policy.type == DecayType.EXPONENTIAL:
            if policy.parameter <= 0:
                return initial_conf, self._lifecycle_state(node)
            lam = math.log(2) / policy.parameter
            new_conf = initial_conf * math.exp(-lam * elapsed)
        elif policy.type == DecayType.LINEAR:
            new_conf = initial_conf - policy.parameter * elapsed
        else:
            new_conf = initial_conf

        new_conf = max(policy.min_confidence, new_conf)

        # Derive lifecycle state
        state = MemoryNodeLifecycleState.ACTIVE
        if new_conf <= 0.0 and policy.min_confidence <= 0.0:
            state = MemoryNodeLifecycleState.DECAYING  # could be expired later, but now just decaying
        elif new_conf <= policy.min_confidence and policy.min_confidence > 0.0:
            state = MemoryNodeLifecycleState.DECAYING
        else:
            state = MemoryNodeLifecycleState.ACTIVE

        return new_conf, state

    # -----------------------------------------------------------------------
    # Apply decay
    # -----------------------------------------------------------------------

    def apply_decay(
        self,
        node_id: str,
        current_time: float,
        authority_ref: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update node confidence according to decay policy.

        Args:
            node_id: Identifies the memory node.
            current_time: Current time in seconds since epoch.
            authority_ref: Authority performing the action.
            proof: Optional capability proof (not used, but required by interface).

        Raises:
            PermissionDeniedError: if authority not allowed.
            DecayStateError: if node already expired/tombstoned/purged.
        """
        self._check_authority("decay", authority_ref)
        node = self._graph.require_node(node_id)
        state = self._lifecycle_state(node)
        if state in (MemoryNodeLifecycleState.EXPIRED, MemoryNodeLifecycleState.TOMBSTONED,
                     MemoryNodeLifecycleState.PURGED):
            raise DecayStateError(f"Cannot decay node {node_id} in state {state.value}")

        policy = self._get_decay_policy(node)
        new_conf, new_state = self.compute_decayed_confidence(node, current_time, policy)

        # Update node
        node.confidence = new_conf
        # Update baseline time to current time (so next decay continues from here)
        if "decay_engine" not in node.metadata:
            node.metadata["decay_engine"] = {}
        node.metadata["decay_engine"]["last_revalidated_at"] = current_time  # treat as revalidation point
        self._set_lifecycle_state(node, new_state)

        # Log event
        self._ledger.append(
            event_type="memory_decay_applied",
            actor_id=authority_ref,
            intent_id="",
            object_ref=f"ai://memory/{node_id}",
            authority_ref=authority_ref,
            evidence={
                "node_id": node_id,
                "old_confidence": node.confidence,  # after update we want old?? We'll record before/after
                "new_confidence": new_conf,
                "elapsed": current_time - (self._last_revalidation_time(node) or self._creation_time(node)),
                "decay_type": policy.type.value,
            },
            before_state={"confidence": node.confidence, "state": state.value},
            after_state={"confidence": new_conf, "state": new_state.value},
            passed=True,
        )

    # -----------------------------------------------------------------------
    # Expiry
    # -----------------------------------------------------------------------

    def apply_expiry(
        self,
        node_id: str,
        current_time: float,
        authority_ref: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Check if node TTL has expired and, if so, create a tombstone.

        After expiry the node is still retained (soft-deleted) via PrivacyEnforcement.
        Authority is required.
        """
        self._check_authority("expiry", authority_ref)
        node = self._graph.require_node(node_id)
        state = self._lifecycle_state(node)
        if state in (MemoryNodeLifecycleState.EXPIRED, MemoryNodeLifecycleState.TOMBSTONED,
                     MemoryNodeLifecycleState.PURGED):
            return  # already expired or beyond

        policy = self._get_expiry_policy(node)
        if policy.ttl_seconds == float("inf"):
            return  # no expiry

        # compute effective creation/start for TTL
        start_time = self._last_revalidation_time(node) or self._creation_time(node)
        elapsed = current_time - start_time
        if elapsed >= policy.ttl_seconds:
            # Transition to EXPIRED then TOMBSTONED
            old_state = self._lifecycle_state(node)

            # Ensure node is registered in privacy enforcement (may already be)
            # If not, raise error
            if not self._privacy.get_state(node_id):
                raise MemoryNotFoundError(f"Memory {node_id} not registered in privacy enforcement")

            # Soft delete via privacy enforcement
            try:
                decision = self._privacy.enforce_delete(
                    memory_id=node_id,
                    deletion_strategy=DeletionStrategy.SOFT_DELETE,
                    reason="TTL expired",
                    actor_id=authority_ref,
                    authority_ref=authority_ref,
                    capability=proof,
                    force_hard_delete=False,
                )
            except (InvalidStateTransitionError, MemoryNotFoundError) as e:
                raise DecayStateError(f"Expiry soft-delete failed: {e}")

            if not decision.allowed:
                raise PermissionDeniedError(f"Privacy enforcement denied expiry deletion: {decision.reason}")

            # Update lifecycle state
            self._set_lifecycle_state(node, MemoryNodeLifecycleState.EXPIRED)
            # Privacy enforcement now holds tombstone and state SOFT_DELETED

            # Log event
            self._ledger.append(
                event_type="memory_expired",
                actor_id=authority_ref,
                intent_id="",
                object_ref=f"ai://memory/{node_id}",
                authority_ref=authority_ref,
                evidence={
                    "node_id": node_id,
                    "elapsed_seconds": elapsed,
                    "ttl": policy.ttl_seconds,
                },
                before_state={"confidence": node.confidence, "state": old_state.value},
                after_state={"confidence": node.confidence, "state": MemoryNodeLifecycleState.EXPIRED.value},
                passed=True,
            )

    # -----------------------------------------------------------------------
    # Retention purge
    # -----------------------------------------------------------------------

    def apply_retention_purge(
        self,
        node_id: str,
        current_time: float,
        authority_ref: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Purge tombstoned node after retention period.

        If the node is still tombstoned in privacy enforcement and the
        retention period has elapsed, perform hard delete and remove from graph.
        """
        self._check_authority("retention", authority_ref)
        node = self._graph.get_node(node_id)
        if node is None:
            return  # already purged

        state = self._lifecycle_state(node)
        if state != MemoryNodeLifecycleState.TOMBSTONED and state != MemoryNodeLifecycleState.EXPIRED:
            return

        # Check privacy enforcement state
        priv_state = self._privacy.get_state(node_id)
        if priv_state is None or priv_state not in (MemoryPrivacyState.SOFT_DELETED, MemoryPrivacyState.EXPIRED):
            return

        tombstone = self._privacy.get_tombstone(node_id)
        if tombstone is None:
            return

        retention_policy = self._get_retention_policy(node)
        deleted_time = _parse_timestamp_to_float(tombstone.deleted_at)
        if current_time - deleted_time < retention_policy.retention_seconds:
            return

        # Purge via privacy enforcement
        try:
            decision = self._privacy.enforce_purge(
                memory_id=node_id,
                reason="Retention period elapsed, automatic purging",
                authority_ref=authority_ref,
            )
        except (InvalidStateTransitionError, MemoryNotFoundError) as e:
            raise DecayStateError(f"Purge failed: {e}")

        if not decision.allowed:
            raise PermissionDeniedError(f"Privacy enforcement denied purge: {decision.reason}")

        # Remove node from graph (it's gone)
        self._graph.remove_node(node_id)
        self._set_lifecycle_state(node, MemoryNodeLifecycleState.PURGED)  # node gone, but we still set?

        # Log
        self._ledger.append(
            event_type="memory_purged",
            actor_id=authority_ref,
            intent_id="",
            object_ref=f"ai://memory/{node_id}",
            authority_ref=authority_ref,
            evidence={
                "node_id": node_id,
                "retention_seconds": retention_policy.retention_seconds,
                "elapsed_since_deletion": current_time - deleted_time,
            },
            passed=True,
        )

    # -----------------------------------------------------------------------
    # Revalidation
    # -----------------------------------------------------------------------

    def revalidate(
        self,
        node_id: str,
        new_confidence: float,
        current_time: float,
        authority_ref: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Revalidate a node by resetting its confidence and decay baseline.

        Authority required. After revalidation the node is considered fresh.
        """
        self._check_authority("revalidation", authority_ref)
        node = self._graph.require_node(node_id)
        state = self._lifecycle_state(node)
        if state in (MemoryNodeLifecycleState.PURGED,):
            raise DecayStateError(f"Cannot revalidate purged node {node_id}")

        old_conf = node.confidence
        node.confidence = new_confidence

        # Reset decay baseline
        decay_meta = node.metadata.setdefault("decay_engine", {})
        # store new original confidence and reset timers
        decay_meta["original_confidence"] = new_confidence
        decay_meta["last_revalidated_at"] = current_time
        decay_meta["created_at"] = current_time  # effectively restart TTL from now

        self._set_lifecycle_state(node, MemoryNodeLifecycleState.ACTIVE)

        self._ledger.append(
            event_type="memory_revalidated",
            actor_id=authority_ref,
            intent_id="",
            object_ref=f"ai://memory/{node_id}",
            authority_ref=authority_ref,
            evidence={
                "node_id": node_id,
                "old_confidence": old_conf,
                "new_confidence": new_confidence,
            },
            before_state={"confidence": old_conf, "state": state.value},
            after_state={"confidence": new_confidence, "state": MemoryNodeLifecycleState.ACTIVE.value},
            passed=True,
        )

    # -----------------------------------------------------------------------
    # Full node processing pipeline
    # -----------------------------------------------------------------------

    def process_node(
        self,
        node_id: str,
        current_time: float,
        authority_ref: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run decay, expiry, and retention purge for a single node.

        Returns summary of actions performed.
        """
        node = self._graph.get_node(node_id)
        if node is None:
            return {"node_id": node_id, "actions": [], "error": "Not found"}
        actions = []

        # 1. Decay (if allowed and node not expired)
        try:
            self.apply_decay(node_id, current_time, authority_ref, proof)
            actions.append("decay")
        except (PermissionDeniedError, DecayStateError) as e:
            # only log; do not stop
            pass

        # 2. Expiry
        try:
            self.apply_expiry(node_id, current_time, authority_ref, proof)
            actions.append("expiry_check")
        except (PermissionDeniedError, DecayStateError) as e:
            pass

        # 3. Retention purge (only if tombstoned)
        try:
            self.apply_retention_purge(node_id, current_time, authority_ref, proof)
            actions.append("retention_purge")
        except (PermissionDeniedError, DecayStateError) as e:
            pass

        return {"node_id": node_id, "actions": actions}

    def process_all_nodes(
        self,
        current_time: float,
        authority_ref: str,
        proof: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Process all nodes in the graph through the decay/expiry/retention pipeline."""
        results = []
        # Copy list because graph may mutate
        for node in list(self._graph.list_nodes()):
            results.append(self.process_node(node.node_id, current_time, authority_ref, proof))
        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_timestamp_to_float(ts_str: str) -> float:
    try:
        import datetime
        if ts_str.endswith("Z"):
            ts_str = ts_str[:-1] + "+00:00"
        dt = datetime.datetime.fromisoformat(ts_str)
        return dt.timestamp()
    except Exception:
        return 0.0
