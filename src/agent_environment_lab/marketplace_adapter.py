"""
Marketplace adapter for multi-agent coordination.

Unlike other adapters (CRM, Gmail, etc.) that each agent polls
independently, the marketplace is a SHARED state layer: two agents
look at the same pool of entities but see different subsets based
on role.

Architecture:
  - MarketplaceStore  — single source of truth for all marketplace
    entities. Append-only transaction log. Version counter prevents
    lost updates.
  - MarketplaceAdapter — one instance per agent, all point at the
    same MarketplaceStore. poll() filters by role (buyer/seller).
    commit() applies actions to the shared store.

The store is in-process for Phase 2. Phase 5 will swap it out for
on-chain storage where relevant (escrow contract is the shared
truth for financial state).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any
from copy import deepcopy

from agent_environment_lab.models import Action, Entity


@dataclass
class MarketplaceStore:
    """Thread-safe shared state for marketplace entities.

    Both buyer and seller adapters hold a reference to the same store.
    All reads/writes go through the store's lock.
    """
    entities: dict[str, Entity] = field(default_factory=dict)
    transaction_log: list[str] = field(default_factory=list)
    version: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self) -> dict[str, Entity]:
        """Return a deep copy of current entities. Thread-safe."""
        with self._lock:
            return {eid: deepcopy(e) for eid, e in self.entities.items()}

    def apply_effect(self, entity_updates: dict[str, Entity], log_entries: list[str]) -> None:
        """Apply a set of entity changes atomically."""
        with self._lock:
            for eid, entity in entity_updates.items():
                self.entities[eid] = entity
            self.transaction_log.extend(log_entries)
            self.version += 1

    def replay_log(self) -> list[str]:
        """Return the full transaction log."""
        with self._lock:
            return list(self.transaction_log)


# --- Role filtering ---
# Different roles see different subsets of the marketplace.

def _filter_for_buyer(entities: dict[str, Entity], agent_id: str) -> list[Entity]:
    """What a buyer sees: their own task_needs, their posted jobs,
    proposals on their jobs, contracts where they're the buyer,
    deliverables on their contracts, all reputation entities.
    """
    out: list[Entity] = []
    my_job_ids = {
        e.entity_id for e in entities.values()
        if e.entity_type == "job" and e.attrs.get("poster_agent_id") == agent_id
    }
    my_contract_ids = {
        e.entity_id for e in entities.values()
        if e.entity_type == "contract" and e.attrs.get("buyer_agent_id") == agent_id
    }

    for e in entities.values():
        et = e.entity_type
        # Own task_needs
        if et == "task_need" and e.attrs.get("agent_id") == agent_id:
            out.append(e)
        # Own jobs
        elif et == "job" and e.attrs.get("poster_agent_id") == agent_id:
            out.append(e)
        # Proposals on own jobs
        elif et == "proposal" and e.attrs.get("job_id") in my_job_ids:
            out.append(e)
        # Own contracts
        elif et == "contract" and e.attrs.get("buyer_agent_id") == agent_id:
            out.append(e)
        # Deliverables on own contracts
        elif et == "deliverable" and e.attrs.get("contract_id") in my_contract_ids:
            out.append(e)
        # All reputation entities (public info)
        elif et == "reputation":
            out.append(e)
        # Disputes on own contracts
        elif et == "dispute" and e.attrs.get("contract_id") in my_contract_ids:
            out.append(e)
    return out


def _filter_for_seller(entities: dict[str, Entity], agent_id: str, capabilities: list[str]) -> list[Entity]:
    """What a seller sees: open jobs matching their capabilities,
    their own proposals, contracts where they're the seller,
    all reputation entities.
    """
    out: list[Entity] = []
    my_proposal_ids = {
        e.entity_id for e in entities.values()
        if e.entity_type == "proposal" and e.attrs.get("proposer_agent_id") == agent_id
    }
    my_contract_ids = {
        e.entity_id for e in entities.values()
        if e.entity_type == "contract" and e.attrs.get("seller_agent_id") == agent_id
    }
    my_job_ids_via_proposals = {
        e.attrs.get("job_id") for e in entities.values()
        if e.entity_type == "proposal" and e.attrs.get("proposer_agent_id") == agent_id
    }

    capability_set = set(capabilities or [])

    for e in entities.values():
        et = e.entity_type
        if et == "job":
            status = e.attrs.get("status")
            poster = e.attrs.get("poster_agent_id")
            required = set(e.attrs.get("required_capabilities", []) or [])
            # Don't see own jobs
            if poster == agent_id:
                continue
            # See if: open AND capabilities match, OR already proposed on it
            if status == "open" and (not required or required & capability_set):
                out.append(e)
            elif e.entity_id in my_job_ids_via_proposals:
                out.append(e)
        elif et == "proposal" and e.attrs.get("proposer_agent_id") == agent_id:
            out.append(e)
        elif et == "contract" and e.attrs.get("seller_agent_id") == agent_id:
            out.append(e)
        elif et == "deliverable" and e.attrs.get("contract_id") in my_contract_ids:
            out.append(e)
        elif et == "reputation":
            out.append(e)
        elif et == "dispute" and e.attrs.get("contract_id") in my_contract_ids:
            out.append(e)
    return out


# --- The adapter ---

class MarketplaceAdapter:
    """One instance per agent, all pointing at the same MarketplaceStore.

    The role ("buyer" or "seller") determines which entities are visible
    via poll(). Commits apply to the shared store.
    """

    def __init__(
        self,
        store: MarketplaceStore,
        agent_id: str,
        role: str,
        capabilities: list[str] | None = None,
    ) -> None:
        if role not in ("buyer", "seller"):
            raise ValueError(f"role must be 'buyer' or 'seller', got {role!r}")
        self.name = f"marketplace_{role}_{agent_id}"
        self._store = store
        self._agent_id = agent_id
        self._role = role
        self._capabilities = capabilities or []

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def role(self) -> str:
        return self._role

    def poll(self) -> list[Entity]:
        """Return the role-filtered view of the shared store.

        Marks entities as `incoming=True` if they represent work this
        agent needs to act on — so the PersistentRuntime tracks them
        as pending work. This is how the standard runtime queue-
        management works across all adapters.

        Also injects a `_self` entity so the planner knows who it is
        (used by action schemas to avoid self-dealing, etc.).
        """
        snapshot = self._store.snapshot()
        if self._role == "buyer":
            entities = _filter_for_buyer(snapshot, self._agent_id)
        else:
            entities = _filter_for_seller(snapshot, self._agent_id, self._capabilities)

        # Mark entities as "incoming" if they currently represent pending
        # work for this agent. EXPLICITLY unset incoming when work is done
        # so the runtime's attr-diff picks up the state change — otherwise
        # stale incoming=True keeps entities out of the planner's context.
        enriched: list[Entity] = []
        for e in entities:
            marked = deepcopy(e)
            marked.attrs["incoming"] = self._is_pending_work(marked)
            enriched.append(marked)

        # Inject self-identity (not marked incoming)
        self_entity = Entity(
            entity_id="_self",
            entity_type="agent",
            attrs={
                "agent_id": self._agent_id,
                "role": self._role,
                "capabilities": self._capabilities,
            },
        )
        enriched.append(self_entity)
        return enriched

    def _is_pending_work(self, entity: Entity) -> bool:
        """Whether an entity represents pending work for this agent.

        Buyer sees as pending:
          - Unposted task_need (they need to post it)
          - Submitted proposals on their jobs (they need to accept/reject)
          - Pending-escrow contracts (they need to escrow)
          - Pending-verification deliverables on their contracts
          - Verified contracts (they need to release payment)
          - Completed contracts not yet rated

        Seller sees as pending:
          - Open jobs matching capabilities (they can submit a proposal)
          - Active contracts where they haven't delivered yet
        """
        et = entity.entity_type
        attrs = entity.attrs

        if self._role == "buyer":
            if et == "task_need" and not attrs.get("posted"):
                return True
            if et == "proposal" and attrs.get("status") == "submitted":
                return True
            if et == "contract":
                status = attrs.get("status")
                if status in ("pending_escrow", "verified"):
                    return True
                if status == "completed" and not attrs.get("rated"):
                    return True
                # Disputed contract needs refund action
                if status == "disputed" and not attrs.get("refund_tx_hash"):
                    return True
            if et == "deliverable" and attrs.get("verification_status") == "pending":
                return True
        else:  # seller
            if et == "job" and attrs.get("status") == "open":
                return True
            if et == "contract" and attrs.get("status") == "active":
                return True
        return False

    def commit(self, actions: list[Action]) -> list[str]:
        """Apply approved actions to the shared store.

        Uses the marketplace ActionRegistry to compute effects. This
        ensures both agents' commits go through the same logic as the
        simulator — the single source of truth for state transitions.

        Includes verification domain actions (request_revision) since
        those also mutate marketplace entities and the adapter is the
        write-through path.
        """
        from agent_environment_lab.action_def import ActionRegistry
        from agent_environment_lab.simulator import WorldState
        from agent_environment_lab.domains.marketplace.actions import marketplace_definitions
        from agent_environment_lab.domains.marketplace.verification import verification_definitions

        registry = ActionRegistry()
        registry.register_all(marketplace_definitions())
        registry.register_all(verification_definitions())

        # Build a WorldState from current shared store + self entity
        snapshot = self._store.snapshot()
        self_entity = Entity(
            entity_id="_self",
            entity_type="agent",
            attrs={"agent_id": self._agent_id, "role": self._role},
        )
        entity_list = list(snapshot.values()) + [self_entity]
        world = WorldState(entity_list)
        world._registry = registry

        # Apply each action
        committed: list[str] = []
        for action in actions:
            try:
                world.apply(action)
                committed.append(f"{self.name}:{action.kind}:{action.target_id}")
            except Exception as exc:  # noqa: BLE001
                committed.append(f"{self.name}:FAILED:{action.kind}:{exc}")

        # Compute what changed and write to the shared store
        updates: dict[str, Entity] = {}
        for eid, e in world.entities.items():
            if eid == "_self":
                continue
            # New or modified — write back
            existing = snapshot.get(eid)
            if existing is None or existing.attrs != e.attrs or existing.entity_type != e.entity_type:
                updates[eid] = e

        log_entries = [f"v{self._store.version + 1}|{self.name}|{line}" for line in world.events]
        self._store.apply_effect(updates, log_entries)
        return committed

    def action_definitions(self) -> list:
        """Only contribute the actions this agent's role uses.

        Buyers don't need submit_proposal / deliver_work.
        Sellers don't need post_job / accept_proposal / verify / release / rate.

        This is a role-partitioned view — prevents the planner from
        generating nonsensical actions for this agent's role.
        """
        from agent_environment_lab.domains.marketplace.actions import marketplace_definitions

        buyer_kinds = {
            "post_job", "accept_proposal", "reject_proposal",
            "escrow_payment", "verify_deliverable", "release_payment",
            "open_dispute", "rate_agent",
        }
        seller_kinds = {
            "submit_proposal", "deliver_work", "open_dispute",
        }
        allowed = buyer_kinds if self._role == "buyer" else seller_kinds
        return [d for d in marketplace_definitions() if d.kind in allowed]

    def policy_rules(self) -> list[tuple[Any, Any]]:
        """Both roles use the same policy suite (safety is universal)."""
        from agent_environment_lab.domains.marketplace.policies import marketplace_policies
        return marketplace_policies()
