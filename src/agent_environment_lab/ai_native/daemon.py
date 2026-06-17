"""
AIDaemon: local AI-native daemon facade.

Composes all AI-native stores into a single in-process daemon.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.namespace import NamespaceCatalog
from agent_environment_lab.ai_native.affordance_miner import AffordanceMiner


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class AIDaemon:
    """
    Local AI-native daemon facade.

    Composes all stores and provides a unified API for creating intents,
    capsules, grants, discovering affordances, ticking, and reporting status.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        signing_key: bytes | None = None,
    ) -> None:
        self._root = Path(root).resolve()
        self._data_dir = self._root / "data"
        self._data_dir.mkdir(parents=True, exist_ok=True)

        self._intents = IntentCellStore(str(self._data_dir / "intents.sqlite"))
        self._capsules = StateCapsuleStore(str(self._data_dir / "capsules.sqlite"))
        self._wallet = CapabilityWallet(
            str(self._data_dir / "wallet.sqlite"),
            signing_key=signing_key,
        )
        self._contracts = ContractStore(str(self._data_dir / "contracts.sqlite"))
        self._instruments = InstrumentRegistry(str(self._data_dir / "instruments.sqlite"))
        self._ledger = CausalLedger(str(self._data_dir / "ledger.sqlite"))
        self._namespace = NamespaceCatalog(str(self._data_dir / "namespace.sqlite"))
        self._miner = AffordanceMiner()

        self._started = False

    @property
    def intents(self) -> IntentCellStore:
        return self._intents

    @property
    def capsules(self) -> StateCapsuleStore:
        return self._capsules

    @property
    def wallet(self) -> CapabilityWallet:
        return self._wallet

    @property
    def contracts(self) -> ContractStore:
        return self._contracts

    @property
    def instruments(self) -> InstrumentRegistry:
        return self._instruments

    @property
    def ledger(self) -> CausalLedger:
        return self._ledger

    @property
    def namespace(self) -> NamespaceCatalog:
        return self._namespace

    @property
    def miner(self) -> AffordanceMiner:
        return self._miner

    def start(self) -> None:
        """Start the daemon (currently a no-op for in-process mode)."""
        self._started = True

    def stop(self) -> None:
        """Stop the daemon and close all stores."""
        self._started = False
        self._intents.close()
        self._capsules.close()
        self._wallet.close()
        self._contracts.close()
        self._instruments.close()
        self._ledger.close()
        self._namespace.close()

    def create_intent(
        self,
        owner: str,
        goal: str,
        budget: float | None = None,
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        """Create a new intent and register it in the namespace and ledger."""
        cell = self._intents.create(owner=owner, goal=goal, budget=budget, metadata=metadata)
        intent_id = cell.intent_id

        # Register namespace entry
        path = f"/intent/{intent_id}"
        self._namespace.register(
            path=path,
            object_type="intent",
            object_id=intent_id,
            title=goal[:80],
            metadata={"owner": owner, "goal": goal},
        )

        # Append ledger event
        self._ledger.append(
            event_type="intent.created",
            actor_id=owner,
            intent_id=intent_id,
            object_ref=path,
            authority_ref="self",
            evidence={"goal": goal, "budget": budget},
            metadata=metadata or {},
        )

        return {
            "intent_id": intent_id,
            "owner": owner,
            "goal": goal,
            "budget": budget,
            "status": cell.status,
            "created_at": cell.created_at,
        }

    def create_capsule(
        self,
        owner: str,
        title: str,
        intent_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        """Create a new state capsule and register it in the namespace and ledger."""
        capsule = self._capsules.create(
            owner=owner,
            title=title,
            metadata=metadata,
            intent_id=intent_id,
        )
        capsule_id = capsule.capsule_id

        # Register namespace entry
        path = f"/state/{capsule_id}"
        self._namespace.register(
            path=path,
            object_type="capsule",
            object_id=capsule_id,
            title=title[:80],
            metadata={"owner": owner, "intent_id": intent_id},
        )

        # Append ledger event
        self._ledger.append(
            event_type="capsule.created",
            actor_id=owner,
            intent_id=intent_id or "",
            object_ref=path,
            authority_ref="self",
            evidence={"title": title, "intent_id": intent_id},
            metadata=metadata or {},
        )

        return {
            "capsule_id": capsule_id,
            "owner": owner,
            "title": title,
            "intent_id": intent_id,
            "created_at": capsule.created_at,
        }

    def grant(
        self,
        intent_id: str,
        subject: str,
        adapter: str = "*",
        allowed_actions: tuple[str, ...] = ("*",),
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        """Issue a capability grant for an intent and register it in the namespace and ledger."""
        grant = self._wallet.issue_for_intent(
            intent_id=intent_id,
            subject=subject,
            adapter=adapter,
            allowed_actions=allowed_actions,
            metadata=metadata,
        )
        grant_id = grant.grant_id

        # Register namespace entry
        path = f"/cap/{grant_id}"
        self._namespace.register(
            path=path,
            object_type="grant",
            object_id=grant_id,
            title=f"grant for {subject} on intent {intent_id[:8]}",
            metadata={
                "intent_id": intent_id,
                "subject": subject,
                "adapter": adapter,
                "allowed_actions": list(allowed_actions),
            },
        )

        # Append ledger event
        self._ledger.append(
            event_type="grant.issued",
            actor_id=subject,
            intent_id=intent_id,
            object_ref=path,
            authority_ref=intent_id,
            evidence={
                "adapter": adapter,
                "allowed_actions": list(allowed_actions),
                "token_id": grant.token_id,
            },
            metadata=metadata or {},
        )

        return {
            "grant_id": grant_id,
            "intent_id": intent_id,
            "subject": subject,
            "adapter": adapter,
            "allowed_actions": list(allowed_actions),
            "token_id": grant.token_id,
            "expires_at": grant.expires_at,
        }

    def discover_affordances(
        self,
        root: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Discover affordances and record a ledger event."""
        affordances = self._miner.discover(root=root)
        count = len(affordances)

        # Append ledger event
        self._ledger.append(
            event_type="affordances.discovered",
            actor_id="daemon",
            intent_id="",
            object_ref="/affordances",
            authority_ref="self",
            evidence={"count": count, "root": str(root) if root else None},
        )

        result = []
        for aff in affordances:
            result.append({
                "affordance_id": aff.affordance_id,
                "name": aff.name,
                "kind": aff.kind,
                "command": aff.command,
                "reliability": aff.reliability,
                "risk": aff.risk,
            })
        return result

    def tick(
        self,
        intent_id: str | None = None,
    ) -> dict[str, Any]:
        """Perform a tick: report active intents, known affordances, and event count."""
        active_intents = self._intents.list_active()
        all_events = self._ledger.replay()
        event_count = len(all_events)

        result: dict[str, Any] = {
            "active_intent_count": len(active_intents),
            "event_count": event_count,
            "timestamp": _now_iso(),
        }

        if intent_id is not None:
            # Report on a specific intent
            cell = self._intents.get(intent_id)
            if cell is not None:
                result["intent"] = {
                    "intent_id": cell.intent_id,
                    "owner": cell.owner,
                    "goal": cell.goal,
                    "status": cell.status,
                    "budget": cell.budget,
                }
                intent_events = self._ledger.events_for_intent(intent_id)
                result["intent_event_count"] = len(intent_events)
            else:
                result["intent"] = None
                result["intent_event_count"] = 0

        # Append ledger event for the tick itself
        self._ledger.append(
            event_type="daemon.tick",
            actor_id="daemon",
            intent_id=intent_id or "",
            object_ref="/daemon/tick",
            authority_ref="self",
            evidence={
                "active_intent_count": len(active_intents),
                "event_count": event_count,
            },
        )

        return result

    def status(self) -> dict[str, Any]:
        """Return daemon status including store counts."""
        active_intents = self._intents.list_active()
        all_intents = self._intents.list()
        all_capsules = self._capsules.list()
        all_grants = self._wallet.list()
        all_contracts = self._contracts.list()
        all_instruments = self._instruments.list()
        all_events = self._ledger.replay()
        all_namespace = self._namespace.list()

        return {
            "started": self._started,
            "data_dir": str(self._data_dir),
            "stores": {
                "intents": {
                    "total": len(all_intents),
                    "active": len(active_intents),
                },
                "capsules": {
                    "total": len(all_capsules),
                },
                "grants": {
                    "total": len(all_grants),
                },
                "contracts": {
                    "total": len(all_contracts),
                },
                "instruments": {
                    "total": len(all_instruments),
                },
                "ledger": {
                    "total_events": len(all_events),
                },
                "namespace": {
                    "total_entries": len(all_namespace),
                },
            },
        }
