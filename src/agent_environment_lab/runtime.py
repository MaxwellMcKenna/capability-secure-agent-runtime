"""
Persistent runtime for the agent environment.

A long-running process that:
1. Holds WorldState in memory (rebuilt from event log on startup)
2. Polls adapters on a configurable interval
3. Diffs incoming entities against known state
4. Triggers planning cycles when new/changed items arrive
5. Stages or auto-commits winning plans based on policy gates
6. Logs everything to the event store for replay and debugging

This is the bridge from "batch evaluation harness" to "always-on environment."
"""
from __future__ import annotations

import asyncio
import logging
import signal
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agent_environment_lab.action_def import ActionRegistry
from agent_environment_lab.adapters import Adapter
from agent_environment_lab.capabilities import CapabilityGate, Decision
from agent_environment_lab.event_store import EventStore, now_iso
from agent_environment_lab.identity import IdentityResolver
from agent_environment_lab.policy_registry import PolicyRegistry, build_default_registry
from agent_environment_lab.learning import (
    Outcome, WeightProfile, load_profile, save_profile, update_weights,
)
from agent_environment_lab.models import Action, Entity, Plan, SimulationResult
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import WorldState, simulate_plan

logger = logging.getLogger("runtime")


@dataclass
class AdapterConfig:
    adapter: Adapter
    poll_interval: float = 10.0  # seconds between polls


@dataclass
class StagedDecision:
    """A planning cycle result waiting for review or auto-commit."""
    cycle_id: str
    trigger_ids: list[str]
    winner: Plan
    result: SimulationResult
    adapter_name: str
    ts: str = field(default_factory=now_iso)
    committed: bool = False


@dataclass
class RuntimeStats:
    polls: int = 0
    entities_seen: int = 0
    cycles_run: int = 0
    plans_committed: int = 0
    uptime_start: str = field(default_factory=now_iso)


class PersistentRuntime:
    """
    The persistent environment runtime.

    Holds world state in memory, polls adapters, plans continuously,
    and persists all state changes to the event store.
    """

    def __init__(
        self,
        event_store: EventStore,
        adapters: list[AdapterConfig],
        auto_commit_threshold: float = 15.0,
        max_staged: int = 50,
        weight_profile_path: Path | None = None,
        capability_gate: CapabilityGate | None = None,
        default_capability_id: str | None = None,
    ) -> None:
        self._store = event_store
        self._adapters = adapters
        self._auto_commit_threshold = auto_commit_threshold
        self._max_staged = max_staged
        self._gate = capability_gate
        # If set, the runtime stamps this token onto any action that doesn't
        # already carry one, before authorization. The gate then decides.
        self._default_capability_id = default_capability_id

        # Learning loop: weight profile
        self._weight_path = weight_profile_path or (event_store.path.parent / "weights.json")
        self._weights = load_profile(self._weight_path)

        # Build action registry from adapter contributions
        self._action_registry = ActionRegistry()
        for config in adapters:
            try:
                defns = config.adapter.action_definitions()
                self._action_registry.register_all(defns)
            except (AttributeError, TypeError):
                pass  # adapter doesn't contribute actions
        if len(self._action_registry) > 0:
            logger.info("Action registry: %d definitions from adapters", len(self._action_registry))

        # Build policy registry from adapter contributions + core policies
        self._policy_registry = build_default_registry()
        for config in adapters:
            try:
                rules = config.adapter.policy_rules()
                self._policy_registry.register_all(rules)
            except (AttributeError, TypeError):
                pass
        logger.info("Policy registry: %d rules", len(self._policy_registry))

        # In-memory state
        self._entities: dict[str, Entity] = {}
        self._entity_sources: dict[str, str] = {}  # entity_id → adapter name
        self._pending: set[str] = set()  # entity IDs awaiting planning
        self._processed: set[str] = set()  # entity IDs already planned for
        self._staged: list[StagedDecision] = []
        self._all_decisions: dict[str, StagedDecision] = {}  # cycle_id → decision (for outcome tracking)
        self._resolver = IdentityResolver()
        self._stats = RuntimeStats()
        self._running = False
        self._cycle_counter = 0

    def rebuild_from_log(self) -> None:
        """Replay event log to reconstruct in-memory state."""
        events = self._store.replay()
        logger.info("Replaying %d events from log", len(events))

        for event in events:
            if event.kind == "entity_arrived":
                data = event.data
                entity = Entity(
                    entity_id=data["entity_id"],
                    entity_type=data["entity_type"],
                    attrs=data["attrs"],
                )
                self._entities[entity.entity_id] = entity
                self._entity_sources[entity.entity_id] = data.get("source", "unknown")

            elif event.kind == "entity_updated":
                data = event.data
                entity = self._entities.get(data["entity_id"])
                if entity:
                    entity.attrs.update(data["changed_attrs"])

            elif event.kind == "cycle_completed":
                data = event.data
                for trigger_id in data.get("trigger_ids", []):
                    self._processed.add(trigger_id)
                    self._pending.discard(trigger_id)

            elif event.kind == "plan_committed":
                pass  # commit is terminal, no state to rebuild

        # Any entity that arrived but was never planned for is still pending
        self._pending = {
            eid for eid in self._entities
            if eid not in self._processed
            and self._entities[eid].attrs.get("incoming")
        }

        logger.info(
            "Rebuilt state: %d entities, %d pending, %d processed",
            len(self._entities), len(self._pending), len(self._processed),
        )

    def poll_adapter(self, config: AdapterConfig) -> list[str]:
        """
        Poll a single adapter and diff against known state.
        Returns list of new/changed entity IDs.
        """
        adapter = config.adapter
        try:
            fresh_entities = adapter.poll()
        except Exception:
            logger.exception("Poll failed for adapter %s", adapter.name)
            return []

        changed_ids: list[str] = []
        self._stats.polls += 1

        for entity in fresh_entities:
            existing = self._entities.get(entity.entity_id)

            if existing is None:
                # New entity — resolve identity before storing
                stored = deepcopy(entity)
                person = self._resolver.resolve(stored)
                self._resolver.enrich_entity(stored)
                self._entities[stored.entity_id] = stored
                self._entity_sources[stored.entity_id] = adapter.name
                self._store.entity_arrived(
                    stored.entity_id, stored.entity_type, stored.attrs, adapter.name,
                )
                if stored.attrs.get("incoming"):
                    self._pending.add(stored.entity_id)
                changed_ids.append(stored.entity_id)
                self._stats.entities_seen += 1
                person_info = f" → {person.person_id} ({person.canonical_name})" if person else ""
                logger.info("New entity: %s (%s) from %s%s", stored.entity_id, stored.entity_type, adapter.name, person_info)

            else:
                # Check for changes
                diff = _attr_diff(existing.attrs, entity.attrs)
                if diff:
                    existing.attrs.update(diff)
                    self._store.entity_updated(entity.entity_id, diff, adapter.name)
                    changed_ids.append(entity.entity_id)
                    logger.info("Updated entity: %s (%d attrs changed)", entity.entity_id, len(diff))

        return changed_ids

    def run_planning_cycle(self) -> list[StagedDecision]:
        """
        Run planning cycles for pending entities.

        Plans per-item to keep the BFS tractable: each incoming item gets
        its own planning cycle with all non-incoming entities as context
        (meetings for conflict detection, etc.). Items from the same person
        are batched together so the planner can reason across them.

        Returns list of StagedDecisions produced.
        """
        if not self._pending:
            return []

        # Group pending items by person (identity resolution makes this useful)
        batches: list[list[str]] = []
        person_batches: dict[str, list[str]] = {}
        no_person: list[str] = []

        for eid in sorted(self._pending):
            entity = self._entities.get(eid)
            if not entity:
                continue
            person_id = entity.attrs.get("_person_id")
            if person_id:
                person_batches.setdefault(person_id, []).append(eid)
            else:
                no_person.append(eid)

        # Each person's items form one batch, unbatched items go solo
        for group in person_batches.values():
            batches.append(group)
        for eid in no_person:
            batches.append([eid])

        # Context entities: everything that's not incoming (meetings, etc.)
        context_entities = [
            deepcopy(e) for e in self._entities.values()
            if not e.attrs.get("incoming")
        ]

        decisions: list[StagedDecision] = []

        for batch in batches:
            # Build entity list: this batch's items + context
            batch_entities = [deepcopy(self._entities[eid]) for eid in batch if eid in self._entities]
            plan_entities = batch_entities + context_entities

            # Scale search depth with batch size: each item needs ~2 actions
            # (note/task + triage), so depth = max(3, 2 * batch_size)
            depth = max(3, 2 * len(batch))
            # Use registry if we have action definitions, otherwise legacy path
            reg = self._action_registry if len(self._action_registry) > 0 else None
            logger.info("Planning for batch: %s (depth=%d, registry=%s)", batch, depth, reg is not None)

            plans = generate_candidate_plans(plan_entities, max_depth=depth, registry=reg)
            if not plans:
                logger.warning("No candidate plans for batch %s", batch)
                continue

            weight_profile = self._weights.weights if self._weights.weights else None
            pol_reg = self._policy_registry if len(self._policy_registry) > 0 else None
            scored = [(plan, simulate_plan(plan_entities, plan, weight_profile=weight_profile, registry=reg, policy_registry=pol_reg)) for plan in plans]
            scored.sort(key=lambda item: (-item[1].total_score, len(item[0].actions), item[0].name))

            winner_plan, winner_result = scored[0]
            self._cycle_counter += 1
            cycle_id = f"cycle_{self._cycle_counter:04d}"

            auto_commit = winner_result.total_score >= self._auto_commit_threshold

            self._store.cycle_completed(
                trigger_ids=batch,
                plans_scored=len(scored),
                winner_name=winner_plan.name,
                winner_score=winner_result.total_score,
                winner_actions=[
                    {"kind": a.kind, "target_id": a.target_id, "params": a.params}
                    for a in winner_plan.actions
                ],
                verifier_breakdown=[
                    {
                        "name": v.name,
                        "applicable": v.applicable,
                        "passed": v.passed,
                        "score_delta": v.score_delta,
                    }
                    for v in winner_result.verifier_results
                ],
                auto_committed=auto_commit,
            )

            for trigger_id in batch:
                self._processed.add(trigger_id)
                self._pending.discard(trigger_id)

            self._stats.cycles_run += 1

            decision = StagedDecision(
                cycle_id=cycle_id,
                trigger_ids=batch,
                winner=winner_plan,
                result=winner_result,
                adapter_name=self._adapter_for_triggers(batch),
            )

            logger.info(
                "Cycle %s: %d plans scored, winner=%s (%.1f), auto_commit=%s",
                cycle_id, len(scored), winner_plan.name, winner_result.total_score, auto_commit,
            )

            self._all_decisions[cycle_id] = decision

            if auto_commit:
                self.commit_decision(decision)
            else:
                self._staged.append(decision)
                if len(self._staged) > self._max_staged:
                    self._staged = self._staged[-self._max_staged:]
                logger.info("Decision staged for review: %s (score %.1f < threshold %.1f)",
                            cycle_id, winner_result.total_score, self._auto_commit_threshold)

            decisions.append(decision)

        return decisions

    def commit_decision(self, decision: StagedDecision) -> list[str]:
        """
        Commit a staged decision to the external system.

        If a CapabilityGate is configured, every action in the winning plan
        is authorized first. The plan is committed only if all actions pass.
        Denial is all-or-nothing; partial commits are forbidden.
        """
        adapter = self._find_adapter(decision.adapter_name)
        if adapter is None:
            logger.error("No adapter found: %s", decision.adapter_name)
            return []

        # Capability gate (optional, but the v4 thesis depends on it)
        if self._gate is not None:
            # Stamp the default token onto unbound actions so the gate has something to check.
            for action in decision.winner.actions:
                if action.capability_id is None and self._default_capability_id is not None:
                    action.capability_id = self._default_capability_id

            allowed, decisions = self._gate.authorize_plan(
                decision.winner.actions,
                decision.adapter_name,
                self._action_registry if len(self._action_registry) > 0 else None,
            )

            decision_payload = [d.to_dict() for d in decisions]

            if not allowed:
                denied = [d for d in decisions if not d.allowed]
                summary = "; ".join(
                    f"{d.action_kind}({d.action_target}): {d.reason}" for d in denied
                )
                self._store.capability_denied(
                    cycle_id=decision.cycle_id,
                    plan_name=decision.winner.name,
                    adapter=decision.adapter_name,
                    decisions=decision_payload,
                    denial_summary=summary,
                )
                logger.warning(
                    "Capability gate DENIED %s (%d/%d actions blocked): %s",
                    decision.cycle_id,
                    len(denied),
                    len(decisions),
                    summary,
                )
                return []

            self._store.capability_granted(
                cycle_id=decision.cycle_id,
                plan_name=decision.winner.name,
                adapter=decision.adapter_name,
                decisions=decision_payload,
            )
            logger.info(
                "Capability gate authorized %s (%d actions)",
                decision.cycle_id, len(decisions),
            )

        committed = adapter.commit(decision.winner.actions)
        decision.committed = True

        self._store.plan_committed(
            plan_name=decision.winner.name,
            committed_actions=committed,
            adapter=decision.adapter_name,
        )

        self._stats.plans_committed += 1
        logger.info("Committed %s via %s: %s", decision.cycle_id, decision.adapter_name, committed)
        return committed

    def review_staged(self) -> list[StagedDecision]:
        """Return all uncommitted staged decisions for human review."""
        return [d for d in self._staged if not d.committed]

    def approve_staged(self, cycle_id: str) -> list[str] | None:
        """Approve and commit a staged decision by cycle ID."""
        for decision in self._staged:
            if decision.cycle_id == cycle_id and not decision.committed:
                return self.commit_decision(decision)
        return None

    def observe_outcome(self, cycle_id: str, outcome_type: str, detail: str = "") -> bool:
        """
        Record an outcome for a committed decision and update policy weights.

        outcome_type: success, bounce, no_response, human_override, timeout, etc.
        """
        decision = self._all_decisions.get(cycle_id)

        if decision is None:
            logger.warning("No decision found for cycle %s", cycle_id)
            return False

        verifier_snapshot = [
            {
                "name": v.name,
                "applicable": v.applicable,
                "passed": v.passed,
                "score_delta": v.score_delta,
            }
            for v in decision.result.verifier_results
        ]

        outcome = Outcome(
            cycle_id=cycle_id,
            outcome_type=outcome_type,
            detail=detail,
            verifier_snapshot=verifier_snapshot,
        )

        update_weights(self._weights, outcome)
        save_profile(self._weights, self._weight_path)

        logger.info(
            "Outcome observed: %s → %s (weights v%d, %d adjustments)",
            cycle_id, outcome_type, self._weights.version,
            len(self._weights.history[-1]["adjustments"]) if self._weights.history else 0,
        )
        return True

    def reject_staged(self, cycle_id: str) -> bool:
        """Remove a staged decision without committing."""
        for i, decision in enumerate(self._staged):
            if decision.cycle_id == cycle_id and not decision.committed:
                self._staged.pop(i)
                logger.info("Rejected staged decision: %s", cycle_id)
                return True
        return False

    async def run(self) -> None:
        """
        Main event loop. Polls adapters and plans continuously.

        Runs until stop() is called or a signal is received.
        """
        self.rebuild_from_log()
        self._running = True
        logger.info(
            "Runtime started with %d adapter(s), auto-commit threshold=%.1f",
            len(self._adapters), self._auto_commit_threshold,
        )

        # Set up signal handling for graceful shutdown
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.stop)

        # Create polling tasks for each adapter
        tasks = [
            asyncio.create_task(self._poll_loop(config))
            for config in self._adapters
        ]

        # Planning loop runs separately
        tasks.append(asyncio.create_task(self._planning_loop()))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Runtime shutting down")

    async def _poll_loop(self, config: AdapterConfig) -> None:
        """Poll a single adapter on its configured interval."""
        while self._running:
            self.poll_adapter(config)
            await asyncio.sleep(config.poll_interval)

    async def _planning_loop(self) -> None:
        """Check for pending items and run planning cycles."""
        while self._running:
            if self._pending:
                self.run_planning_cycle()  # plans per-item, returns list
            await asyncio.sleep(1.0)  # check every second

    def stop(self) -> None:
        """Signal the runtime to stop."""
        logger.info("Stop requested")
        self._running = False

    def run_once(self) -> dict[str, Any]:
        """
        Synchronous single tick: poll all adapters, run one planning cycle.
        Useful for testing and scripting without asyncio.
        """
        all_changed: list[str] = []
        for config in self._adapters:
            changed = self.poll_adapter(config)
            all_changed.extend(changed)

        decisions = self.run_planning_cycle()
        return {
            "changed_ids": all_changed,
            "decisions": decisions,
            "stats": self._stats,
            "pending": sorted(self._pending),
            "staged": self.review_staged(),
            "persons": self._resolver.to_dict(),
            "weights": self._weights.to_dict(),
        }

    @property
    def stats(self) -> RuntimeStats:
        return self._stats

    @property
    def entities(self) -> dict[str, Entity]:
        return self._entities

    @property
    def pending(self) -> set[str]:
        return self._pending

    @property
    def resolver(self) -> IdentityResolver:
        return self._resolver

    def _adapter_for_triggers(self, trigger_ids: list[str]) -> str:
        """Determine which adapter owns the trigger entities."""
        for tid in trigger_ids:
            source = self._entity_sources.get(tid)
            if source:
                return source
        return self._adapters[0].adapter.name if self._adapters else "unknown"

    def _find_adapter(self, name: str) -> Adapter | None:
        for config in self._adapters:
            if config.adapter.name == name:
                return config.adapter
        return None


def _attr_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Return attrs that changed between old and new."""
    diff: dict[str, Any] = {}
    for key, value in new.items():
        if key not in old or old[key] != value:
            diff[key] = value
    return diff
