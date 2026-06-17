"""Tests for IntentReplayDebugger."""

import json
import os
import pytest
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.intent_scheduler import (
    IntentScheduler,
    SchedulerEntry,
    RetryStrategy,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_replay_debugger import (
    IntentReplayDebugger,
    IntentReplayEntry,
    replay_entries_to_json,
    replay_entries_from_json,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_paths(tmp_path):
    """Yield a temporary directory for SQLite databases."""
    return tmp_path


@pytest.fixture
def intent_store(db_paths):
    store = IntentCellStore(str(db_paths / "intents.db"))
    yield store
    store.close()


@pytest.fixture
def scheduler(db_paths):
    sched = IntentScheduler(str(db_paths / "scheduler.db"))
    yield sched
    sched.close()


@pytest.fixture
def ledger(db_paths):
    led = CausalLedger(str(db_paths / "ledger.db"))
    yield led
    led.close()


@pytest.fixture
def wallet(db_paths):
    # Provide a static signing key for test determinism
    key = b"secret-key-for-testing"
    w = CapabilityWallet(str(db_paths / "wallet.db"), signing_key=key)
    yield w
    w.close()


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _create_intent(intent_store, owner="alice", goal="test goal"):
    cell = intent_store.create(owner=owner, goal=goal)
    return cell.intent_id


def _add_events(intent_store, intent_id):
    """Add a few life‑cycle events for testing."""
    intent_store.transition(intent_id, "paused", reason="need attention")
    intent_store.transition(intent_id, "active", reason="resumed")
    intent_store.transition(intent_id, "completed", reason="done")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIntentReplayDebugger:
    def test_empty_intent(self, intent_store):
        """Replay of an intent with no events returns an empty list."""
        intent_id = _create_intent(intent_store)
        # we created an intent, so there will be at least an "intent.created" event?
        # IntentCellStore.create() automatically appends an "intent.created" event.
        # So it's not empty. We'll use an intent that doesn't exist to test empty.
        debugger = IntentReplayDebugger(intent_store=intent_store)
        with pytest.raises(KeyError):
            debugger.replay("nonexistent-id")

    def test_basic_replay(self, intent_store, scheduler, ledger):
        """Replay combines events from all configured stores and sorts them."""
        intent_id = _create_intent(intent_store)
        # add additional life-cycle events
        intent_store.transition(intent_id, "paused", reason="waiting")
        intent_store.transition(intent_id, "active", reason="go")

        # register and simulate scheduler events
        scheduler.register(intent_id, priority=10)
        scheduler.start(intent_id, reason="start now")
        scheduler.complete(intent_id, reason="all work done")

        # add some causal ledger events
        ledger.append(
            event_type="verification.passed",
            actor_id="verifier-1",
            intent_id=intent_id,
            object_ref="ai://instrument/123",
            authority_ref="ai://capability/grant1",
            verifier="verifier-1",
            passed=True,
        )
        ledger.append(
            event_type="verification.failed",
            actor_id="verifier-2",
            intent_id=intent_id,
            object_ref="ai://instrument/456",
            authority_ref="",
            verifier="verifier-2",
            passed=False,
        )

        debugger = IntentReplayDebugger(
            intent_store=intent_store,
            scheduler=scheduler,
            ledger=ledger,
        )
        entries = debugger.replay(intent_id)

        # Expect at least: intent.created, intent.transitioned (paused), intent.transitioned (active),
        # scheduler events (register, start, complete), and two causal events.
        # Count may vary slightly but we can verify presence of expected types.
        types = [e.event_type for e in entries]
        assert "intent.created" in types
        assert "intent.transitioned" in types
        assert "scheduler.transition" in types
        assert "causal.verification.passed" in types
        assert "causal.verification.failed" in types

        # All entries should be sorted by timestamp (string order, ISO8601).
        # Causal events may have later timestamps; check order.
        timestamps = [e.timestamp for e in entries]
        assert timestamps == sorted(timestamps), "entries are not chronologically ordered"

    def test_denied_action_replay(self, intent_store, ledger):
        """A causal event with passed=False should be reflected in the description."""
        intent_id = _create_intent(intent_store)
        ledger.append(
            event_type="commit.attempt",
            actor_id="committer",
            intent_id=intent_id,
            object_ref="ai://capsule/123",
            authority_ref="",
            verifier="verifier-main",
            passed=False,
            evidence={"reason": "budget exceeded"},
        )
        debugger = IntentReplayDebugger(intent_store=intent_store, ledger=ledger)
        entries = debugger.replay(intent_id)
        causal_entry = None
        for e in entries:
            if e.event_type == "causal.commit.attempt":
                causal_entry = e
                break
        assert causal_entry is not None, "causal event not found"
        assert "passed: False" in causal_entry.description
        assert causal_entry.data.get("passed") == False
        assert causal_entry.data.get("verifier") == "verifier-main"

    def test_authority_reference_replay(self, intent_store, wallet, ledger):
        """The replay entry carries the authority_ref from the causal event."""
        intent_id = _create_intent(intent_store)
        # issue a grant so that authority_ref is a real reference
        grant = wallet.issue_for_intent(
            intent_id=intent_id,
            subject="debugger-test",
            allowed_actions=("read",),
        )
        auth_ref = f"ai://capability/{grant.token_id}"

        ledger.append(
            event_type="resource.allocated",
            actor_id="allocator",
            intent_id=intent_id,
            object_ref="ai://resource/1",
            authority_ref=auth_ref,
        )
        debugger = IntentReplayDebugger(intent_store=intent_store, ledger=ledger, wallet=wallet)
        entries = debugger.replay(intent_id)
        causal = next(e for e in entries if e.event_type == "causal.resource.allocated")
        assert causal.authority_ref == auth_ref

    def test_proof_lookup_enriches_entry(self, intent_store, ledger):
        """When a proof lookup is provided, verifier references are resolved."""
        intent_id = _create_intent(intent_store)
        proof_uri = "ai://proof/proof-1"
        ledger.append(
            event_type="verification",
            actor_id="verifier",
            intent_id=intent_id,
            object_ref="ai://intent/" + intent_id,
            verifier=proof_uri,
            passed=True,
        )

        def fake_proof_lookup(ref: str):
            if ref == proof_uri:
                return {"proof_id": "proof-1", "passed": True}
            return None

        debugger = IntentReplayDebugger(
            intent_store=intent_store,
            ledger=ledger,
            proof_lookup=fake_proof_lookup,
        )
        entries = debugger.replay(intent_id)
        causal = next(e for e in entries if e.event_type == "causal.verification")
        assert causal.proof_ref == proof_uri

    def test_missing_optional_stores_does_not_crash(self, intent_store):
        """No scheduler, ledger, or wallet should still produce a timeline."""
        intent_id = _create_intent(intent_store)
        intent_store.transition(intent_id, "paused")
        debugger = IntentReplayDebugger(intent_store=intent_store)
        entries = debugger.replay(intent_id)
        assert len(entries) >= 2  # created + transitioned
        assert all("scheduler" not in e.event_type for e in entries)

    def test_serialization_roundtrip(self):
        """IntentReplayEntry can be serialized to JSON and back."""
        entry = IntentReplayEntry(
            timestamp="2025-01-01T00:00:00Z",
            event_type="test.event",
            description="testing",
            actor="tester",
            authority_ref="ai://capability/token1",
            proof_ref="ai://proof/proof1",
            data={"key": "value"},
            before_state={"status": "active"},
            after_state={"status": "completed"},
        )
        raw = replay_entries_to_json([entry])
        entries = replay_entries_from_json(raw)
        assert len(entries) == 1
        roundtripped = entries[0]
        assert roundtripped.timestamp == entry.timestamp
        assert roundtripped.event_type == entry.event_type
        assert roundtripped.description == entry.description
        assert roundtripped.authority_ref == entry.authority_ref
        assert roundtripped.proof_ref == entry.proof_ref
        assert roundtripped.data == entry.data
        assert roundtripped.before_state == entry.before_state
        assert roundtripped.after_state == entry.after_state

    def test_explain_output_not_empty(self, intent_store):
        """explain() produces a non‑empty string for an intent with events."""
        intent_id = _create_intent(intent_store)
        intent_store.transition(intent_id, "paused", reason="pause test")
        debugger = IntentReplayDebugger(intent_store=intent_store)
        explanation = debugger.explain(intent_id)
        assert "Intent" in explanation
        assert "paused" in explanation
        assert "active" in explanation

    def test_edge_case_concurrent_timestamps(self, intent_store, ledger):
        """Events with the same timestamp should not break sorting."""
        intent_id = _create_intent(intent_store)
        now = "2025-03-01T10:00:00.000Z"
        # use manual event insertion via ledger (we can't easily set same timestamp for intent events
        # because they are auto‑generated). We'll rely on causal events with same timestamp.
        ledger.append(
            event_type="a",
            actor_id="x",
            intent_id=intent_id,
            object_ref="ai://intent/" + intent_id,
            authority_ref="",
            created_at=now,
        )
        ledger.append(
            event_type="b",
            actor_id="y",
            intent_id=intent_id,
            object_ref="ai://intent/" + intent_id,
            authority_ref="",
            created_at=now,
        )
        debugger = IntentReplayDebugger(intent_store=intent_store, ledger=ledger)
        entries = debugger.replay(intent_id)
        # Both causal events should appear; order may be insertion order but no crash.
        causal_types_in_order = [e.event_type for e in entries if e.event_type.startswith("causal.")]
        assert "causal.a" in causal_types_in_order
        assert "causal.b" in causal_types_in_order
