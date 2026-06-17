"""
Tests for the substrate object lifecycle module.
"""

from __future__ import annotations

import tempfile
import os
from pathlib import Path
from typing import Optional

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.substrate_object_lifecycle import (
    LifecycleState,
    VALID_TRANSITIONS,
    InvalidTransitionError,
    AuthorityDeniedError,
    InvalidObjectRefError,
    ObjectLifecycleManager,
    AuthorityChecker,
    WalletAuthorityChecker,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_temp_ledger() -> CausalLedger:
    """Create a temporary causal ledger backed by an on‑disk SQLite file."""
    fd, path = tempfile.mkstemp(suffix=".sqlite", prefix="lifecycle_test_")
    os.close(fd)
    return CausalLedger(path)

class AlwaysAllowChecker:
    """Trivial authority checker that always grants access."""
    def __call__(self, actor_ref: str, action: str, object_ref: str) -> bool:
        return True

class AlwaysDenyChecker:
    """Trivial authority checker that always denies."""
    def __call__(self, actor_ref: str, action: str, object_ref: str) -> bool:
        return False

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestLifecycleStates:
    """Test lifecycle state enumeration and transition table."""

    def test_states_are_strings(self):
        for state in LifecycleState:
            assert isinstance(state.value, str)

    def test_valid_transitions_from_created(self):
        allowed = VALID_TRANSITIONS[LifecycleState.CREATED]
        assert LifecycleState.ACTIVE in allowed
        assert LifecycleState.SUSPENDED in allowed
        assert LifecycleState.COMPLETED in allowed
        assert LifecycleState.FAILED in allowed
        assert LifecycleState.ARCHIVED in allowed
        assert LifecycleState.DELETED in allowed

    def test_deleted_has_no_outgoing(self):
        assert VALID_TRANSITIONS[LifecycleState.DELETED] == frozenset()

    def test_resume_is_allowed(self):
        assert LifecycleState.ACTIVE in VALID_TRANSITIONS[LifecycleState.SUSPENDED]

    def test_complete_from_suspended(self):
        assert LifecycleState.COMPLETED in VALID_TRANSITIONS[LifecycleState.SUSPENDED]

    def test_cannot_go_from_archived_to_active(self):
        assert LifecycleState.ACTIVE not in VALID_TRANSITIONS[LifecycleState.ARCHIVED]


class TestObjectLifecycleManager:
    """Test the ObjectLifecycleManager with a simple authority checker."""

    OBJECT_REF = "ai://capsule/test-obj"
    ACTOR_REF = "ai://agent/bob"
    AUTHORITY_REF = "ai://capability/cap-1"
    INTENT_ID = "ai://intent/int-1"

    def make_manager(self, authority: AuthorityChecker) -> ObjectLifecycleManager:
        ledger = make_temp_ledger()
        return ObjectLifecycleManager(ledger, authority)

    # ------------------------------------------------------------------
    # Success
    # ------------------------------------------------------------------

    def test_create_to_active(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        event = mgr.transition(
            object_ref=self.OBJECT_REF,
            from_state=LifecycleState.CREATED,
            to_state=LifecycleState.ACTIVE,
            actor_ref=self.ACTOR_REF,
            authority_ref=self.AUTHORITY_REF,
            intent_id=self.INTENT_ID,
        )
        assert event.event_type == "lifecycle.transition"
        assert event.after_state["state"] == "active"
        assert event.before_state["state"] == "created"
        assert event.actor_id == self.ACTOR_REF
        assert event.authority_ref == self.AUTHORITY_REF
        assert event.intent_id == self.INTENT_ID
        assert event.object_ref == self.OBJECT_REF
        # Verify it was actually stored in the ledger
        stored = mgr._ledger.get(event.event_id)
        assert stored is not None
        assert stored.event_id == event.event_id

    def test_suspend_resume_cycle(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        # create → active
        mgr.transition(
            self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.ACTIVE,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        # active → suspended
        ev1 = mgr.transition(
            self.OBJECT_REF, LifecycleState.ACTIVE, LifecycleState.SUSPENDED,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        assert ev1.after_state["state"] == "suspended"
        # suspended → active (resume)
        ev2 = mgr.transition(
            self.OBJECT_REF, LifecycleState.SUSPENDED, LifecycleState.ACTIVE,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        assert ev2.after_state["state"] == "active"

    def test_complete_archive_delete(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        # create → active
        mgr.transition(
            self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.ACTIVE,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        # active → completed
        ev1 = mgr.transition(
            self.OBJECT_REF, LifecycleState.ACTIVE, LifecycleState.COMPLETED,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        assert ev1.after_state["state"] == "completed"
        # completed → archived
        ev2 = mgr.transition(
            self.OBJECT_REF, LifecycleState.COMPLETED, LifecycleState.ARCHIVED,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        assert ev2.after_state["state"] == "archived"
        # archived → deleted
        ev3 = mgr.transition(
            self.OBJECT_REF, LifecycleState.ARCHIVED, LifecycleState.DELETED,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        assert ev3.after_state["state"] == "deleted"

    # ------------------------------------------------------------------
    # Denial / failure cases
    # ------------------------------------------------------------------

    def test_invalid_transition_raises(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        with pytest.raises(InvalidTransitionError):
            mgr.transition(
                self.OBJECT_REF, LifecycleState.ACTIVE, LifecycleState.CREATED,
                self.ACTOR_REF, self.AUTHORITY_REF,
            )

    def test_transition_from_deleted_raises(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        # first delete a created object
        mgr.transition(
            self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.DELETED,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        with pytest.raises(InvalidTransitionError):
            mgr.transition(
                self.OBJECT_REF, LifecycleState.DELETED, LifecycleState.ACTIVE,
                self.ACTOR_REF, self.AUTHORITY_REF,
            )

    def test_authority_denied(self):
        mgr = self.make_manager(AlwaysDenyChecker())
        with pytest.raises(AuthorityDeniedError):
            mgr.transition(
                self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.ACTIVE,
                self.ACTOR_REF, self.AUTHORITY_REF,
            )

    def test_bad_object_ref_raises(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        with pytest.raises(InvalidObjectRefError):
            mgr.transition(
                "not-a-ref", LifecycleState.CREATED, LifecycleState.ACTIVE,
                self.ACTOR_REF, self.AUTHORITY_REF,
            )
        with pytest.raises(InvalidObjectRefError):
            mgr.transition(
                self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.ACTIVE,
                "bad-ref", self.AUTHORITY_REF,
            )

    # ------------------------------------------------------------------
    # Edge case: duplicate transition with same state should succeed
    # because we are not storing state in‑memory; the manager only checks
    # the graph and authority. It does *not* know the object’s actual state.
    # This is by design – the caller must supply the correct *from_state*.
    # We test that the same pair is accepted again (idempotent in terms of
    # contract).
    def test_idempotent_transition_accepted(self):
        mgr = self.make_manager(AlwaysAllowChecker())
        # First transition
        mgr.transition(
            self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.ACTIVE,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        # Second identical call – allowed because we don't track actual state
        event2 = mgr.transition(
            self.OBJECT_REF, LifecycleState.CREATED, LifecycleState.ACTIVE,
            self.ACTOR_REF, self.AUTHORITY_REF,
        )
        assert event2.event_type == "lifecycle.transition"

    # ------------------------------------------------------------------
    # Serialization of LifecycleState
    # ------------------------------------------------------------------
    def test_lifecycle_state_json_roundtrip(self):
        import json
        state = LifecycleState.ACTIVE
        dumped = json.dumps(state.value)
        loaded_str = json.loads(dumped)
        assert loaded_str == "active"
        reconstructed = LifecycleState(loaded_str)
        assert reconstructed == state

    # ------------------------------------------------------------------
    # WalletAuthorityChecker integration smoke test
    # ------------------------------------------------------------------
    def test_wallet_checker_with_mock_wallet(self):
        # We mimic a real CapabilityWallet with a dummy
        class DummyWallet:
            def check(self, subject, object_id, adapter, action):
                # Only allow "activate" action on any object for subject "ai://agent/bob"
                return action == "activate" and subject == "ai://agent/bob"
        checker = WalletAuthorityChecker(DummyWallet())
        assert checker("ai://agent/bob", "activate", "ai://capsule/x")
        assert not checker("ai://agent/bob", "delete", "ai://capsule/x")
        assert not checker("ai://agent/alice", "activate", "ai://capsule/x")
