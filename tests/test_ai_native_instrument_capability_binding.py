"""Tests for instrument capability binding."""

import pytest
import sqlite3
import tempfile
import os
from pathlib import Path

from agent_environment_lab.ai_native.instrument_capability_binding import (
    InstrumentCapabilityBinding,
    InstrumentCapabilityBinder,
    InstrumentCapabilityBindingError,
    BindingNotFoundError,
    BindingNotActiveError,
    AmbientAuthorityDeniedError,
    InsufficientCapabilitiesError,
)

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry


@pytest.fixture
def temp_db():
    """Create a temporary SQLite database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


@pytest.fixture
def wallet(temp_db):
    """Create a CapabilityWallet backed by a temp file."""
    return CapabilityWallet(temp_db)


@pytest.fixture
def registry():
    """Create an in-memory InstrumentRegistry with one instrument."""
    reg = InstrumentRegistry(":memory:")
    manifest = InstrumentManifest(
        instrument_id="test-instrument-1",
        name="test_instrument",
        version="1.0.0",
        description="A test instrument",
        required_capabilities=("filesystem:read",),
        verifier="noop",
    )
    reg.register(manifest)
    return reg


@pytest.fixture
def binder(wallet, registry):
    """Create a binder instance with a wallet and registry."""
    return InstrumentCapabilityBinder(wallet=wallet, registry=registry)


@pytest.fixture
def parent_grant(wallet):
    """Issue a parent grant that covers required capabilities."""
    return wallet.issue_for_intent(
        intent_id="intent-1",
        subject="test-subject",
        allowed_actions=["*"],
        granted_capabilities=["filesystem:read"],
        ttl_seconds=3600,
    )


class TestInstrumentCapabilityBindingDataclass:
    """Unit tests for the InstrumentCapabilityBinding dataclass."""

    def test_creation(self):
        b = InstrumentCapabilityBinding(
            binding_id="b1", run_id="r1", instrument_id="i1",
            parent_grant_id="pg1", bound_grant_id="bg1", status="active",
        )
        assert b.status == "active"
        assert b.bound_grant_id == "bg1"

    def test_invalid_status_raises(self):
        with pytest.raises(ValueError, match="Invalid binding status"):
            InstrumentCapabilityBinding(
                binding_id="b1", run_id="r1", instrument_id="i1",
                parent_grant_id="pg1", bound_grant_id="bg1", status="invalid",
            )


class TestInstrumentCapabilityBinder:
    """Integration tests for the binder."""

    def test_successful_bind(self, binder, parent_grant):
        binding = binder.bind(
            run_id="run-1",
            instrument_id="test-instrument-1",
            parent_grant_id=parent_grant.grant_id,
        )
        assert binding.status == "active"
        assert binding.run_id == "run-1"
        assert binding.bound_grant_id != parent_grant.grant_id
        # Bound grant should be active in wallet
        bound_grant = binder._wallet.require(binding.bound_grant_id)
        assert bound_grant.status == "active"
        assert "run_id:run-1" in bound_grant.caveats

    def test_bind_requires_active_parent(self, binder, wallet):
        # Create a grant and immediately revoke it, then try to bind.
        grant = wallet.issue_for_intent(
            intent_id="intent-2", subject="s", allowed_actions=["*"],
            granted_capabilities=["filesystem:read"],
        )
        wallet.revoke(grant.grant_id, "test")
        with pytest.raises(InstrumentCapabilityBindingError, match="not active"):
            binder.bind("run-2", "test-instrument-1", grant.grant_id)

    def test_bind_insufficient_capabilities(self, binder, wallet):
        # Grant without required capability
        grant = wallet.issue_for_intent(
            intent_id="intent-3", subject="s",
            allowed_actions=["*"],  # no filesystem:read in granted_capabilities
        )
        with pytest.raises(InsufficientCapabilitiesError) as exc:
            binder.bind("run-3", "test-instrument-1", grant.grant_id)
        assert "filesystem:read" in str(exc.value)

    def test_bind_duplicate_run_active_rejected(self, binder, parent_grant):
        binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        with pytest.raises(InstrumentCapabilityBindingError, match="Active binding already exists"):
            binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)

    def test_get_active_binding_for_run(self, binder, parent_grant):
        binding = binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        found = binder.get_active_binding_for_run("run-1")
        assert found.binding_id == binding.binding_id

    def test_ambient_authority_denied_no_binding(self, binder):
        with pytest.raises(AmbientAuthorityDeniedError, match="No active capability binding"):
            binder.get_active_binding_for_run("nonexistent-run")

    def test_ambient_authority_denied_after_revocation(self, binder, parent_grant):
        binding = binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        binder.revoke_binding(binding.binding_id)
        with pytest.raises(AmbientAuthorityDeniedError, match="No active capability binding"):
            binder.get_active_binding_for_run("run-1")

    def test_revoke_binding_sets_status_and_revokes_grant(self, binder, parent_grant):
        binding = binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        revoked = binder.revoke_binding(binding.binding_id)
        assert revoked.status == "revoked"
        bound_grant = binder._wallet.get(binding.bound_grant_id)
        assert bound_grant.status == "revoked"

    def test_revoke_already_revoked_raises(self, binder, parent_grant):
        binding = binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        binder.revoke_binding(binding.binding_id)
        with pytest.raises(BindingNotActiveError):
            binder.revoke_binding(binding.binding_id)

    def test_serialization_roundtrip(self, binder, parent_grant):
        binding = binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        data = binder.binding_to_dict(binding)
        restored = binder.binding_from_dict(data)
        assert restored.binding_id == binding.binding_id
        assert restored.run_id == binding.run_id
        assert restored.bound_grant_id == binding.bound_grant_id
        assert restored.status == binding.status
        assert restored.caveats == binding.caveats

    def test_bound_grant_can_authorize_and_revoked_fails(self, binder, parent_grant):
        binding = binder.bind("run-1", "test-instrument-1", parent_grant.grant_id)
        bound_grant_id = binding.bound_grant_id

        # Simulate an action that the grant should allow (action kind 'filesystem:read')
        from agent_environment_lab.models import Action
        action = Action(kind="filesystem:read", target_id="file1", params={})
        decision = binder._wallet.authorize_action(
            grant_id=bound_grant_id,
            action=action,
            adapter_name="test",
        )
        assert decision.allowed, f"Action should be allowed, but got: {decision.reason}"

        # After revocation, authorization should fail
        binder.revoke_binding(binding.binding_id)
        decision = binder._wallet.authorize_action(
            grant_id=bound_grant_id,
            action=action,
            adapter_name="test",
        )
        assert not decision.allowed

    def test_binding_caveats_include_run_id_and_max_actions(self, binder, parent_grant):
        binding = binder.bind(
            "run-5", "test-instrument-1", parent_grant.grant_id,
            max_actions=2,
        )
        bound_grant = binder._wallet.require(binding.bound_grant_id)
        assert "run_id:run-5" in bound_grant.caveats
        assert "max_actions:2" in bound_grant.caveats

    def test_list_bindings_filters(self, binder, parent_grant):
        b1 = binder.bind("run-a", "test-instrument-1", parent_grant.grant_id)
        b2 = binder.bind("run-b", "test-instrument-1", parent_grant.grant_id)
        binder.revoke_binding(b2.binding_id)

        all_bindings = binder.list_bindings()
        assert len(all_bindings) == 2

        run_a = binder.list_bindings(run_id="run-a")
        assert len(run_a) == 1
        assert run_a[0].binding_id == b1.binding_id

        active = binder.list_bindings(status="active")
        assert len(active) == 1
        assert active[0].binding_id == b1.binding_id

        revoked = binder.list_bindings(status="revoked")
        assert len(revoked) == 1
        assert revoked[0].binding_id == b2.binding_id

    def test_mark_expired_binding_automatically(self, binder, parent_grant):
        # Create binding with very short TTL (1 second) and wait for it to expire
        import time
        binding = binder.bind(
            "run-exp", "test-instrument-1", parent_grant.grant_id,
            ttl_seconds=1,
        )
        time.sleep(1.2)
        # The bound grant should be expired in the wallet
        bound_grant = binder._wallet.get(binding.bound_grant_id)
        # The wallet will auto-update the grant status to expired
        assert bound_grant.status == "expired"

        # Now require_active_binding_for_run should see the grant is expired and raise
        with pytest.raises(AmbientAuthorityDeniedError):
            binder.get_active_binding_for_run("run-exp")


if __name__ == "__main__":
    pytest.main([__file__])
