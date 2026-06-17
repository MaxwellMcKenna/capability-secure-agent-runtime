"""
Tests for the credential minimization layer.
"""

import os
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.credential_minimization_layer import (
    CredentialMinimizer,
    BoundCredential,
    CredentialNotFoundError,
    InvalidCredentialStateError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def wallet(temp_dir):
    db_path = temp_dir / "wallet.db"
    return CapabilityWallet(str(db_path))


@pytest.fixture
def ledger(temp_dir):
    return CausalLedger(db_path=str(temp_dir / "ledger.db"))


@pytest.fixture
def minimizer(wallet, ledger):
    return CredentialMinimizer(wallet, ledger)


# ---------------------------------------------------------------------------
# Success case
# ---------------------------------------------------------------------------

def test_bind_and_retrieve_success(minimizer, wallet):
    """Bind a credential and verify it can be retrieved."""
    bound = minimizer.bind(
        intent_id="intent-1",
        credential_type="api_key",
        credential_identifier="github-read-key",
        allowed_actions=["git:read"],
        ttl_seconds=600,
        caveats=["rate_limit=10/s"],
    )
    assert bound.status == "active"
    assert bound.credential_type == "api_key"
    assert bound.credential_identifier == "github-read-key"
    assert bound.allowed_actions == ("git:read",)
    assert "rate_limit=10/s" in bound.caveats

    # Retrieve via get_binding
    retrieved = minimizer.get_binding(bound.grant_id)
    assert retrieved.grant_id == bound.grant_id
    assert retrieved.intent_id == "intent-1"
    assert retrieved.credential_type == "api_key"

    # List bindings for the intent
    bindings = minimizer.list_bindings(intent_id="intent-1")
    assert len(bindings) == 1
    assert bindings[0].grant_id == bound.grant_id


# ---------------------------------------------------------------------------
# Denial / failure: retrieval of non-existent binding
# ---------------------------------------------------------------------------

def test_get_binding_not_found(minimizer):
    with pytest.raises(CredentialNotFoundError):
        minimizer.get_binding("nonexistent-grant-id")

    # Also if the grant exists but lacks credential metadata
    grant = minimizer._wallet.issue_for_intent(
        intent_id="intent-2",
        subject="test-subject",
        allowed_actions=["nothing"],
        ttl_seconds=60,
    )
    # Grant exists but no metadata -> should raise
    with pytest.raises(CredentialNotFoundError):
        minimizer.get_binding(grant.grant_id)


# ---------------------------------------------------------------------------
# Denial / failure: attempt to use wrong action
# ---------------------------------------------------------------------------

def test_authorization_denies_wrong_action(minimizer, wallet):
    """A bound credential should only allow the specified actions."""
    bound = minimizer.bind(
        intent_id="intent-3",
        credential_type="git_token",
        credential_identifier="repo-read-token",
        allowed_actions=["git:read"],
        ttl_seconds=600,
    )

    from agent_environment_lab.models import Action

    # Wrong action
    action = Action(kind="git:write", target_id="repo", payload={})
    decision = wallet.authorize_action(
        grant_id=bound.grant_id,
        action=action,
        adapter_name="git",
    )
    assert decision.allowed is False


# ---------------------------------------------------------------------------
# Expiry: grant expires and subsequent checks fail
# ---------------------------------------------------------------------------

def test_expiry_denies_after_ttl(minimizer, wallet):
    """Bind a credential with a short TTL, wait for it to expire, check denial."""
    bound = minimizer.bind(
        intent_id="intent-4",
        credential_type="session_token",
        credential_identifier="short-lived-token",
        allowed_actions=["api:call"],
        ttl_seconds=1,   # 1 second
    )

    # Wait a bit for expiry
    time.sleep(1.2)

    from agent_environment_lab.models import Action
    action = Action(kind="api:call", target_id="service", payload={})
    decision = wallet.authorize_action(
        grant_id=bound.grant_id,
        action=action,
        adapter_name="gateway",
    )
    assert decision.allowed is False

    # The grant status should be expired in the wallet
    expired_grant = wallet.get(bound.grant_id)
    assert expired_grant is not None
    assert expired_grant.status == "expired"


# ---------------------------------------------------------------------------
# Revocation
# ---------------------------------------------------------------------------

def test_revoke_active_binding(minimizer, wallet):
    """Revoke an active credential binding."""
    bound = minimizer.bind(
        intent_id="intent-5",
        credential_type="password",
        credential_identifier="db-password",
        allowed_actions=["db:connect"],
        ttl_seconds=3600,
    )

    revoked = minimizer.revoke_binding(bound.grant_id)
    assert revoked.status == "revoked"

    # Attempting to revoke again should raise
    with pytest.raises(ValueError):
        minimizer.revoke_binding(bound.grant_id)

    # The wallet grant should also be revoked
    grant = wallet.get(bound.grant_id)
    assert grant.status == "revoked"


def test_revoke_nonexistent_binding(minimizer):
    with pytest.raises(CredentialNotFoundError):
        minimizer.revoke_binding("no-such-grant")


# ---------------------------------------------------------------------------
# State transition validation
# ---------------------------------------------------------------------------

def test_invalid_state_transition_caught(minimizer):
    """Ensure invalid state transitions are rejected."""
    from agent_environment_lab.ai_native.credential_minimization_layer import (
        is_valid_transition,
    )

    # active -> expired is allowed (through automatic expiry, not direct call)
    # but we test the function
    assert is_valid_transition("active", "revoked") is True
    assert is_valid_transition("active", "expired") is True

    # revoked cannot transition to anything
    assert is_valid_transition("revoked", "revoked") is False
    assert is_valid_transition("revoked", "active") is False

    # expired can go back to active (re-issue)
    assert is_valid_transition("expired", "active") is True


# ---------------------------------------------------------------------------
# Serialization (round-trip)
# ---------------------------------------------------------------------------

def test_bound_credential_serialization(minimizer):
    bound = minimizer.bind(
        intent_id="intent-6",
        credential_type="file_permission",
        credential_identifier="/data/read-only",
        allowed_actions=["filesystem:read"],
        ttl_seconds=3600,
        caveats=["max_bytes=1048576"],
    )

    d = bound.to_dict()
    restored = BoundCredential.from_dict(d)

    assert restored.grant_id == bound.grant_id
    assert restored.intent_id == bound.intent_id
    assert restored.credential_type == bound.credential_type
    assert restored.credential_identifier == bound.credential_identifier
    assert restored.allowed_actions == bound.allowed_actions
    assert restored.caveats == bound.caveats
    assert restored.expires_at == bound.expires_at
    assert restored.status == bound.status


# ---------------------------------------------------------------------------
# Edge case: empty allowed_actions
# ---------------------------------------------------------------------------

def test_bind_empty_actions_raises(minimizer):
    with pytest.raises(ValueError, match="allowed_actions must not be empty"):
        minimizer.bind(
            intent_id="intent-7",
            credential_type="empty",
            credential_identifier="nothing",
            allowed_actions=[],
            ttl_seconds=60,
        )


# ---------------------------------------------------------------------------
# Edge case: bind with duplicate identifier (same type + identifier)
#   Should still succeed – each binding is independent.
# ---------------------------------------------------------------------------

def test_bind_duplicate_identifier_creates_separate_grants(minimizer):
    b1 = minimizer.bind("intent-8", "api_key", "same-key", ["api:read"], ttl_seconds=60)
    b2 = minimizer.bind("intent-8", "api_key", "same-key", ["api:read"], ttl_seconds=60)
    assert b1.grant_id != b2.grant_id
    assert minimizer.list_bindings(intent_id="intent-8") == [b1, b2]


# ---------------------------------------------------------------------------
# Edge case: bind when wallet already has a revoked grant with same metadata
# ---------------------------------------------------------------------------

def test_bind_after_revoke_ok(minimizer):
    bound = minimizer.bind("intent-9", "token", "first", ["use"], ttl_seconds=600)
    minimizer.revoke_binding(bound.grant_id)

    # New binding with same identifier
    new_bound = minimizer.bind("intent-9", "token", "first", ["use"], ttl_seconds=600)
    assert new_bound.status == "active"
    assert new_bound.grant_id != bound.grant_id
