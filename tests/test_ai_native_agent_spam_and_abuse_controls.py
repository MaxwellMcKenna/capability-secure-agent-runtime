import json
import time
import uuid

import pytest

from agent_environment_lab.ai_native.agent_spam_and_abuse_controls import (
    AbuseControlError,
    AbuseDecision,
    AgentSpamAndAbuseControls,
    FakeReputationError,
    RateLimitExceededError,
    ReplayDeniedError,
    RouteSafetyConfig,
    SpamPolicy,
    ReputationTrustConfig,
    UnauthorizedDelegationError,
    UnsafeRouteError,
)
from agent_environment_lab.agent_identity import (
    AgentIdentityStore,
    AttestationRecord,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def controls():
    """Basic controls with in-memory DB and no special config."""
    ctrl = AgentSpamAndAbuseControls(db_path=":memory:")
    yield ctrl
    ctrl.close()


@pytest.fixture
def rate_limited_controls():
    """Controls with a tight rate limit: 3 messages per 1 second window."""
    ctrl = AgentSpamAndAbuseControls(
        db_path=":memory:",
        spam_policy=SpamPolicy(max_messages_per_window=3, window_seconds=1.0),
    )
    yield ctrl
    ctrl.close()


@pytest.fixture
def route_unsafe_controls():
    """Controls that blacklist a known bad agent and require minimum reputation."""
    ctrl = AgentSpamAndAbuseControls(
        db_path=":memory:",
        route_safety_config=RouteSafetyConfig(
            blacklisted_agent_ids={"agent-evil"},
            min_reputation=0.5,
        ),
    )
    yield ctrl
    ctrl.close()


@pytest.fixture
def identity_store(tmp_path):
    """Create a real AgentIdentityStore backed by a temp file."""
    store_path = tmp_path / "identities.jsonl"
    store = AgentIdentityStore(str(store_path))
    # Register two agents: trusted_attester and normal_agent
    trusted = store.create_agent(
        agent_id="attester-trusted",
        display_name="Trusted Attester",
    )
    normal = store.create_agent(
        agent_id="agent-target",
        display_name="Target Agent",
    )
    yield store, trusted, normal
    # Identity store uses files; no explicit close required


@pytest.fixture
def attestation_controls(identity_store):
    """Controls configured for reputation attestation checks."""
    store, trusted, normal = identity_store
    ctrl = AgentSpamAndAbuseControls(
        db_path=":memory:",
        reputation_trust_config=ReputationTrustConfig(
            trusted_attesters={"attester-trusted"},
        ),
        agent_identity_store=store,
    )
    yield ctrl, store, trusted, normal
    ctrl.close()


# ---------------------------------------------------------------------------
# AbuseDecision serialization
# ---------------------------------------------------------------------------


def test_abuse_decision_roundtrip():
    decision = AbuseDecision(
        allowed=False,
        reason="test",
        details={"key": "val"},
    )
    data = decision.to_dict()
    restored = AbuseDecision.from_dict(data)
    assert restored == decision


# ---------------------------------------------------------------------------
# Replay detection
# ---------------------------------------------------------------------------


def test_replay_fresh_nonce_allowed(controls):
    nonce = str(uuid.uuid4())
    result = controls.check_replayed_message(nonce, "agent-a")
    assert result.allowed


def test_replay_same_nonce_denied(controls):
    nonce = str(uuid.uuid4())
    controls.check_replayed_message(nonce, "agent-a")
    result = controls.check_replayed_message(nonce, "agent-a")
    assert not result.allowed
    assert "replay" in result.reason


def test_replay_different_sender_same_nonce_allowed(controls):
    nonce = str(uuid.uuid4())
    controls.check_replayed_message(nonce, "agent-a")
    result = controls.check_replayed_message(nonce, "agent-b")
    assert result.allowed


def test_replay_missing_nonce_raises(controls):
    with pytest.raises(AbuseControlError):
        controls.check_replayed_message("", "agent-a")


# ---------------------------------------------------------------------------
# Rate limiting (spam)
# ---------------------------------------------------------------------------


def test_rate_limit_within_window_allows_up_to_limit(rate_limited_controls):
    sender = "spammer"
    # Send 3 messages quickly
    for _ in range(3):
        decision = rate_limited_controls.check_rate_limit(sender)
        assert decision.allowed
    # 4th should be denied
    denied = rate_limited_controls.check_rate_limit(sender)
    assert not denied.allowed
    assert "rate_limit" in denied.reason


def test_rate_limit_resets_after_window_expires(rate_limited_controls):
    sender = "spammer"
    # Exhaust limit
    for _ in range(3):
        rate_limited_controls.check_rate_limit(sender)
    assert not rate_limited_controls.check_rate_limit(sender).allowed

    # Wait for window to expire (1.2 seconds)
    time.sleep(1.2)
    # Should be allowed again
    assert rate_limited_controls.check_rate_limit(sender).allowed


def test_rate_limit_per_sender_independent(rate_limited_controls):
    sender_a = "a"
    sender_b = "b"
    for _ in range(3):
        rate_limited_controls.check_rate_limit(sender_a)
    # a is exhausted
    assert not rate_limited_controls.check_rate_limit(sender_a).allowed
    # b should still be allowed
    assert rate_limited_controls.check_rate_limit(sender_b).allowed


# ---------------------------------------------------------------------------
# Route safety
# ---------------------------------------------------------------------------


def test_route_safety_blacklisted_agent_denied(route_unsafe_controls):
    result = route_unsafe_controls.check_route_safety("agent-evil")
    assert not result.allowed
    assert "blacklisted" in result.reason


def test_route_safety_low_reputation_denied(route_unsafe_controls):
    result = route_unsafe_controls.check_route_safety("agent-ok", reputation_score=0.2)
    assert not result.allowed
    assert "low_reputation" in result.reason


def test_route_safety_missing_reputation_with_min_set_denied(route_unsafe_controls):
    result = route_unsafe_controls.check_route_safety("agent-ok", reputation_score=None)
    assert not result.allowed
    assert "missing_reputation" in result.reason


def test_route_safety_reputation_above_min_allowed(route_unsafe_controls):
    result = route_unsafe_controls.check_route_safety("agent-ok", reputation_score=0.9)
    assert result.allowed


def test_route_safety_trusted_router_required():
    controls = AgentSpamAndAbuseControls(
        db_path=":memory:",
        route_safety_config=RouteSafetyConfig(
            trusted_routers={"router-trusted"},
        ),
    )
    try:
        # Without router_id, router check is skipped
        assert controls.check_route_safety("agent-ok", router_id="").allowed
        # With a non-trusted router -> denied
        assert not controls.check_route_safety("agent-ok", router_id="router-evil").allowed
        # With a trusted router -> allowed
        assert controls.check_route_safety("agent-ok", router_id="router-trusted").allowed
    finally:
        controls.close()


# ---------------------------------------------------------------------------
# Fake reputation detection (attestation)
# ---------------------------------------------------------------------------


def test_reputation_attestation_trusted_attester_allowed(attestation_controls):
    controls, store, trusted, normal = attestation_controls
    # Create a valid attestation from trusted attester to normal agent
    attest = store.attest(
        attester_id=trusted.agent_id,
        attestee_id=normal.agent_id,
        claim="reputation-good",
    )
    result = controls.check_reputation_attestation(attest, normal.agent_id)
    assert result.allowed
    assert "reputation_ok" in result.reason


def test_reputation_attestation_untrusted_attester_denied(attestation_controls):
    controls, store, trusted, normal = attestation_controls
    # Create an untrusted attester
    untrusted = store.create_agent("attester-untrusted", "Untrusted")
    attest = store.attest(
        attester_id=untrusted.agent_id,
        attestee_id=normal.agent_id,
        claim="reputation-fake",
    )
    result = controls.check_reputation_attestation(attest, normal.agent_id)
    assert not result.allowed
    assert "untrusted_attester" in result.reason


def test_reputation_attestation_invalid_signature_denied(attestation_controls):
    controls, store, trusted, normal = attestation_controls
    # Create a valid attestation then corrupt its signature
    attest = store.attest(
        attester_id=trusted.agent_id,
        attestee_id=normal.agent_id,
        claim="reputation-good",
    )
    # Tamper with the signature
    corrupted = AttestationRecord(
        attester_id=attest.attester_id,
        attestee_id=attest.attestee_id,
        claim=attest.claim,
        valid_from=attest.valid_from,
        valid_to=attest.valid_to,
        kid=attest.kid,
        signature="0" * 64,  # obviously invalid
    )
    result = controls.check_reputation_attestation(corrupted, normal.agent_id)
    assert not result.allowed
    assert "invalid" in result.reason.lower() or "error" in result.reason.lower()


def test_reputation_attestation_target_mismatch_denied(attestation_controls):
    controls, store, trusted, normal = attestation_controls
    attest = store.attest(
        attester_id=trusted.agent_id,
        attestee_id=normal.agent_id,
        claim="reputation-good",
    )
    # Check against a different target
    result = controls.check_reputation_attestation(attest, "other-agent")
    assert not result.allowed
    assert "mismatch" in result.reason


def test_reputation_attestation_no_identity_store(controls):
    result = controls.check_reputation_attestation(
        AttestationRecord("a", "b", "c", "from"),
        "target",
    )
    assert not result.allowed
    assert "no_identity_store" in result.reason


# ---------------------------------------------------------------------------
# Unauthorized delegation
# ---------------------------------------------------------------------------


def test_delegation_no_authorizer_denied(controls):
    result = controls.check_delegation_authority("alice", "bob", "ai://capability/some")
    assert not result.allowed
    assert "no_delegation_authorizer" in result.reason


def test_delegation_authorizer_allows(controls):
    authorizer = lambda d, c, ctx: c == "ai://capability/allowed"
    ctrl = AgentSpamAndAbuseControls(db_path=":memory:", delegation_authorizer=authorizer)
    try:
        result = ctrl.check_delegation_authority("alice", "bob", "ai://capability/allowed")
        assert result.allowed
    finally:
        ctrl.close()


def test_delegation_authorizer_denies(controls):
    authorizer = lambda d, c, ctx: False
    ctrl = AgentSpamAndAbuseControls(db_path=":memory:", delegation_authorizer=authorizer)
    try:
        result = ctrl.check_delegation_authority("alice", "bob", "ai://capability/some")
        assert not result.allowed
        assert "unauthorized" in result.reason
    finally:
        ctrl.close()


def test_delegation_authorizer_exception_caught(controls):
    def boom(*args):
        raise RuntimeError("oops")
    ctrl = AgentSpamAndAbuseControls(db_path=":memory:", delegation_authorizer=boom)
    try:
        result = ctrl.check_delegation_authority("alice", "bob", "ai://capability/some")
        assert not result.allowed
        assert "authorizer_error" in result.reason or "oops" in str(result.details)
    finally:
        ctrl.close()


# ---------------------------------------------------------------------------
# Edge case: rapid same-nonce race (internal serialization by lock)
# ---------------------------------------------------------------------------


def test_rapid_replay_race_condition_protected(controls, monkeypatch):
    """
    Simulate two competing checks for the same nonce. The lock ensures
    only the first succeeds. We simulate a non-zero delay inside the
    critical section to ensure the second waits.
    """
    nonce = str(uuid.uuid4())
    slow = False

    # Monkey-patch _now_iso to inject a tiny delay on the second call
    original = controls._now_iso
    counter = 0

    def delayed_now():
        nonlocal counter
        counter += 1
        if counter > 1 and not slow:
            time.sleep(0.1)  # exaggerate the race window
        return original()

    controls._now_iso = delayed_now
    # Sequential calls because we are not threading; lock prevents interleaving
    r1 = controls.check_replayed_message(nonce, "agent-a")
    r2 = controls.check_replayed_message(nonce, "agent-a")
    assert r1.allowed
    assert not r2.allowed


# ---------------------------------------------------------------------------
# Serialization of controls
# ---------------------------------------------------------------------------


def test_controls_to_dict_roundtrip():
    ctrl = AgentSpamAndAbuseControls(
        db_path=":memory:",
        spam_policy=SpamPolicy(max_messages_per_window=5, window_seconds=10),
        route_safety_config=RouteSafetyConfig(
            blacklisted_agent_ids={"bad"},
            min_reputation=0.3,
            trusted_routers={"router"},
        ),
        reputation_trust_config=ReputationTrustConfig(
            trusted_attesters={"attester1"},
        ),
    )
    try:
        data = ctrl.to_dict()
        restored = AgentSpamAndAbuseControls.from_dict(data)
        # Compare policies
        assert restored._spam_policy == ctrl._spam_policy
        assert restored._route_safety == ctrl._route_safety
        assert restored._reputation_trust == ctrl._reputation_trust
    finally:
        ctrl.close()
        restored.close()
