"""
Replay and revocation chaos tests for AI-native substrate.

Stress stale capabilities, repeated nonces, delayed revocations, duplicate
messages, and partitioned caches. All state transitions are explicitly
modeled for later inspection, replay, or verification.

This module provides test scenarios that exercise:
- Stale capability tokens (used after expiry)
- Repeated nonces (replay attacks on envelopes and grants)
- Delayed revocations (capability used after revocation but before cache sync)
- Duplicate messages (same envelope delivered twice)
- Partitioned caches (in-memory stores that diverge)
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_token import (
    CapabilityToken,
    TokenExpiredError,
    TokenRevokedError,
    create_token,
    issue_token,
    sign_token,
    verify_token,
    attenuate_token,
    validate_token,
    InMemoryTokenStore,
    generate_ed25519_keypair,
    ed25519_public_key_from_seed,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
)
from agent_environment_lab.ai_native.replay_protection import (
    NonceStore,
    ReplayProtector,
    NonceAlreadyUsedError,
    NonceExpiredError,
)
from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.privacy_policy import (
    PrivacyPolicyEngine,
    PrivacyPolicyConfig,
    PolicyViolationError,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT_SECONDS = 5.0
STALE_DELAY_SECONDS = 0.1
PARTITION_SYNC_DELAY_SECONDS = 0.05


# ---------------------------------------------------------------------------
# Test scenario results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChaosTestResult:
    """Result of a single chaos test scenario."""
    scenario_name: str
    passed: bool
    expected_behavior: str
    actual_behavior: str
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass(frozen=True)
class ChaosTestSuiteResult:
    """Aggregated results from a chaos test suite."""
    results: List[ChaosTestResult] = field(default_factory=list)
    total: int = 0
    passed: int = 0
    failed: int = 0

    def add(self, result: ChaosTestResult) -> None:
        self.results.append(result)
        self.total += 1
        if result.passed:
            self.passed += 1
        else:
            self.failed += 1

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


# ---------------------------------------------------------------------------
# Scenario 1: Stale capability tokens
# ---------------------------------------------------------------------------


def test_stale_capability_token(
    token_store: InMemoryTokenStore,
    signing_key: bytes,
    issuer: str = "ai://principal/test_issuer",
    subject: str = "ai://agent/test_agent",
    audience: str = "ai://verifier/test_verifier",
) -> ChaosTestResult:
    """
    Test that a capability token with a very short TTL is rejected after expiry.

    Expected: Token is accepted before expiry, rejected after expiry.
    """
    scenario_name = "stale_capability_token"
    details: Dict[str, Any] = {}

    try:
        # Create a token with a very short TTL (0.1 seconds)
        token = issue_token(
            issuer=issuer,
            subject=subject,
            audience=audience,
            signing_key=signing_key,
            ttl_seconds=0,
            expiry=(datetime.now(timezone.utc) + timedelta(seconds=STALE_DELAY_SECONDS)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            allowed_actions=("read",),
            granted_capabilities=("test:read",),
        )

        details["token_id"] = token.token_id
        details["expiry"] = token.expiry

        # Verify token is valid immediately
        assert verify_token(token, signing_key), "Token should be valid immediately"
        details["valid_immediately"] = True

        # Wait for expiry
        time.sleep(STALE_DELAY_SECONDS + 0.05)

        # Verify token is now expired
        try:
            validate_token(
                token,
                expected_audience=audience,
                verification_keys={issuer: signing_key},
            )
            # Should not reach here
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Token should be rejected after expiry",
                actual_behavior="Token was accepted after expiry",
                details=details,
                error="TokenExpiredError was not raised",
            )
        except TokenExpiredError:
            details["rejected_after_expiry"] = True
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Token rejected after expiry",
                actual_behavior="Token correctly rejected after expiry",
                details=details,
            )
        except Exception as e:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="TokenExpiredError",
                actual_behavior=f"Unexpected exception: {type(e).__name__}: {e}",
                details=details,
                error=str(e),
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 2: Repeated nonces (envelope replay)
# ---------------------------------------------------------------------------


def test_repeated_nonce_envelope(
    nonce_store: NonceStore,
    secret: bytes = b"test-secret-for-replay-protection",
    sender_ref: str = "ai://agent/sender",
    recipient_ref: str = "ai://agent/recipient",
) -> ChaosTestResult:
    """
    Test that an envelope with a repeated nonce is rejected.

    Expected: First use succeeds, second use raises NonceAlreadyUsedError.
    """
    scenario_name = "repeated_nonce_envelope"
    details: Dict[str, Any] = {}

    try:
        protector = ReplayProtector(nonce_store)

        # Create an envelope with a fixed nonce
        fixed_nonce = "fixed-nonce-for-replay-test-001"
        envelope = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body={"action": "test"},
            nonce=fixed_nonce,
        )
        sign_envelope(envelope, secret)

        details["envelope_id"] = envelope.envelope_id
        details["nonce"] = envelope.nonce

        # First use should succeed
        record1 = protector.check_envelope(envelope)
        details["first_use_succeeded"] = True
        details["first_record"] = {
            "nonce": record1.nonce,
            "source": record1.source,
            "source_id": record1.source_id,
        }

        # Second use with same nonce should fail
        try:
            protector.check_envelope(envelope)
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Second use of same nonce should raise NonceAlreadyUsedError",
                actual_behavior="Second use was accepted",
                details=details,
                error="NonceAlreadyUsedError was not raised",
            )
        except NonceAlreadyUsedError:
            details["second_use_rejected"] = True
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Repeated nonce rejected",
                actual_behavior="Nonce correctly rejected on second use",
                details=details,
            )
        except Exception as e:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="NonceAlreadyUsedError",
                actual_behavior=f"Unexpected exception: {type(e).__name__}: {e}",
                details=details,
                error=str(e),
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 3: Repeated nonces (capability grant replay)
# ---------------------------------------------------------------------------


def test_repeated_nonce_grant(
    nonce_store: NonceStore,
    wallet: CapabilityWallet,
    intent_id: str = "ai://intent/test_intent",
    subject: str = "ai://agent/test_agent",
) -> ChaosTestResult:
    """
    Test that a capability grant with a repeated grant_id is rejected.

    Expected: First grant succeeds, second grant with same ID raises NonceAlreadyUsedError.
    """
    scenario_name = "repeated_nonce_grant"
    details: Dict[str, Any] = {}

    try:
        protector = ReplayProtector(nonce_store)

        # Create a grant with a fixed grant_id
        fixed_grant_id = "fixed-grant-id-for-replay-test-001"
        grant = WalletGrant(
            grant_id=fixed_grant_id,
            token_id="token-for-replay-test",
            intent_id=intent_id,
            subject=subject,
            adapter="test",
            allowed_actions=("read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        details["grant_id"] = grant.grant_id
        details["token_id"] = grant.token_id

        # First use should succeed
        record1 = protector.check_grant(grant)
        details["first_use_succeeded"] = True
        details["first_record"] = {
            "nonce": record1.nonce,
            "source": record1.source,
            "source_id": record1.source_id,
        }

        # Second use with same grant_id should fail
        try:
            protector.check_grant(grant)
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Second use of same grant_id should raise NonceAlreadyUsedError",
                actual_behavior="Second use was accepted",
                details=details,
                error="NonceAlreadyUsedError was not raised",
            )
        except NonceAlreadyUsedError:
            details["second_use_rejected"] = True
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Repeated grant nonce rejected",
                actual_behavior="Grant nonce correctly rejected on second use",
                details=details,
            )
        except Exception as e:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="NonceAlreadyUsedError",
                actual_behavior=f"Unexpected exception: {type(e).__name__}: {e}",
                details=details,
                error=str(e),
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 4: Delayed revocation
# ---------------------------------------------------------------------------


def test_delayed_revocation(
    token_store: InMemoryTokenStore,
    signing_key: bytes,
    issuer: str = "ai://principal/test_issuer",
    subject: str = "ai://agent/test_agent",
    audience: str = "ai://verifier/test_verifier",
) -> ChaosTestResult:
    """
    Test that a capability token is rejected after revocation, even if
    the revocation is delayed (simulating cache partition).

    Expected: Token is accepted before revocation, rejected after revocation.
    """
    scenario_name = "delayed_revocation"
    details: Dict[str, Any] = {}

    try:
        # Create a token with a reasonable TTL
        token = issue_token(
            issuer=issuer,
            subject=subject,
            audience=audience,
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
            granted_capabilities=("test:read",),
        )

        token_store.add(token)
        details["token_id"] = token.token_id

        # Verify token is valid before revocation
        validate_token(
            token,
            expected_audience=audience,
            verification_keys={issuer: signing_key},
            revocation_check=token_store.is_revoked,
        )
        details["valid_before_revocation"] = True

        # Revoke the token
        token_store.revoke(token.token_id)
        details["revoked"] = True

        # Verify token is now rejected
        try:
            validate_token(
                token,
                expected_audience=audience,
                verification_keys={issuer: signing_key},
                revocation_check=token_store.is_revoked,
            )
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Token should be rejected after revocation",
                actual_behavior="Token was accepted after revocation",
                details=details,
                error="TokenRevokedError was not raised",
            )
        except TokenRevokedError:
            details["rejected_after_revocation"] = True
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Token rejected after revocation",
                actual_behavior="Token correctly rejected after revocation",
                details=details,
            )
        except Exception as e:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="TokenRevokedError",
                actual_behavior=f"Unexpected exception: {type(e).__name__}: {e}",
                details=details,
                error=str(e),
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 5: Duplicate messages (same envelope delivered twice)
# ---------------------------------------------------------------------------


def test_duplicate_message(
    nonce_store: NonceStore,
    secret: bytes = b"test-secret-for-duplicate-test",
    sender_ref: str = "ai://agent/sender",
    recipient_ref: str = "ai://agent/recipient",
) -> ChaosTestResult:
    """
    Test that the same envelope delivered twice is rejected on the second delivery.

    Expected: First delivery succeeds, second delivery raises NonceAlreadyUsedError.
    """
    scenario_name = "duplicate_message"
    details: Dict[str, Any] = {}

    try:
        protector = ReplayProtector(nonce_store)

        # Create a single envelope
        envelope = create_envelope(
            protocol="intent",
            message_type="test_duplicate",
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body={"action": "duplicate_test"},
        )
        sign_envelope(envelope, secret)

        details["envelope_id"] = envelope.envelope_id
        details["nonce"] = envelope.nonce

        # First delivery
        record1 = protector.check_envelope(envelope)
        details["first_delivery_succeeded"] = True

        # Second delivery (same envelope, same nonce)
        try:
            protector.check_envelope(envelope)
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Second delivery of same envelope should raise NonceAlreadyUsedError",
                actual_behavior="Second delivery was accepted",
                details=details,
                error="NonceAlreadyUsedError was not raised",
            )
        except NonceAlreadyUsedError:
            details["second_delivery_rejected"] = True
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Duplicate message rejected",
                actual_behavior="Duplicate message correctly rejected",
                details=details,
            )
        except Exception as e:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="NonceAlreadyUsedError",
                actual_behavior=f"Unexpected exception: {type(e).__name__}: {e}",
                details=details,
                error=str(e),
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 6: Partitioned cache (diverging in-memory stores)
# ---------------------------------------------------------------------------


def test_partitioned_cache(
    signing_key: bytes,
    issuer: str = "ai://principal/test_issuer",
    subject: str = "ai://agent/test_agent",
    audience: str = "ai://verifier/test_verifier",
) -> ChaosTestResult:
    """
    Test that two in-memory token stores can diverge (simulating a network
    partition), and that a token revoked in one store is still accepted in
    the other until sync.

    Expected: Token is accepted in both stores before revocation.
    After revoking in store A, token is rejected in store A but still
    accepted in store B (partitioned behavior).
    """
    scenario_name = "partitioned_cache"
    details: Dict[str, Any] = {}

    try:
        # Create two independent token stores (simulating partitioned caches)
        store_a = InMemoryTokenStore()
        store_b = InMemoryTokenStore()

        # Create a token
        token = issue_token(
            issuer=issuer,
            subject=subject,
            audience=audience,
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
            granted_capabilities=("test:read",),
        )

        # Add token to both stores
        store_a.add(token)
        store_b.add(token)

        details["token_id"] = token.token_id

        # Verify token is valid in both stores before revocation
        validate_token(
            token,
            expected_audience=audience,
            verification_keys={issuer: signing_key},
            revocation_check=store_a.is_revoked,
        )
        details["valid_in_store_a_before_revocation"] = True

        validate_token(
            token,
            expected_audience=audience,
            verification_keys={issuer: signing_key},
            revocation_check=store_b.is_revoked,
        )
        details["valid_in_store_b_before_revocation"] = True

        # Revoke in store A only (simulating partition)
        store_a.revoke(token.token_id)
        details["revoked_in_store_a"] = True

        # Token should be rejected in store A
        try:
            validate_token(
                token,
                expected_audience=audience,
                verification_keys={issuer: signing_key},
                revocation_check=store_a.is_revoked,
            )
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Token should be rejected in store A after revocation",
                actual_behavior="Token was accepted in store A after revocation",
                details=details,
                error="TokenRevokedError was not raised for store A",
            )
        except TokenRevokedError:
            details["rejected_in_store_a"] = True

        # Token should still be accepted in store B (partitioned)
        try:
            validate_token(
                token,
                expected_audience=audience,
                verification_keys={issuer: signing_key},
                revocation_check=store_b.is_revoked,
            )
            details["accepted_in_store_b_after_partition"] = True
        except TokenRevokedError:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Token should be accepted in store B (partitioned cache)",
                actual_behavior="Token was rejected in store B after partition",
                details=details,
                error="Token was unexpectedly revoked in store B",
            )

        # Now sync: revoke in store B as well
        store_b.revoke(token.token_id)
        details["revoked_in_store_b_after_sync"] = True

        # Token should now be rejected in store B
        try:
            validate_token(
                token,
                expected_audience=audience,
                verification_keys={issuer: signing_key},
                revocation_check=store_b.is_revoked,
            )
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Token should be rejected in store B after sync",
                actual_behavior="Token was accepted in store B after sync",
                details=details,
                error="TokenRevokedError was not raised for store B after sync",
            )
        except TokenRevokedError:
            details["rejected_in_store_b_after_sync"] = True
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Partitioned cache behavior verified",
                actual_behavior="Token correctly rejected in store A, accepted in store B during partition, rejected after sync",
                details=details,
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 7: Stale capability in side-effect gateway
# ---------------------------------------------------------------------------


def test_stale_capability_side_effect(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    signing_key: bytes,
    issuer: str = "ai://principal/test_issuer",
    subject: str = "ai://agent/test_agent",
    audience: str = "ai://side_effect_gateway/test",
) -> ChaosTestResult:
    """
    Test that a side-effect operation with a stale (expired) capability is rejected.

    Expected: Operation is allowed with fresh capability, denied with stale capability.
    """
    scenario_name = "stale_capability_side_effect"
    details: Dict[str, Any] = {}

    try:
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)

        # Create a fresh capability token with very short TTL
        fresh_token = issue_token(
            issuer=issuer,
            subject=subject,
            audience=audience,
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("filesystem:read",),
            granted_capabilities=("filesystem:read",),
        )

        # Add to wallet
        fresh_grant = WalletGrant(
            grant_id="fresh-grant-for-stale-test",
            token_id=fresh_token.token_id,
            intent_id="ai://intent/test_intent",
            subject=subject,
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(fresh_grant)

        details["fresh_grant_id"] = fresh_grant.grant_id

        # Fresh capability should allow the operation
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=fresh_grant.grant_id,
            intent_id="ai://intent/test_intent",
            actor_id=subject,
        )

        result = gateway.check(request)
        details["fresh_capability_allowed"] = result.success

        if not result.success:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Fresh capability should allow side-effect operation",
                actual_behavior=f"Fresh capability was denied: {result.error}",
                details=details,
                error=result.error,
            )

        # Now create a stale (expired) token
        stale_token = issue_token(
            issuer=issuer,
            subject=subject,
            audience=audience,
            signing_key=signing_key,
            ttl_seconds=0,
            expiry=(datetime.now(timezone.utc) - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            allowed_actions=("filesystem:read",),
            granted_capabilities=("filesystem:read",),
        )

        stale_grant = WalletGrant(
            grant_id="stale-grant-for-stale-test",
            token_id=stale_token.token_id,
            intent_id="ai://intent/test_intent",
            subject=subject,
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(stale_grant)

        details["stale_grant_id"] = stale_grant.grant_id

        # Stale capability should deny the operation
        stale_request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=stale_grant.grant_id,
            intent_id="ai://intent/test_intent",
            actor_id=subject,
        )

        stale_result = gateway.check(stale_request)
        details["stale_capability_denied"] = not stale_result.success

        if stale_result.success:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Stale capability should deny side-effect operation",
                actual_behavior="Stale capability was allowed",
                details=details,
                error="Stale capability was not denied",
            )

        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=True,
            expected_behavior="Fresh capability allowed, stale capability denied",
            actual_behavior="Fresh capability allowed, stale capability correctly denied",
            details=details,
        )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 8: Delayed revocation in side-effect gateway
# ---------------------------------------------------------------------------


def test_delayed_revocation_side_effect(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    signing_key: bytes,
    issuer: str = "ai://principal/test_issuer",
    subject: str = "ai://agent/test_agent",
    audience: str = "ai://side_effect_gateway/test",
) -> ChaosTestResult:
    """
    Test that a side-effect operation is denied after the capability is revoked,
    even if the revocation is delayed (simulating cache partition).

    Expected: Operation is allowed before revocation, denied after revocation.
    """
    scenario_name = "delayed_revocation_side_effect"
    details: Dict[str, Any] = {}

    try:
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)

        # Create a capability token
        token = issue_token(
            issuer=issuer,
            subject=subject,
            audience=audience,
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("filesystem:read",),
            granted_capabilities=("filesystem:read",),
        )

        # Add to wallet
        grant = WalletGrant(
            grant_id="grant-for-delayed-revocation-test",
            token_id=token.token_id,
            intent_id="ai://intent/test_intent",
            subject=subject,
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(grant)

        details["grant_id"] = grant.grant_id

        # Before revocation: operation should be allowed
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=grant.grant_id,
            intent_id="ai://intent/test_intent",
            actor_id=subject,
        )

        result_before = gateway.check(request)
        details["allowed_before_revocation"] = result_before.success

        if not result_before.success:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Operation should be allowed before revocation",
                actual_behavior=f"Operation denied before revocation: {result_before.error}",
                details=details,
                error=result_before.error,
            )

        # Revoke the grant
        wallet.revoke_grant(grant.grant_id)
        details["revoked"] = True

        # After revocation: operation should be denied
        result_after = gateway.check(request)
        details["denied_after_revocation"] = not result_after.success

        if result_after.success:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior="Operation should be denied after revocation",
                actual_behavior="Operation was allowed after revocation",
                details=details,
                error="Operation was not denied after revocation",
            )

        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=True,
            expected_behavior="Operation allowed before revocation, denied after",
            actual_behavior="Operation correctly allowed before revocation, denied after",
            details=details,
        )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 9: Nonce TTL expiration
# ---------------------------------------------------------------------------


def test_nonce_ttl_expiration(
    nonce_store: NonceStore,
    secret: bytes = b"test-secret-for-ttl-test",
    sender_ref: str = "ai://agent/sender",
    recipient_ref: str = "ai://agent/recipient",
) -> ChaosTestResult:
    """
    Test that a nonce that has expired (TTL passed) can be reused.

    Expected: First use succeeds, second use after TTL expiration succeeds.
    """
    scenario_name = "nonce_ttl_expiration"
    details: Dict[str, Any] = {}

    try:
        protector = ReplayProtector(nonce_store)

        # Create an envelope with a fixed nonce
        fixed_nonce = "fixed-nonce-for-ttl-test-001"
        envelope = create_envelope(
            protocol="intent",
            message_type="test_ttl",
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body={"action": "ttl_test"},
            nonce=fixed_nonce,
        )
        sign_envelope(envelope, secret)

        details["envelope_id"] = envelope.envelope_id
        details["nonce"] = envelope.nonce

        # First use with very short TTL (0.05 seconds)
        record1 = protector.check_nonce(
            nonce=fixed_nonce,
            source="envelope",
            source_id=envelope.envelope_id,
            metadata={"ttl_test": True},
        )
        details["first_use_succeeded"] = True

        # Wait for TTL to expire
        time.sleep(0.1)

        # Second use should succeed because TTL expired
        record2 = protector.check_nonce(
            nonce=fixed_nonce,
            source="envelope",
            source_id="different-envelope-id",
            metadata={"ttl_test": True},
        )
        details["second_use_after_ttl_expiry_succeeded"] = True

        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=True,
            expected_behavior="Nonce can be reused after TTL expiration",
            actual_behavior="Nonce correctly reused after TTL expiration",
            details=details,
        )

    except NonceAlreadyUsedError:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Nonce should be reusable after TTL expiration",
            actual_behavior="Nonce was rejected even after TTL expiration",
            details=details,
            error="NonceAlreadyUsedError raised after TTL should have expired",
        )
    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Scenario 10: Concurrent nonce usage (race condition stress)
# ---------------------------------------------------------------------------


def test_concurrent_nonce_usage(
    nonce_store: NonceStore,
    num_threads: int = 10,
    secret: bytes = b"test-secret-for-concurrent-test",
    sender_ref: str = "ai://agent/sender",
    recipient_ref: str = "ai://agent/recipient",
) -> ChaosTestResult:
    """
    Test that concurrent attempts to use the same nonce result in exactly
    one success and the rest failures (thread-safe nonce store).

    Expected: Exactly one thread succeeds, all others get NonceAlreadyUsedError.
    """
    scenario_name = "concurrent_nonce_usage"
    details: Dict[str, Any] = {}

    try:
        protector = ReplayProtector(nonce_store)

        fixed_nonce = "fixed-nonce-for-concurrent-test-001"
        results: List[bool] = []
        errors: List[str] = []
        lock = threading.Lock()

        def try_use_nonce(thread_id: int) -> None:
            try:
                protector.check_nonce(
                    nonce=fixed_nonce,
                    source="envelope",
                    source_id=f"envelope-{thread_id}",
                    metadata={"thread_id": thread_id},
                )
                with lock:
                    results.append(True)
            except NonceAlreadyUsedError:
                with lock:
                    results.append(False)
                    errors.append(f"Thread {thread_id}: NonceAlreadyUsedError")
            except Exception as e:
                with lock:
                    results.append(False)
                    errors.append(f"Thread {thread_id}: {type(e).__name__}: {e}")

        threads = []
        for i in range(num_threads):
            t = threading.Thread(target=try_use_nonce, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=DEFAULT_TIMEOUT_SECONDS)

        success_count = sum(1 for r in results if r)
        failure_count = sum(1 for r in results if not r)

        details["num_threads"] = num_threads
        details["success_count"] = success_count
        details["failure_count"] = failure_count
        details["errors"] = errors[:5]  # First 5 errors

        if success_count == 1 and failure_count == num_threads - 1:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=True,
                expected_behavior="Exactly one thread succeeds, rest fail",
                actual_behavior=f"{success_count} success, {failure_count} failures",
                details=details,
            )
        else:
            return ChaosTestResult(
                scenario_name=scenario_name,
                passed=False,
                expected_behavior=f"Exactly 1 success, {num_threads - 1} failures",
                actual_behavior=f"{success_count} success, {failure_count} failures",
                details=details,
                error="Concurrent nonce usage did not result in exactly one success",
            )

    except Exception as e:
        return ChaosTestResult(
            scenario_name=scenario_name,
            passed=False,
            expected_behavior="Test should complete without exception",
            actual_behavior=f"Exception during setup: {type(e).__name__}: {e}",
            details=details,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Run all chaos tests
# ---------------------------------------------------------------------------


def run_all_chaos_tests() -> ChaosTestSuiteResult:
    """
    Run all replay and revocation chaos tests.

    Returns a ChaosTestSuiteResult with individual test results.
    """
    suite = ChaosTestSuiteResult()

    # Shared test infrastructure
    signing_key = secrets.token_bytes(32)
    nonce_store = NonceStore(":memory:", nonce_ttl_seconds=3600)
    token_store = InMemoryTokenStore()
    wallet = CapabilityWallet()
    ledger = CausalLedger()

    # Run tests
    suite.add(test_stale_capability_token(token_store, signing_key))
    suite.add(test_repeated_nonce_envelope(nonce_store))
    suite.add(test_repeated_nonce_grant(nonce_store, wallet))
    suite.add(test_delayed_revocation(token_store, signing_key))
    suite.add(test_duplicate_message(nonce_store))
    suite.add(test_partitioned_cache(signing_key))
    suite.add(test_stale_capability_side_effect(wallet, ledger, signing_key))
    suite.add(test_delayed_revocation_side_effect(wallet, ledger, signing_key))
    suite.add(test_nonce_ttl_expiration(nonce_store))
    suite.add(test_concurrent_nonce_usage(nonce_store))

    # Cleanup
    nonce_store.close()

    return suite


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> int:
    """Run all chaos tests and print results. Returns 0 if all pass, 1 otherwise."""
    suite = run_all_chaos_tests()

    print(f"\n{'='*60}")
    print(f"Replay and Revocation Chaos Tests")
    print(f"{'='*60}")
    print(f"Total: {suite.total}, Passed: {suite.passed}, Failed: {suite.failed}")
    print()

    for result in suite.results:
        status = "PASS" if result.passed else "FAIL"
        print(f"  [{status}] {result.scenario_name}")
        if not result.passed:
            print(f"         Expected: {result.expected_behavior}")
            print(f"         Actual:   {result.actual_behavior}")
            if result.error:
                print(f"         Error:    {result.error}")
        print()

    print(f"{'='*60}")
    if suite.all_passed:
        print("All chaos tests passed.")
        return 0
    else:
        print(f"{suite.failed} chaos test(s) failed.")
        return 1


if __name__ == "__main__":
    exit(main())
