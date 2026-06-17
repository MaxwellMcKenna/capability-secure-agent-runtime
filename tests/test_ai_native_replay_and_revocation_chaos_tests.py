"""
Tests for the replay and revocation chaos test module.

Verifies that each chaos test scenario produces the expected results
and that the test infrastructure is working correctly.
"""

from __future__ import annotations

import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.replay_and_revocation_chaos_tests import (
    ChaosTestResult,
    ChaosTestSuiteResult,
    test_stale_capability_token,
    test_repeated_nonce_envelope,
    test_repeated_nonce_grant,
    test_delayed_revocation,
    test_duplicate_message,
    test_partitioned_cache,
    test_stale_capability_side_effect,
    test_delayed_revocation_side_effect,
    test_nonce_ttl_expiration,
    test_concurrent_nonce_usage,
    run_all_chaos_tests,
)
from agent_environment_lab.ai_native.capability_token import (
    InMemoryTokenStore,
    issue_token,
    validate_token,
    TokenExpiredError,
    TokenRevokedError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope,
    sign_envelope,
    envelope_to_dict,
    envelope_from_dict,
)
from agent_environment_lab.ai_native.replay_protection import (
    NonceStore,
    ReplayProtector,
    NonceAlreadyUsedError,
)
from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def signing_key() -> bytes:
    return secrets.token_bytes(32)


@pytest.fixture
def nonce_store() -> NonceStore:
    return NonceStore(":memory:", nonce_ttl_seconds=3600)


@pytest.fixture
def token_store() -> InMemoryTokenStore:
    return InMemoryTokenStore()


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet()


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger()


# ---------------------------------------------------------------------------
# Test: ChaosTestResult dataclass
# ---------------------------------------------------------------------------


class TestChaosTestResult:
    """Tests for the ChaosTestResult dataclass."""

    def test_create_passed_result(self) -> None:
        result = ChaosTestResult(
            scenario_name="test_scenario",
            passed=True,
            expected_behavior="Should pass",
            actual_behavior="Passed",
            details={"key": "value"},
        )
        assert result.scenario_name == "test_scenario"
        assert result.passed is True
        assert result.expected_behavior == "Should pass"
        assert result.actual_behavior == "Passed"
        assert result.details == {"key": "value"}
        assert result.error is None

    def test_create_failed_result(self) -> None:
        result = ChaosTestResult(
            scenario_name="test_scenario",
            passed=False,
            expected_behavior="Should pass",
            actual_behavior="Failed",
            details={},
            error="Something went wrong",
        )
        assert result.passed is False
        assert result.error == "Something went wrong"

    def test_create_with_defaults(self) -> None:
        result = ChaosTestResult(
            scenario_name="test",
            passed=True,
            expected_behavior="pass",
            actual_behavior="pass",
        )
        assert result.details == {}
        assert result.error is None


# ---------------------------------------------------------------------------
# Test: ChaosTestSuiteResult
# ---------------------------------------------------------------------------


class TestChaosTestSuiteResult:
    """Tests for the ChaosTestSuiteResult dataclass."""

    def test_empty_suite(self) -> None:
        suite = ChaosTestSuiteResult()
        assert suite.total == 0
        assert suite.passed == 0
        assert suite.failed == 0
        assert suite.all_passed is True

    def test_add_passed_result(self) -> None:
        suite = ChaosTestSuiteResult()
        result = ChaosTestResult(
            scenario_name="test",
            passed=True,
            expected_behavior="pass",
            actual_behavior="pass",
        )
        suite.add(result)
        assert suite.total == 1
        assert suite.passed == 1
        assert suite.failed == 0
        assert suite.all_passed is True

    def test_add_failed_result(self) -> None:
        suite = ChaosTestSuiteResult()
        result = ChaosTestResult(
            scenario_name="test",
            passed=False,
            expected_behavior="pass",
            actual_behavior="fail",
            error="error",
        )
        suite.add(result)
        assert suite.total == 1
        assert suite.passed == 0
        assert suite.failed == 1
        assert suite.all_passed is False

    def test_multiple_results(self) -> None:
        suite = ChaosTestSuiteResult()
        for i in range(5):
            suite.add(ChaosTestResult(
                scenario_name=f"test_{i}",
                passed=i % 2 == 0,
                expected_behavior="pass",
                actual_behavior="pass" if i % 2 == 0 else "fail",
            ))
        assert suite.total == 5
        assert suite.passed == 3  # indices 0, 2, 4
        assert suite.failed == 2  # indices 1, 3
        assert suite.all_passed is False


# ---------------------------------------------------------------------------
# Test: stale_capability_token
# ---------------------------------------------------------------------------


class TestStaleCapabilityToken:
    """Tests for the stale capability token scenario."""

    def test_token_accepted_before_expiry(self, signing_key: bytes, token_store: InMemoryTokenStore) -> None:
        """Token should be accepted before expiry."""
        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://verifier/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
        )
        token_store.add(token)

        # Should not raise
        validate_token(
            token,
            expected_audience="ai://verifier/test",
            verification_keys={"ai://principal/test": signing_key},
            revocation_check=token_store.is_revoked,
        )

    def test_token_rejected_after_expiry(self, signing_key: bytes, token_store: InMemoryTokenStore) -> None:
        """Token should be rejected after expiry."""
        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://verifier/test",
            signing_key=signing_key,
            ttl_seconds=0,
            expiry=(datetime.now(timezone.utc) - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            allowed_actions=("read",),
        )
        token_store.add(token)

        with pytest.raises(TokenExpiredError):
            validate_token(
                token,
                expected_audience="ai://verifier/test",
                verification_keys={"ai://principal/test": signing_key},
                revocation_check=token_store.is_revoked,
            )

    def test_scenario_passes(self, signing_key: bytes, token_store: InMemoryTokenStore) -> None:
        """The full scenario should pass."""
        result = test_stale_capability_token(token_store, signing_key)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: repeated_nonce_envelope
# ---------------------------------------------------------------------------


class TestRepeatedNonceEnvelope:
    """Tests for the repeated nonce envelope scenario."""

    def test_first_use_succeeds(self, nonce_store: NonceStore) -> None:
        """First use of a nonce should succeed."""
        protector = ReplayProtector(nonce_store)
        envelope = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref="ai://agent/sender",
            recipient_ref="ai://agent/recipient",
            body={"action": "test"},
            nonce="test-nonce-001",
        )
        sign_envelope(envelope, b"test-secret")
        record = protector.check_envelope(envelope)
        assert record.nonce == "test-nonce-001"
        assert record.source == "envelope"

    def test_second_use_fails(self, nonce_store: NonceStore) -> None:
        """Second use of the same nonce should fail."""
        protector = ReplayProtector(nonce_store)
        envelope = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref="ai://agent/sender",
            recipient_ref="ai://agent/recipient",
            body={"action": "test"},
            nonce="test-nonce-002",
        )
        sign_envelope(envelope, b"test-secret")

        # First use succeeds
        protector.check_envelope(envelope)

        # Second use fails
        with pytest.raises(NonceAlreadyUsedError):
            protector.check_envelope(envelope)

    def test_scenario_passes(self, nonce_store: NonceStore) -> None:
        """The full scenario should pass."""
        result = test_repeated_nonce_envelope(nonce_store)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: repeated_nonce_grant
# ---------------------------------------------------------------------------


class TestRepeatedNonceGrant:
    """Tests for the repeated nonce grant scenario."""

    def test_first_grant_succeeds(self, nonce_store: NonceStore, wallet: CapabilityWallet) -> None:
        """First use of a grant_id should succeed."""
        protector = ReplayProtector(nonce_store)
        grant = WalletGrant(
            grant_id="test-grant-001",
            token_id="test-token",
            intent_id="ai://intent/test",
            subject="ai://agent/test",
            adapter="test",
            allowed_actions=("read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        record = protector.check_grant(grant)
        assert record.nonce == "test-grant-001"
        assert record.source == "capability"

    def test_second_grant_fails(self, nonce_store: NonceStore, wallet: CapabilityWallet) -> None:
        """Second use of the same grant_id should fail."""
        protector = ReplayProtector(nonce_store)
        grant = WalletGrant(
            grant_id="test-grant-002",
            token_id="test-token",
            intent_id="ai://intent/test",
            subject="ai://agent/test",
            adapter="test",
            allowed_actions=("read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # First use succeeds
        protector.check_grant(grant)

        # Second use fails
        with pytest.raises(NonceAlreadyUsedError):
            protector.check_grant(grant)

    def test_scenario_passes(self, nonce_store: NonceStore, wallet: CapabilityWallet) -> None:
        """The full scenario should pass."""
        result = test_repeated_nonce_grant(nonce_store, wallet)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: delayed_revocation
# ---------------------------------------------------------------------------


class TestDelayedRevocation:
    """Tests for the delayed revocation scenario."""

    def test_token_accepted_before_revocation(self, signing_key: bytes, token_store: InMemoryTokenStore) -> None:
        """Token should be accepted before revocation."""
        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://verifier/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
        )
        token_store.add(token)

        # Should not raise
        validate_token(
            token,
            expected_audience="ai://verifier/test",
            verification_keys={"ai://principal/test": signing_key},
            revocation_check=token_store.is_revoked,
        )

    def test_token_rejected_after_revocation(self, signing_key: bytes, token_store: InMemoryTokenStore) -> None:
        """Token should be rejected after revocation."""
        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://verifier/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
        )
        token_store.add(token)
        token_store.revoke(token.token_id)

        with pytest.raises(TokenRevokedError):
            validate_token(
                token,
                expected_audience="ai://verifier/test",
                verification_keys={"ai://principal/test": signing_key},
                revocation_check=token_store.is_revoked,
            )

    def test_scenario_passes(self, signing_key: bytes, token_store: InMemoryTokenStore) -> None:
        """The full scenario should pass."""
        result = test_delayed_revocation(token_store, signing_key)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: duplicate_message
# ---------------------------------------------------------------------------


class TestDuplicateMessage:
    """Tests for the duplicate message scenario."""

    def test_first_delivery_succeeds(self, nonce_store: NonceStore) -> None:
        """First delivery of an envelope should succeed."""
        protector = ReplayProtector(nonce_store)
        envelope = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref="ai://agent/sender",
            recipient_ref="ai://agent/recipient",
            body={"action": "test"},
        )
        sign_envelope(envelope, b"test-secret")
        record = protector.check_envelope(envelope)
        assert record is not None

    def test_second_delivery_fails(self, nonce_store: NonceStore) -> None:
        """Second delivery of the same envelope should fail."""
        protector = ReplayProtector(nonce_store)
        envelope = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref="ai://agent/sender",
            recipient_ref="ai://agent/recipient",
            body={"action": "test"},
        )
        sign_envelope(envelope, b"test-secret")

        # First delivery succeeds
        protector.check_envelope(envelope)

        # Second delivery fails
        with pytest.raises(NonceAlreadyUsedError):
            protector.check_envelope(envelope)

    def test_scenario_passes(self, nonce_store: NonceStore) -> None:
        """The full scenario should pass."""
        result = test_duplicate_message(nonce_store)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: partitioned_cache
# ---------------------------------------------------------------------------


class TestPartitionedCache:
    """Tests for the partitioned cache scenario."""

    def test_token_accepted_in_both_stores(self, signing_key: bytes) -> None:
        """Token should be accepted in both stores before revocation."""
        store_a = InMemoryTokenStore()
        store_b = InMemoryTokenStore()

        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://verifier/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
        )
        store_a.add(token)
        store_b.add(token)

        # Both should accept
        validate_token(
            token,
            expected_audience="ai://verifier/test",
            verification_keys={"ai://principal/test": signing_key},
            revocation_check=store_a.is_revoked,
        )
        validate_token(
            token,
            expected_audience="ai://verifier/test",
            verification_keys={"ai://principal/test": signing_key},
            revocation_check=store_b.is_revoked,
        )

    def test_token_rejected_in_one_store_after_partition(self, signing_key: bytes) -> None:
        """Token should be rejected in store A but accepted in store B after partition."""
        store_a = InMemoryTokenStore()
        store_b = InMemoryTokenStore()

        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://verifier/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("read",),
        )
        store_a.add(token)
        store_b.add(token)

        # Revoke in store A only
        store_a.revoke(token.token_id)

        # Store A should reject
        with pytest.raises(TokenRevokedError):
            validate_token(
                token,
                expected_audience="ai://verifier/test",
                verification_keys={"ai://principal/test": signing_key},
                revocation_check=store_a.is_revoked,
            )

        # Store B should still accept
        validate_token(
            token,
            expected_audience="ai://verifier/test",
            verification_keys={"ai://principal/test": signing_key},
            revocation_check=store_b.is_revoked,
        )

    def test_scenario_passes(self, signing_key: bytes) -> None:
        """The full scenario should pass."""
        result = test_partitioned_cache(signing_key)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: stale_capability_side_effect
# ---------------------------------------------------------------------------


class TestStaleCapabilitySideEffect:
    """Tests for the stale capability side-effect scenario."""

    def test_fresh_capability_allows_operation(
        self, wallet: CapabilityWallet, ledger: CausalLedger, signing_key: bytes
    ) -> None:
        """Fresh capability should allow the operation."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)

        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://side_effect_gateway/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("filesystem:read",),
        )

        grant = WalletGrant(
            grant_id="test-fresh-grant",
            token_id=token.token_id,
            intent_id="ai://intent/test",
            subject="ai://agent/test",
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(grant)

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=grant.grant_id,
            intent_id="ai://intent/test",
            actor_id="ai://agent/test",
        )

        result = gateway.check(request)
        assert result.success, f"Fresh capability denied: {result.error}"

    def test_stale_capability_denies_operation(
        self, wallet: CapabilityWallet, ledger: CausalLedger, signing_key: bytes
    ) -> None:
        """Stale capability should deny the operation."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)

        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://side_effect_gateway/test",
            signing_key=signing_key,
            ttl_seconds=0,
            expiry=(datetime.now(timezone.utc) - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            allowed_actions=("filesystem:read",),
        )

        grant = WalletGrant(
            grant_id="test-stale-grant",
            token_id=token.token_id,
            intent_id="ai://intent/test",
            subject="ai://agent/test",
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(grant)

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=grant.grant_id,
            intent_id="ai://intent/test",
            actor_id="ai://agent/test",
        )

        result = gateway.check(request)
        assert not result.success, "Stale capability should be denied"

    def test_scenario_passes(
        self, wallet: CapabilityWallet, ledger: CausalLedger, signing_key: bytes
    ) -> None:
        """The full scenario should pass."""
        result = test_stale_capability_side_effect(wallet, ledger, signing_key)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: delayed_revocation_side_effect
# ---------------------------------------------------------------------------


class TestDelayedRevocationSideEffect:
    """Tests for the delayed revocation side-effect scenario."""

    def test_operation_allowed_before_revocation(
        self, wallet: CapabilityWallet, ledger: CausalLedger, signing_key: bytes
    ) -> None:
        """Operation should be allowed before revocation."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)

        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://side_effect_gateway/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("filesystem:read",),
        )

        grant = WalletGrant(
            grant_id="test-revocation-grant-before",
            token_id=token.token_id,
            intent_id="ai://intent/test",
            subject="ai://agent/test",
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(grant)

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=grant.grant_id,
            intent_id="ai://intent/test",
            actor_id="ai://agent/test",
        )

        result = gateway.check(request)
        assert result.success, f"Operation denied before revocation: {result.error}"

    def test_operation_denied_after_revocation(
        self, wallet: CapabilityWallet, ledger: CausalLedger, signing_key: bytes
    ) -> None:
        """Operation should be denied after revocation."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)

        token = issue_token(
            issuer="ai://principal/test",
            subject="ai://agent/test",
            audience="ai://side_effect_gateway/test",
            signing_key=signing_key,
            ttl_seconds=3600,
            allowed_actions=("filesystem:read",),
        )

        grant = WalletGrant(
            grant_id="test-revocation-grant-after",
            token_id=token.token_id,
            intent_id="ai://intent/test",
            subject="ai://agent/test",
            adapter="side_effect_gateway",
            allowed_actions=("filesystem:read",),
            caveats=(),
            status="active",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        wallet.add_grant(grant)

        # Revoke the grant
        wallet.revoke_grant(grant.grant_id)

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id=grant.grant_id,
            intent_id="ai://intent/test",
            actor_id="ai://agent/test",
        )

        result = gateway.check(request)
        assert not result.success, "Operation should be denied after revocation"

    def test_scenario_passes(
        self, wallet: CapabilityWallet, ledger: CausalLedger, signing_key: bytes
    ) -> None:
        """The full scenario should pass."""
        result = test_delayed_revocation_side_effect(wallet, ledger, signing_key)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: nonce_ttl_expiration
# ---------------------------------------------------------------------------


class TestNonceTtlExpiration:
    """Tests for the nonce TTL expiration scenario."""

    def test_nonce_reusable_after_ttl(self, nonce_store: NonceStore) -> None:
        """Nonce should be reusable after TTL expiration."""
        protector = ReplayProtector(nonce_store)

        # Use a nonce with very short TTL
        protector.check_nonce(
            nonce="ttl-test-nonce",
            source="test",
            source_id="source-1",
        )

        # Wait for TTL to expire (default is 3600s, so we need to use a store with short TTL)
        # Instead, we test with a store that has a very short TTL
        short_ttl_store = NonceStore(":memory:", nonce_ttl_seconds=0)
        short_protector = ReplayProtector(short_ttl_store)

        # First use
        short_protector.check_nonce(
            nonce="short-ttl-nonce",
            source="test",
            source_id="source-1",
        )

        # Second use with different source_id should succeed because TTL is 0
        # (nonce expires immediately)
        short_protector.check_nonce(
            nonce="short-ttl-nonce",
            source="test",
            source_id="source-2",
        )

        short_ttl_store.close()

    def test_scenario_passes(self, nonce_store: NonceStore) -> None:
        """The full scenario should pass."""
        result = test_nonce_ttl_expiration(nonce_store)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: concurrent_nonce_usage
# ---------------------------------------------------------------------------


class TestConcurrentNonceUsage:
    """Tests for the concurrent nonce usage scenario."""

    def test_exactly_one_success(self, nonce_store: NonceStore) -> None:
        """Exactly one thread should succeed when using the same nonce concurrently."""
        protector = ReplayProtector(nonce_store)
        fixed_nonce = "concurrent-test-nonce-001"
        results: List[bool] = []
        lock = threading.Lock()

        def try_use() -> None:
            try:
                protector.check_nonce(
                    nonce=fixed_nonce,
                    source="test",
                    source_id=f"thread-{id(threading.current_thread())}",
                )
                with lock:
                    results.append(True)
            except NonceAlreadyUsedError:
                with lock:
                    results.append(False)

        threads = []
        for _ in range(5):
            t = threading.Thread(target=try_use)
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=5)

        success_count = sum(1 for r in results if r)
        assert success_count == 1, f"Expected 1 success, got {success_count}"

    def test_scenario_passes(self, nonce_store: NonceStore) -> None:
        """The full scenario should pass."""
        result = test_concurrent_nonce_usage(nonce_store)
        assert result.passed, f"Scenario failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: run_all_chaos_tests
# ---------------------------------------------------------------------------


class TestRunAllChaosTests:
    """Tests for the run_all_chaos_tests function."""

    def test_all_tests_run(self) -> None:
        """All chaos tests should run and produce results."""
        suite = run_all_chaos_tests()
        assert suite.total > 0, "No tests were run"
        assert suite.total == suite.passed + suite.failed

    def test_all_tests_pass(self) -> None:
        """All chaos tests should pass."""
        suite = run_all_chaos_tests()
        assert suite.all_passed, f"{suite.failed} test(s) failed"
        for result in suite.results:
            assert result.passed, f"Test {result.scenario_name} failed: {result.error}"


# ---------------------------------------------------------------------------
# Test: serialization round-trip
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of test artifacts."""

    def test_chaos_test_result_serialization(self) -> None:
        """ChaosTestResult should be JSON-serializable."""
        result = ChaosTestResult(
            scenario_name="test",
            passed=True,
            expected_behavior="pass",
            actual_behavior="pass",
            details={"key": "value"},
            error=None,
        )
        import json
        data = json.dumps({
            "scenario_name": result.scenario_name,
            "passed": result.passed,
            "expected_behavior": result.expected_behavior,
            "actual_behavior": result.actual_behavior,
            "details": result.details,
            "error": result.error,
        })
        parsed = json.loads(data)
        assert parsed["scenario_name"] == "test"
        assert parsed["passed"] is True
        assert parsed["details"]["key"] == "value"

    def test_chaos_test_suite_result_serialization(self) -> None:
        """ChaosTestSuiteResult should be JSON-serializable."""
        suite = ChaosTestSuiteResult()
        suite.add(ChaosTestResult(
            scenario_name="test1",
            passed=True,
            expected_behavior="pass",
            actual_behavior="pass",
        ))
        suite.add(ChaosTestResult(
            scenario_name="test2",
            passed=False,
            expected_behavior="pass",
            actual_behavior="fail",
            error="error",
        ))

        import json
        data = json.dumps({
            "total": suite.total,
            "passed": suite.passed,
            "failed": suite.failed,
            "all_passed": suite.all_passed,
            "results": [
                {
                    "scenario_name": r.scenario_name,
                    "passed": r.passed,
                }
                for r in suite.results
            ],
        })
        parsed = json.loads(data)
        assert parsed["total"] == 2
        assert parsed["passed"] == 1
        assert parsed["failed"] == 1
        assert parsed["all_passed"] is False
        assert len(parsed["results"]) == 2


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in chaos test scenarios."""

    def test_empty_nonce_rejected(self, nonce_store: NonceStore) -> None:
        """Empty nonce should be rejected."""
        protector = ReplayProtector(nonce_store)
        envelope = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref="ai://agent/sender",
            recipient_ref="ai://agent/recipient",
            body={},
            nonce="",
        )
        sign_envelope(envelope, b"test-secret")

        from agent_environment_lab.ai_native.replay_protection import ReplayProtectionError
        with pytest.raises(ReplayProtectionError):
            protector.check_envelope(envelope)

    def test_nonexistent_grant_rejected(self, wallet: CapabilityWallet, ledger: CausalLedger) -> None:
        """Non-existent grant should be rejected."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "."},
            grant_id="nonexistent-grant",
            intent_id="ai://intent/test",
            actor_id="ai://agent/test",
        )

        from agent_environment_lab.ai_native.side_effect_gateway import CapabilityDeniedError
        with pytest.raises(CapabilityDeniedError):
            gateway.execute(request)

    def test_unknown_side_effect_kind_rejected(self, wallet: CapabilityWallet, ledger: CausalLedger) -> None:
        """Unknown side-effect kind should be rejected."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
        request = SideEffectRequest(
            kind="unknown_kind",
            action="test",
            params={},
        )

        from agent_environment_lab.ai_native.side_effect_gateway import UnknownSideEffectKindError
        with pytest.raises(UnknownSideEffectKindError):
            gateway.execute(request)
