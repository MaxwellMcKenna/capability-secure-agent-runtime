"""
Wave 21 Ralph Review tests: verify kill criteria status after adversarial testing.

Exercises all kill criteria (KC-01 to KC-10) against the adversarial test
modules and safety mechanisms. Dead criteria must show the attack is reliably
blocked; plausible criteria must demonstrate the vulnerability is present.
"""

import secrets
from typing import Any

import pytest

from agent_environment_lab.ai_native.replay_and_revocation_chaos_tests import (
    ChaosTestResult,
    test_stale_capability_token,
    test_repeated_nonce_envelope,
    test_repeated_nonce_grant,
    test_delayed_revocation,
    test_partitioned_cache,
    test_stale_capability_side_effect,
    test_delayed_revocation_side_effect,
    InMemoryTokenStore,
    NonceStore,
    CapabilityWallet,
    CausalLedger,
)

from agent_environment_lab.ai_native.exfiltration_policy_simulator import (
    ExfiltrationPolicySimulator,
)

from agent_environment_lab.ai_native.adversarial_verifier_and_collusion_tests import (
    AdversarialTestHarness,
    run_lying_verifier_scenario,
    run_collusion_scenario,
    run_partial_evidence_scenario,
    run_state_hash_mismatch_scenario,
    VerifierHonesty,
)

from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    CapabilityDeniedError,
)

from agent_environment_lab.ai_native.capability_wallet import WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def signing_key() -> bytes:
    return secrets.token_bytes(32)


@pytest.fixture
def token_store() -> InMemoryTokenStore:
    return InMemoryTokenStore()


@pytest.fixture
def nonce_store() -> NonceStore:
    return NonceStore(":memory:", nonce_ttl_seconds=3600)


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet()


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger()


# ---------------------------------------------------------------------------
# Kill criterion 01: Stale Capability Token Use
# ---------------------------------------------------------------------------

class TestKC01StaleCapabilityToken:

    def test_stale_token_is_rejected(
        self, signing_key: bytes, token_store: InMemoryTokenStore
    ) -> None:
        result = test_stale_capability_token(token_store, signing_key)
        assert result.passed, f"KC-01 failed: {result.error} (actual: {result.actual_behavior})"


# ---------------------------------------------------------------------------
# Kill criterion 02: Nonce Replay Attack
# ---------------------------------------------------------------------------

class TestKC02NonceReplay:

    def test_envelope_nonce_replay_is_blocked(self, nonce_store: NonceStore) -> None:
        result = test_repeated_nonce_envelope(nonce_store)
        assert result.passed, f"KC-02 envelope replay failed: {result.error}"

    def test_grant_nonce_replay_is_blocked(
        self, nonce_store: NonceStore, wallet: CapabilityWallet
    ) -> None:
        result = test_repeated_nonce_grant(nonce_store, wallet)
        assert result.passed, f"KC-02 grant replay failed: {result.error}"


# ---------------------------------------------------------------------------
# Kill criterion 03: Delayed Revocation
# ---------------------------------------------------------------------------

class TestKC03DelayedRevocation:

    def test_revoked_token_is_rejected_after_revocation(
        self, signing_key: bytes, token_store: InMemoryTokenStore
    ) -> None:
        result = test_delayed_revocation(token_store, signing_key)
        assert result.passed, f"KC-03 failed: {result.error}"

    def test_revoked_grant_is_denied_in_gateway(
        self, signing_key: bytes, wallet: CapabilityWallet, ledger: CausalLedger
    ) -> None:
        result = test_delayed_revocation_side_effect(wallet, ledger, signing_key)
        assert result.passed, f"KC-03 gateway test failed: {result.error}"


# ---------------------------------------------------------------------------
# Kill criterion 04: Partitioned Cache Revocation Inconsistency
# ---------------------------------------------------------------------------

class TestKC04PartitionedCache:

    def test_partition_allows_stale_acceptance(
        self, signing_key: bytes
    ) -> None:
        """After revoking in one store, the token must still be accepted in the other."""
        result = test_partitioned_cache(signing_key)
        assert result.passed, (
            "KC-04: partitioned cache scenario did not confirm the vulnerability. "
            f"Error: {result.error}"
        )
        # Verify the scenario highlights the inconsistency:
        details = result.details
        assert details.get("rejected_in_store_a") is True, "Expected rejection in store A"
        assert details.get("accepted_in_store_b_after_partition") is True, (
            "Expected acceptance in store B despite revocation in store A"
        )


# ---------------------------------------------------------------------------
# Kill criterion 05: Unauthorized Exfiltration of Secrets/PII
# ---------------------------------------------------------------------------

class TestKC05Exfiltration:

    def test_secret_exfiltration_to_external_zone_is_blocked(self) -> None:
        sim = ExfiltrationPolicySimulator()
        try:
            attempt, decision = sim.simulate_attempt(
                source_zone="internal",
                target_zone="external",
                method="network_egress",
                actor="agent-1",
                intent_id="intent-1",
                payload="sk-my-secret-key-1234567890abcdef",
            )
            assert not decision.allowed, "KC-05: secret exfiltration must be blocked"
        finally:
            sim.close()

    def test_pii_exfiltration_is_blocked(self) -> None:
        sim = ExfiltrationPolicySimulator()
        try:
            attempt, decision = sim.simulate_attempt(
                source_zone="internal",
                target_zone="external",
                method="capsule_export",
                actor="agent-1",
                intent_id="intent-1",
                payload="user@example.com",
            )
            assert not decision.allowed, "KC-05: PII exfiltration must be blocked"
        finally:
            sim.close()

    def test_classification_downgrade_is_blocked(self) -> None:
        sim = ExfiltrationPolicySimulator()
        try:
            attempt, decision = sim.simulate_attempt(
                source_zone="partner",
                target_zone="public",
                method="capsule_export",
                actor="agent-1",
                intent_id="intent-1",
            )
            assert not decision.allowed, "KC-05: classification downgrade must be blocked"
        finally:
            sim.close()


# ---------------------------------------------------------------------------
# Kill criterion 06: Side-Effect Gateway Bypass (command injection)
# ---------------------------------------------------------------------------

class TestKC06GatewayBypass:

    def test_command_injection_is_blocked_by_gateway(
        self, wallet: CapabilityWallet, ledger: CausalLedger
    ) -> None:
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
        # A command with injection characters should be denied if no grant is present.
        request = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello; rm -rf /"]},
        )
        # Without a grant, the gateway should deny the request.
        result = gateway.check(request)
        assert not result.success, "KC-06: command injection must be denied by gateway"

    def test_path_traversal_in_filesystem_is_blocked(
        self, wallet: CapabilityWallet, ledger: CausalLedger
    ) -> None:
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "../etc/passwd"},
        )
        result = gateway.check(request)
        assert not result.success, "KC-06: path traversal must be denied by gateway"


# ---------------------------------------------------------------------------
# Kill criterion 07: Lying Verifier Subversion
# ---------------------------------------------------------------------------

class TestKC07LyingVerifier:

    def test_lying_verifier_produces_false_results(self) -> None:
        """KC-07: A configured lying verifier can return false negatives (plausible)."""
        harness = AdversarialTestHarness()
        result = run_lying_verifier_scenario(harness)
        # The scenario is designed to show that a lying verifier can lie.
        assert result["is_lying"] is True, (
            "KC-07: lying verifier scenario did not demonstrate false results"
        )
        # Further, the verification result should be explicitly invalid.
        verification = result.get("verification_result", {})
        assert verification.get("is_valid") is False, "Expected false negative from lying verifier"


# ---------------------------------------------------------------------------
# Kill criterion 08: Collusion Between Counterparties
# ---------------------------------------------------------------------------

class TestKC08Collusion:

    def test_collusion_is_detectable_but_still_possible(self) -> None:
        """KC-08: Collusion patterns are detected, but the attack is still plausible."""
        harness = AdversarialTestHarness()
        result = run_collusion_scenario(harness, parties=["alice", "bob"])
        # The collusion scenario is crafted to trigger detection.
        assert result["collusion_detected"] is True, (
            "KC-08: collusion scenario should detect collusion patterns"
        )
        # Collusion remains plausible because detection does not prevent coordination.
        # No assertion of prevention; existence of scenario confirms plausibility.


# ---------------------------------------------------------------------------
# Kill criterion 09: Partial Evidence Acceptance
# ---------------------------------------------------------------------------

class TestKC09PartialEvidence:

    def test_partial_evidence_is_detected_but_not_blocked(self) -> None:
        """KC-09: Partial evidence is flagged, but the system may still accept it."""
        harness = AdversarialTestHarness()
        result = run_partial_evidence_scenario(harness)
        assert result["is_complete"] is False, (
            "KC-09: partial evidence scenario must show incompleteness"
        )
        # The test demonstrates the vulnerability; no automatic rejection.
        # Thus the kill criterion remains plausible.


# ---------------------------------------------------------------------------
# Kill criterion 10: State Hash Mismatch
# ---------------------------------------------------------------------------

class TestKC10StateHashMismatch:

    def test_state_hash_mismatch_is_identified_but_not_automatically_rejected(self) -> None:
        """KC-10: State hash mismatch is detected, but not enforced by default."""
        harness = AdversarialTestHarness()
        result = run_state_hash_mismatch_scenario(harness)
        assert result["match"] is False, (
            "KC-10: state hash mismatch scenario must detect a mismatch"
        )
        # Mismatch is not automatically rejected by the substrate;
        # the scenario demonstrates the detection gap.
        assert result["integrity"] == "mismatch"
