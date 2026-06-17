"""
Tests for browser_action_quarantine module.
"""

import unittest
from typing import Optional

from agent_environment_lab.ai_native.browser_action_quarantine import (
    BrowserActionRequest,
    BrowserActionResult,
    BrowserActionQuarantine,
    VALID_BROWSER_ACTION_KINDS,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
    compute_state_hash,
)


class TestBrowserActionQuarantine(unittest.TestCase):
    """Tests for the browser action quarantine."""

    def setUp(self) -> None:
        # Fresh in-memory stores
        self.wallet = CapabilityWallet(":memory:")  # type: ignore[arg-type]
        self.ledger = CausalLedger(":memory:")  # type: ignore[arg-type]
        self.attestation_store = VerifierAttestationStore(":memory:")

        # Create a quarantine with proof required
        self.quarantine = BrowserActionQuarantine(
            wallet=self.wallet,
            ledger=self.ledger,
            attestation_store=self.attestation_store,
            require_proof=True,
        )

        # Issue a default grant for testing
        self.grant = self.wallet.issue_for_intent(
            intent_id="test-intent",
            subject="test-subject",
            adapter="browser_action_quarantine",
            allowed_actions=["browser:navigate", "browser:click", "browser:input"],
        )

        # Create a valid passed attestation for proof (use a valid object ref)
        self.passed_attestation = create_attestation(
            verifier_id="test-verifier",
            verifier_name="TestVerifier",
            object_ref="ai://capability/browser_navigate",
            state_hash=compute_state_hash({"allowed": True}),
            passed=True,
        )
        self.attestation_store.store(self.passed_attestation)

    def tearDown(self) -> None:
        self.wallet.close()
        self.ledger.close()
        self.attestation_store.close()

    # ------------------------------------------------------------------
    # Success cases
    # ------------------------------------------------------------------

    def test_execute_navigate_success_with_attestation(self) -> None:
        """Navigate with valid grant and attestation should succeed."""
        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=self.grant.grant_id,
            attestation_id=self.passed_attestation.attestation_id,
        )
        result = self.quarantine.execute(request)
        self.assertTrue(result.success, f"Expected success, got: {result.error}")
        self.assertIsNotNone(result.data)
        self.assertEqual(result.data["status"], "navigated")  # type: ignore[index]
        self.assertEqual(result.data["url"], "https://example.com")  # type: ignore[index]
        self.assertIsNotNone(result.event_id)

    def test_execute_without_proof_when_not_required(self) -> None:
        """When proof is not required, missing attestation_id is allowed."""
        quarantine = BrowserActionQuarantine(
            wallet=self.wallet,
            ledger=self.ledger,
            attestation_store=self.attestation_store,
            require_proof=False,
        )
        request = BrowserActionRequest(
            action_kind="click",
            selector="button.submit",
            grant_id=self.grant.grant_id,
            # no attestation_id
        )
        result = quarantine.execute(request)
        self.assertTrue(result.success)
        self.assertEqual(result.data["status"], "clicked")  # type: ignore[index]

    def test_execute_creates_execution_attestation(self) -> None:
        """After successful execution an execution attestation is stored."""
        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=self.grant.grant_id,
            attestation_id=self.passed_attestation.attestation_id,
        )
        result = self.quarantine.execute(request)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.attestation_id)
        # Verify it can be retrieved
        attestation = self.attestation_store.require(result.attestation_id)
        self.assertTrue(attestation.passed)

    # ------------------------------------------------------------------
    # Denial / failure cases
    # ------------------------------------------------------------------

    def test_denied_by_grant(self) -> None:
        """Action not in allowed_actions should be denied."""
        # Grant only allows navigate, click, input; try screenshot.
        request = BrowserActionRequest(
            action_kind="screenshot",
            grant_id=self.grant.grant_id,
            attestation_id=self.passed_attestation.attestation_id,
        )
        result = self.quarantine.execute(request)
        self.assertFalse(result.success)
        self.assertIn("denied", result.error.lower())

    def test_denied_by_revoked_grant(self) -> None:
        """Revoked grant must be denied."""
        self.wallet.revoke(self.grant.grant_id, reason="test")
        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=self.grant.grant_id,
            attestation_id=self.passed_attestation.attestation_id,
        )
        result = self.quarantine.execute(request)
        self.assertFalse(result.success)
        self.assertIn("revoked", result.error.lower())

    def test_missing_proof_when_required(self) -> None:
        """If proof is required and missing, fail."""
        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=self.grant.grant_id,
            # no attestation_id
        )
        result = self.quarantine.execute(request)
        self.assertFalse(result.success)
        self.assertIn("no attestation_id", result.error.lower())

    def test_invalid_proof_not_passed(self) -> None:
        """Attestation that did not pass should be rejected."""
        failed_attest = create_attestation(
            verifier_id="test-verifier",
            verifier_name="TestVerifier",
            object_ref="ai://capability/browser_navigate",
            state_hash=compute_state_hash({"allowed": False}),
            passed=False,
        )
        self.attestation_store.store(failed_attest)

        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=self.grant.grant_id,
            attestation_id=failed_attest.attestation_id,
        )
        result = self.quarantine.execute(request)
        self.assertFalse(result.success)
        self.assertIn("not in passed state", result.error.lower())

    def test_unknown_action_kind_raises(self) -> None:
        """Unknown action kind must raise ValueError."""
        with self.assertRaises(ValueError):
            self.quarantine.execute(
                BrowserActionRequest(
                    action_kind="hack_the_planet",
                    grant_id=self.grant.grant_id,
                )
            )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_request_serialization_roundtrip(self) -> None:
        """BrowserActionRequest can round-trip through dict."""
        original = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id="grant-123",
            attestation_id="attest-456",
            metadata={"note": "test"},
        )
        d = original.to_dict()
        restored = BrowserActionRequest.from_dict(d)
        self.assertEqual(original, restored)

    def test_result_serialization_roundtrip(self) -> None:
        """BrowserActionResult can round-trip through dict."""
        original = BrowserActionResult(
            success=True,
            action_kind="navigate",
            data={"url": "https://example.com"},
            event_id="evt-1",
            attestation_id="att-2",
        )
        d = original.to_dict()
        restored = BrowserActionResult.from_dict(d)
        self.assertEqual(original, restored)

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_no_ambient_session_state(self) -> None:
        """Ensure that repeated executions do not carry over state."""
        # First navigation
        req1 = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=self.grant.grant_id,
            attestation_id=self.passed_attestation.attestation_id,
        )
        result1 = self.quarantine.execute(req1)
        self.assertTrue(result1.success)

        # Second navigation – fresh attestation (we'll create a new one)
        new_attest = create_attestation(
            verifier_id="test-verifier",
            verifier_name="TestVerifier",
            object_ref="ai://capability/browser_navigate",
            state_hash=compute_state_hash({"allowed": True}),
            passed=True,
        )
        self.attestation_store.store(new_attest)

        req2 = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://other.com",
            grant_id=self.grant.grant_id,
            attestation_id=new_attest.attestation_id,
        )
        result2 = self.quarantine.execute(req2)
        self.assertTrue(result2.success, f"Second execution failed: {result2.error}")
        # Both should produce different event_ids
        self.assertNotEqual(result1.event_id, result2.event_id)

    def test_missing_grant_id_immediately_fails(self) -> None:
        """Empty grant_id should fail immediately."""
        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id="",
        )
        result = self.quarantine.execute(request)
        self.assertFalse(result.success)
        self.assertIn("Missing grant_id", result.error)


if __name__ == "__main__":
    unittest.main()
