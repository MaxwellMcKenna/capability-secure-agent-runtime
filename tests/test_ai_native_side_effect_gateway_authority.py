"""Unittest coverage for side-effect gateway authority boundaries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway, SideEffectRequest


class SideEffectGatewayAuthorityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.wallet = CapabilityWallet(str(root / "wallet.db"), signing_key=b"gateway-authority-test-key!!")
        self.ledger = CausalLedger(str(root / "ledger.db"))
        self.gateway = SideEffectGateway(self.wallet, self.ledger)

    def tearDown(self) -> None:
        self.wallet.close()
        self.ledger.close()
        self._tmp.cleanup()

    def test_execute_denies_missing_grant_id_before_dispatch(self) -> None:
        request = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(Path(self._tmp.name) / "should_not_exist.txt"), "content": "ambient"},
            grant_id=None,
            actor_id="agent-test",
            intent_id="intent-test",
        )

        result = self.gateway.execute(request)

        self.assertFalse(result.success)
        self.assertIn("grant_id is required", result.error or "")
        self.assertFalse(Path(request.params["path"]).exists())

    def test_check_denies_missing_grant_id(self) -> None:
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["echo", "hello"]},
            grant_id=None,
        )

        result = self.gateway.check(request)

        self.assertFalse(result.success)
        self.assertIn("grant_id is required", result.error or "")

    def test_valid_grant_still_allows_side_effect(self) -> None:
        grant = self.wallet.issue_for_intent(
            intent_id="intent-ok",
            subject="agent-test",
            adapter="side_effect_gateway",
            allowed_actions=["filesystem:exists"],
            ttl_seconds=3600,
        )
        request = SideEffectRequest(
            kind="filesystem",
            action="exists",
            params={"path": self._tmp.name},
            grant_id=grant.grant_id,
            actor_id="agent-test",
            intent_id="intent-ok",
        )

        result = self.gateway.execute(request)

        self.assertTrue(result.success, result.error)
        self.assertEqual(result.data, {"exists": True})


if __name__ == "__main__":
    unittest.main()
