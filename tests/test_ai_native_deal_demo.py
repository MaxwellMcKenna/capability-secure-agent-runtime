"""
Tests for the Two Computers Make A Deal demo.
"""

import sys
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native import (
    AgentPort,
    InProcessAgentTransport,
    IntentCellStore,
    StateCapsuleStore,
    CapabilityWallet,
    ContractStore,
    ShadowWorld,
)


class TestDealDemo(unittest.TestCase):
    """Test suite for the deal demo logic."""

    def test_demo_main_returns_success(self):
        """Demo main function returns/prints success without raising."""
        from run_ai_native_deal_demo import main
        result = main()
        assert result == 0, f"Expected exit code 0, got {result}"

    def test_contract_reaches_settled(self):
        """Contract reaches settled state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            contract_db = tmp_path / "contracts.db"
            contract_store = ContractStore(str(contract_db))

            # Create and run through full lifecycle
            contract = contract_store.create_draft(
                requester_id="requester",
                provider_id="provider",
                task="Test task",
                price=5.0,
                currency="FAKE",
            )
            contract_store.offer(contract.contract_id)
            contract_store.accept(contract.contract_id)
            contract_store.start(contract.contract_id)
            contract_store.submit_proof(contract.contract_id, {"result": "ok"}, passed=True)
            contract_store.mark_verified(contract.contract_id)
            contract_store.settle(contract.contract_id)

            settled = contract_store.require(contract.contract_id)
            assert settled.state == "settled", f"Expected 'settled', got '{settled.state}'"
            contract_store.close()

    def test_capsule_export_contains_intent_id_and_provenance(self):
        """Capsule export contains intent_id and provenance proving the deal."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            intent_db = tmp_path / "intents.db"
            capsule_db = tmp_path / "capsules.db"

            intent_store = IntentCellStore(str(intent_db))
            capsule_store = StateCapsuleStore(str(capsule_db))

            intent = intent_store.create(owner="test", goal="Test goal")
            capsule = capsule_store.create(
                owner="test",
                title="Test capsule",
                intent_id=intent.intent_id,
            )
            capsule_store.add_provenance(
                capsule.capsule_id,
                "contract_id",
                "test-contract-id",
            )
            exported = capsule_store.export(capsule.capsule_id)

            assert exported["intent_id"] == intent.intent_id, "Missing intent_id in export"
            assert "contract_id" in exported["provenance"], "Missing provenance in export"
            assert exported["provenance"]["contract_id"] == "test-contract-id"

            intent_store.close()
            capsule_store.close()

    def test_shadow_world_verifier(self):
        """ShadowWorld can create a branch and run a verifier."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            shadow = ShadowWorld(root=str(tmp_path / "shadow"))
            branch = shadow.create_branch(name="test-branch")
            script_path = Path(branch.root) / "test_verifier.py"
            script_path.write_text(
                '#!/usr/bin/env python3\n'
                'print("OK")\n'
                'import sys; sys.exit(0)\n'
            )
            result = shadow.run(branch.branch_id, [sys.executable, str(script_path)])
            assert result.returncode == 0, f"Verifier failed: {result.stderr}"
            assert "OK" in result.stdout

    def test_agent_port_contract_flow(self):
        """AgentPort can send contract.proposed and receive contract.accepted."""
        transport = InProcessAgentTransport()
        port = AgentPort(transport=transport)
        port.register_agent("alice", b"alice-secret")
        port.register_agent("bob", b"bob-secret")

        port.send(
            sender_id="alice",
            recipient_id="bob",
            message_type="contract.proposed",
            payload={"contract_id": "c1", "task": "test"},
        )
        port.send(
            sender_id="bob",
            recipient_id="alice",
            message_type="contract.accepted",
            payload={"contract_id": "c1", "status": "accepted"},
        )

        alice_msgs = port.receive_verified("alice")
        bob_msgs = port.receive_verified("bob")

        assert len(alice_msgs) == 1
        assert alice_msgs[0].message_type == "contract.accepted"
        assert len(bob_msgs) == 1
        assert bob_msgs[0].message_type == "contract.proposed"
