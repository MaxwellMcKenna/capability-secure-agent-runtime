#!/usr/bin/env python3
"""
Two Computers Make A Deal demo.

Demonstrates the first integrated AI-native demo:
1. Create requester and provider agents using AgentPort.
2. Create an IntentCell.
3. Create a StateCapsule attached to that intent.
4. Issue a bounded CapabilityWallet grant for branch execution.
5. Create a Contract for provider work.
6. Send contract.proposed over AgentPort.
7. Provider accepts.
8. ShadowWorld creates a branch and runs a tiny verifier.
9. Contract proof is submitted and verified.
10. Contract settles fake credits.
11. StateCapsule is exported.

Prints clear PASS lines and exits 0.
No real money, no network, no external side effects outside temp dirs.
"""

import json
import sys
import tempfile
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


def main() -> int:
    """Run the Two Computers Make A Deal demo."""
    print("=== Two Computers Make A Deal Demo ===")

    # Use temp directories for all stores
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # 1. Create requester and provider agents using AgentPort
        transport = InProcessAgentTransport()
        port = AgentPort(transport=transport)
        requester_id = "requester-agent"
        provider_id = "provider-agent"
        port.register_agent(requester_id, b"requester-secret")
        port.register_agent(provider_id, b"provider-secret")
        print("PASS: Agents created and registered")

        # 2. Create an IntentCell
        intent_db = tmp_path / "intents.db"
        intent_store = IntentCellStore(str(intent_db))
        intent = intent_store.create(
            owner=requester_id,
            goal="Run a tiny verification script to prove the deal",
        )
        print(f"PASS: IntentCell created: {intent.intent_id}")

        # 3. Create a StateCapsule attached to that intent
        capsule_db = tmp_path / "capsules.db"
        capsule_store = StateCapsuleStore(str(capsule_db))
        capsule = capsule_store.create(
            owner=requester_id,
            title="Deal verification capsule",
            intent_id=intent.intent_id,
        )
        print(f"PASS: StateCapsule created: {capsule.capsule_id}")

        # 4. Issue a bounded CapabilityWallet grant for branch execution
        wallet_db = tmp_path / "wallet.db"
        wallet = CapabilityWallet(str(wallet_db))
        grant = wallet.issue_for_intent(
            intent_id=intent.intent_id,
            subject=requester_id,
            adapter="shadow_world",
            allowed_actions=("create_branch", "run", "verify", "commit"),
            granted_capabilities=("execute",),
            ttl_seconds=3600,
        )
        print(f"PASS: CapabilityWallet grant issued: {grant.grant_id}")

        # 5. Create a Contract for provider work
        contract_db = tmp_path / "contracts.db"
        contract_store = ContractStore(str(contract_db))
        contract = contract_store.create_draft(
            requester_id=requester_id,
            provider_id=provider_id,
            task="Run a tiny verification script and return proof",
            price=10.0,
            currency="FAKE",
            authority_grant_id=grant.grant_id,
            verifier="self",
        )
        print(f"PASS: Contract created: {contract.contract_id}")

        # 6. Send contract.proposed over AgentPort
        port.send(
            sender_id=requester_id,
            recipient_id=provider_id,
            message_type="contract.proposed",
            payload={"contract_id": contract.contract_id, "task": contract.task},
        )
        print("PASS: contract.proposed sent")

        # 7. Provider accepts
        contract_store.offer(contract.contract_id)
        contract_store.accept(contract.contract_id)
        contract_store.start(contract.contract_id)
        port.send(
            sender_id=provider_id,
            recipient_id=requester_id,
            message_type="contract.accepted",
            payload={"contract_id": contract.contract_id, "status": "accepted"},
        )
        print("PASS: Provider accepted contract")

        # 8. ShadowWorld creates a branch and runs a tiny verifier
        shadow = ShadowWorld(root=str(tmp_path / "shadow"))
        branch = shadow.create_branch(name="deal-branch")
        # Write a tiny verification script
        script_path = Path(branch.root) / "verify_deal.py"
        script_path.write_text(
            '#!/usr/bin/env python3\n'
            'import sys\n'
            '# Tiny verifier: always passes for demo\n'
            'print("VERIFICATION PASSED")\n'
            'sys.exit(0)\n'
        )
        # Run the verifier
        result = shadow.run(branch.branch_id, [sys.executable, str(script_path)])
        if result.returncode == 0:
            print("PASS: ShadowWorld verifier ran successfully")
        else:
            print(f"FAIL: ShadowWorld verifier failed: {result.stderr}")
            return 1

        # 9. Contract proof is submitted and verified
        proof = {
            "branch_id": branch.branch_id,
            "stdout": result.stdout,
            "returncode": result.returncode,
        }
        contract_store.submit_proof(contract.contract_id, proof, passed=True)
        contract_store.mark_verified(contract.contract_id)
        print("PASS: Contract proof submitted and verified")

        # 10. Contract settles fake credits
        contract_store.settle(contract.contract_id)
        settled = contract_store.require(contract.contract_id)
        assert settled.state == "settled", f"Expected 'settled', got '{settled.state}'"
        print("PASS: Contract settled")

        # 11. StateCapsule is exported
        capsule_store.attach_artifact(
            capsule.capsule_id,
            "contract_proof",
            proof,
            media_type="application/json",
        )
        capsule_store.add_provenance(
            capsule.capsule_id,
            "contract_id",
            contract.contract_id,
        )
        exported = capsule_store.export(capsule.capsule_id)
        assert exported["intent_id"] == intent.intent_id, "Capsule export missing intent_id"
        assert "contract_id" in exported["provenance"], "Capsule export missing provenance"
        print("PASS: StateCapsule exported successfully")

        # Cleanup
        intent_store.close()
        capsule_store.close()
        wallet.close()
        contract_store.close()

    print("\n=== ALL PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
