#!/usr/bin/env python3
"""
AI-native mesh demo: end-to-end workflow between two AIDaemons.

Demonstrates intent creation, capsule transfer, instrument forging,
market bidding, reputation updates, and causal ledger recording.
Uses only stdlib and existing ai_native modules.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.instrument_forge import (
    ForgeRequest,
    ForgeResult,
    InstrumentForge,
)
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore


def _fake_provider(request: ForgeRequest) -> dict:
    """A fake instrument provider that returns a simple verified instrument."""
    return {
        "files": {
            "verify_instrument.py": (
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "def main():\n"
                '    print("Instrument verification passed")\n'
                "    return 0\n"
                "if __name__ == '__main__':\n"
                "    sys.exit(main())\n"
            ),
        },
        "manifest": {
            "name": request.name,
            "version": "0.1.0",
            "description": f"Auto-generated instrument for {request.needed_capability}",
            "input_schema": {},
            "output_schema": {},
            "required_capabilities": [request.needed_capability],
            "verifier": "python3 verify_instrument.py",
            "cost_model": "",
            "risk": "low",
            "provenance": "ai_native_mesh_demo",
        },
        "test_command": ["python3", "verify_instrument.py"],
    }


def run_demo() -> dict[str, Any]:
    """Run the full AI-native mesh demo and return a summary dict."""
    summary: dict[str, Any] = {
        "steps": [],
        "contract_completed": False,
        "provider_reputation": 0.0,
        "instrument_registered": False,
        "capsule_transferred": False,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # 1. Create requester and provider AIDaemons
        requester_root = tmp_path / "requester"
        provider_root = tmp_path / "provider"
        requester_root.mkdir()
        provider_root.mkdir()

        requester_daemon = AIDaemon(str(requester_root))
        provider_daemon = AIDaemon(str(provider_root))
        requester_daemon.start()
        provider_daemon.start()

        # Create shared transport and agent port
        transport = InProcessAgentTransport()
        agent_port = AgentPort(transport=transport)
        agent_port.register_agent("requester", b"requester-secret")
        agent_port.register_agent("provider", b"provider-secret")

        # Create capsule transfer service for requester
        capsule_transfer = CapsuleTransferService(
            capsule_store=requester_daemon.capsules,
            agent_port=agent_port,
        )

        # 2. Requester creates intent + capsule
        intent = requester_daemon.create_intent(
            owner="requester",
            goal="build_tested_instrument",
            budget=100.0,
            metadata={"type": "demo"},
        )
        intent_id = intent["intent_id"]
        print(f"PASS: Requester created intent {intent_id}")

        capsule = requester_daemon.create_capsule(
            owner="requester",
            title="instrument_build_context",
            intent_id=intent_id,
            metadata={"source": "demo"},
        )
        capsule_id = capsule["capsule_id"]
        print(f"PASS: Requester created capsule {capsule_id}")

        # 3. Requester grants bounded capability
        grant = requester_daemon.grant(
            intent_id=intent_id,
            subject="provider",
            adapter="*",
            allowed_actions=("build", "test", "verify"),
        )
        grant_id = grant["grant_id"]
        print(f"PASS: Requester granted capability {grant_id}")

        # 4. Provider creates market listing for "build_tested_instrument"
        provider_market = AgentMarket(str(provider_root / "market.sqlite"))
        listing = provider_market.create_listing(
            seller_id="provider",
            affordance_name="build_tested_instrument",
            description="Build and verify a tested instrument",
            price=50.0,
            currency="FCT",
            required_capabilities=["build", "test", "verify"],
            verifier="python3 verify_instrument.py",
        )
        listing_id = listing.listing_id
        print(f"PASS: Provider created market listing {listing_id}")

        # 5. Requester places bid, provider accepts
        bid = provider_market.place_bid(
            listing_id=listing_id,
            buyer_id="requester",
            price=50.0,
        )
        bid_id = bid.bid_id
        print(f"PASS: Requester placed bid {bid_id}")

        accepted_bid = provider_market.accept_bid(bid_id)
        print(f"PASS: Provider accepted bid {bid_id}")

        # 6. Transfer capsule from requester to provider
        transfer_result = capsule_transfer.send_capsule(
            capsule_id=capsule_id,
            sender_id="requester",
            recipient_id="provider",
        )
        assert transfer_result.success, f"Capsule transfer failed: {transfer_result.message}"
        print(f"PASS: Capsule transferred (transfer_id={transfer_result.transfer_id})")
        summary["capsule_transferred"] = True

        # Receive capsule on provider side
        provider_capsule_store = StateCapsuleStore(str(provider_root / "capsules.sqlite"))
        provider_capsule_transfer = CapsuleTransferService(
            capsule_store=provider_capsule_store,
            agent_port=agent_port,
        )
        envelopes = agent_port.receive("provider")
        received = False
        for env in envelopes:
            if env.message_type == "capsule.transferred":
                provider_capsule_transfer.receive_capsule(env.payload)
                received = True
                break
        assert received, "Provider did not receive capsule transfer"
        print("PASS: Provider received capsule")

        # 7. Provider uses InstrumentForge with fake provider to create a verified instrument
        provider_instrument_registry = InstrumentRegistry(
            str(provider_root / "instruments.sqlite")
        )
        provider_shadow_world = ShadowWorld(root=str(provider_root / "shadow"))
        instrument_forge = InstrumentForge(
            registry=provider_instrument_registry,
            shadow_world=provider_shadow_world,
            provider=_fake_provider,
        )
        forge_request = ForgeRequest(
            name="test_instrument",
            needed_capability="build_tested_instrument",
            context="Build a simple verified instrument for demo",
            constraints="Must pass verification",
            verifier_command=["python3", "verify_instrument.py"],
        )
        forge_result = instrument_forge.forge(forge_request)
        assert forge_result.success, f"Instrument forge failed: {forge_result.error}"
        print(f"PASS: Instrument forged (instrument_id={forge_result.instrument_id})")
        summary["instrument_registered"] = True

        # 8. Provider submits/completes bid with proof
        proof = {
            "instrument_id": forge_result.instrument_id,
            "branch_id": forge_result.branch_id,
            "verification_passed": True,
        }
        completed_bid = provider_market.complete_bid(
            bid_id=bid_id,
            proof=proof,
            passed=True,
        )
        assert completed_bid.status == "completed", f"Bid completion failed: {completed_bid.status}"
        print(f"PASS: Bid {bid_id} completed with proof")
        summary["contract_completed"] = True

        # 9. ReputationLedger records provider success
        provider_reputation = ReputationLedger(str(provider_root / "reputation.sqlite"))
        provider_reputation.record(
            agent_id="provider",
            event_type="bid.completed",
            score_delta=10.0,
            evidence=json.dumps(proof),
            subject_ref=bid_id,
        )
        provider_score = provider_reputation.score("provider")
        assert provider_score > 0, f"Provider reputation should be > 0, got {provider_score}"
        print(f"PASS: Provider reputation recorded (score={provider_score})")
        summary["provider_reputation"] = provider_score

        # 10. Requester imports returned capsule/provenance
        # Simulate returning the forged instrument as a new capsule
        return_capsule = requester_daemon.create_capsule(
            owner="requester",
            title="returned_instrument",
            intent_id=intent_id,
            metadata={"source": "provider", "instrument_id": forge_result.instrument_id},
        )
        print(f"PASS: Requester imported returned capsule {return_capsule['capsule_id']}")

        # Record causal ledger events
        requester_daemon.ledger.append(
            event_type="demo.completed",
            actor_id="requester",
            intent_id=intent_id,
            object_ref=f"/capsule/{return_capsule['capsule_id']}",
            authority_ref="self",
            evidence={
                "provider": "provider",
                "instrument_id": forge_result.instrument_id,
                "bid_id": bid_id,
            },
        )
        provider_daemon.ledger.append(
            event_type="demo.completed",
            actor_id="provider",
            intent_id=intent_id,
            object_ref=f"/instrument/{forge_result.instrument_id}",
            authority_ref="self",
            evidence={
                "requester": "requester",
                "instrument_id": forge_result.instrument_id,
                "bid_id": bid_id,
            },
        )
        print("PASS: Causal ledger events recorded")

        # Cleanup
        provider_market.close()
        provider_reputation.close()
        provider_capsule_store.close()
        provider_instrument_registry.close()
        requester_daemon.stop()
        provider_daemon.stop()

    # Print final JSON summary
    print("\n--- Final Summary ---")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    """Entry point for the demo."""
    try:
        summary = run_demo()
        if summary["contract_completed"] and summary["provider_reputation"] > 0:
            print("\nDemo completed successfully.")
            return 0
        else:
            print("\nDemo completed with warnings.")
            return 1
    except Exception as e:
        print(f"Demo failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
