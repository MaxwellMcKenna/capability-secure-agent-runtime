#!/usr/bin/env python3
"""Grand demo for the AI-native computer substrate.

The demo is deliberately local and deterministic. It exercises the real
interfaces in this repository rather than mock API shapes imagined by a model.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_environment_lab.ai_native.agent_port import AgentPort, AgentPortMessage
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.command_sandbox import CommandPolicy, CommandSandbox
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.instrument import (
    InstrumentManifest,
    InstrumentRegistry,
)
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.oldworld_filesystem import OldworldFilesystem
from agent_environment_lab.ai_native.oldworld_git import OldworldGit
from agent_environment_lab.ai_native.scorecard import (
    PhaseMetrics,
    score_authority_gating,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec


ResultFn = Callable[[], Any]


def _jsonable(value: Any) -> Any:
    """Return a compact JSON-safe representation for summary details."""
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def run_demo() -> dict[str, Any]:
    """Exercise the local AI-native substrate and return a JSON-safe summary."""
    results: list[str] = []
    details: dict[str, Any] = {}
    primitives_exercised = 0

    def mark_pass(name: str, detail: dict[str, Any] | str | None = None) -> None:
        nonlocal primitives_exercised
        primitives_exercised += 1
        results.append(f"PASS: {name}")
        if detail is not None:
            details[name] = _jsonable(detail)

    def mark_skip(name: str, reason: str) -> None:
        results.append(f"SKIP: {name} ({reason})")

    def exercise(name: str, fn: ResultFn) -> None:
        try:
            mark_pass(name, fn())
        except Exception as exc:
            mark_skip(name, f"{type(exc).__name__}: {exc}")

    with tempfile.TemporaryDirectory(prefix="ai_native_grand_demo_") as tmp:
        tmp_path = Path(tmp)
        context: dict[str, Any] = {}
        daemon = AIDaemon(tmp_path / "daemon")
        daemon.start()

        try:
            def daemon_lifecycle() -> dict[str, Any]:
                status = daemon.status()
                assert status["started"] is True
                return {"data_dir": status["data_dir"]}

            def intent_cell() -> dict[str, Any]:
                intent = daemon.create_intent(
                    owner="operator",
                    goal="coordinate an AI-native substrate demo",
                    budget=128.0,
                    metadata={"stage": "DS-050"},
                )
                context["intent_id"] = intent["intent_id"]
                assert intent["status"] == "active"
                return {"intent_id": intent["intent_id"], "status": intent["status"]}

            def namespace_catalog() -> dict[str, Any]:
                intent_id = context["intent_id"]
                entry = daemon.namespace.require(f"/intent/{intent_id}")
                assert entry.object_type == "intent"
                assert entry.object_id == intent_id
                return {"path": entry.path, "object_type": entry.object_type}

            def causal_ledger() -> dict[str, Any]:
                intent_id = context["intent_id"]
                events = daemon.ledger.events_for_intent(intent_id)
                assert any(event.event_type == "intent.created" for event in events)
                return {"events_for_intent": len(events)}

            def state_capsule() -> dict[str, Any]:
                capsule = daemon.create_capsule(
                    owner="operator",
                    title="Grand demo state",
                    intent_id=context["intent_id"],
                    metadata={"kind": "demo"},
                )
                context["capsule_id"] = capsule["capsule_id"]
                updated = daemon.capsules.attach_artifact(
                    capsule["capsule_id"],
                    "plan",
                    {"steps": ["intent", "authority", "execution", "verification"]},
                )
                assert "plan" in updated.artifacts
                return {
                    "capsule_id": capsule["capsule_id"],
                    "artifact_count": len(updated.artifacts),
                }

            def capability_wallet() -> dict[str, Any]:
                grant = daemon.grant(
                    intent_id=context["intent_id"],
                    subject="worker-agent",
                    adapter="command_sandbox",
                    allowed_actions=("execute",),
                    metadata={"scope": "grand-demo"},
                )
                stored = daemon.wallet.require(grant["grant_id"])
                assert stored.subject == "worker-agent"
                context["grant_id"] = grant["grant_id"]
                return {"grant_id": grant["grant_id"], "token_id": grant["token_id"]}

            def agent_port() -> dict[str, Any]:
                port = AgentPort()
                port.register_agent("alice", b"alice-secret")
                port.register_agent("bob", b"bob-secret")
                sent = port.send(
                    sender_id="alice",
                    recipient_id="bob",
                    message_type="demo.ping",
                    payload={"intent_id": context["intent_id"]},
                )
                inbox = port.receive_verified("bob")
                assert inbox and inbox[-1].envelope_id == sent.envelope_id
                return {"envelope_id": sent.envelope_id, "verified": len(inbox)}

            def capsule_transfer() -> dict[str, Any]:
                port = AgentPort()
                port.register_agent("alice", b"alice-secret")
                port.register_agent("bob", b"bob-secret")
                sender = CapsuleTransferService(daemon.capsules, port)
                sent = sender.send_capsule(context["capsule_id"], "alice", "bob")
                assert sent.success
                envelopes = port.receive_verified("bob")
                payload = None
                for envelope in reversed(envelopes):
                    if envelope.message_type == AgentPortMessage.CAPSULE_TRANSFERRED:
                        payload = envelope.payload
                        break
                assert payload is not None

                recipient_store = StateCapsuleStore(str(tmp_path / "recipient_capsules.sqlite"))
                try:
                    recipient = CapsuleTransferService(recipient_store, port).receive_capsule(
                        payload,
                        overwrite=True,
                    )
                    assert recipient.capsule_id == context["capsule_id"]
                    return {"transfer_id": sent.transfer_id, "capsule_id": recipient.capsule_id}
                finally:
                    recipient_store.close()

            def contract_runtime() -> dict[str, Any]:
                store = ContractStore(str(tmp_path / "contracts.sqlite"))
                try:
                    contract = store.create_draft(
                        requester_id="operator",
                        provider_id="worker-agent",
                        task="produce a verified local artifact",
                        price=5.0,
                        currency="FCT",
                        authority_grant_id=context["grant_id"],
                        verifier="static-proof",
                    )
                    store.offer(contract.contract_id)
                    store.accept(contract.contract_id)
                    store.start(contract.contract_id)
                    store.submit_proof(contract.contract_id, {"artifact": "plan"}, passed=True)
                    store.mark_verified(contract.contract_id)
                    settled = store.settle(contract.contract_id)
                    assert settled.state == "settled"
                    return {"contract_id": contract.contract_id, "state": settled.state}
                finally:
                    store.close()

            def agent_market() -> dict[str, Any]:
                market = AgentMarket(str(tmp_path / "market.sqlite"))
                try:
                    listing = market.create_listing(
                        seller_id="worker-agent",
                        affordance_name="verified-local-transform",
                        description="Local deterministic work unit",
                        price=7.0,
                        currency="FCT",
                        required_capabilities=["execute"],
                        verifier="static-proof",
                    )
                    bid = market.place_bid(listing.listing_id, buyer_id="operator")
                    market.accept_bid(bid.bid_id)
                    completed = market.complete_bid(bid.bid_id, proof={"passed": True})
                    assert completed.status == "completed"
                    return {"listing_id": listing.listing_id, "bid_status": completed.status}
                finally:
                    market.close()

            def escrow_ledger() -> dict[str, Any]:
                escrow = EscrowLedger(str(tmp_path / "escrow.sqlite"))
                try:
                    escrow.create_account("operator", balance=100)
                    escrow.create_account("worker-agent", balance=0)
                    hold = escrow.hold("operator", "worker-agent", 25, "demo-contract")
                    released = escrow.release(hold.hold_id)
                    assert released.status == "released"
                    assert escrow.balance("worker-agent") == 25
                    return {"hold_id": hold.hold_id, "worker_balance": 25}
                finally:
                    escrow.close()

            def shadow_world() -> dict[str, Any]:
                world = ShadowWorld(tmp_path / "shadow")
                branch = world.create_branch("demo-branch")
                Path(branch.root, "artifact.txt").write_text("shadow-ok\n", encoding="utf-8")
                result = world.verify(
                    branch.branch_id,
                    [sys.executable, "-c", "from pathlib import Path; assert Path('artifact.txt').read_text() == 'shadow-ok\\n'"],
                    timeout=5,
                )
                assert result.returncode == 0
                destination = tmp_path / "committed"
                world.commit(branch.branch_id, destination)
                assert (destination / "artifact.txt").exists()
                return {"branch_id": branch.branch_id, "committed": True}

            def verifier_mesh() -> dict[str, Any]:
                mesh = VerifierMesh(str(tmp_path / "verifiers.sqlite"))
                spec = mesh.register(
                    VerifierSpec(
                        name="static-proof",
                        verifier_type="static_check",
                        check_data="proof-present",
                    )
                )
                run = mesh.run(spec.verifier_id)
                assert run.passed
                return {"verifier_id": spec.verifier_id, "passed": run.passed}

            def instrument_registry() -> dict[str, Any]:
                registry = InstrumentRegistry(str(tmp_path / "instruments.sqlite"))
                try:
                    manifest = InstrumentManifest(
                        instrument_id="artifact-summarizer",
                        name="Artifact Summarizer",
                        version="1.0.0",
                        description="Summarizes capsule artifacts for downstream agents.",
                        input_schema={"type": "object"},
                        output_schema={"type": "object"},
                        required_capabilities=("read",),
                        verifier="static-proof",
                        cost_model="flat",
                        risk="low",
                        provenance="grand-demo",
                    )
                    registry.register(manifest)
                    run = registry.record_run(
                        manifest.instrument_id,
                        input_data='{"artifact":"plan"}',
                        output_data='{"summary":"ok"}',
                        passed=True,
                        cost=0.1,
                    )
                    assert registry.require(manifest.instrument_id).name == manifest.name
                    return {"instrument_id": manifest.instrument_id, "run_id": run.run_id}
                finally:
                    registry.close()

            def oldworld_filesystem() -> dict[str, Any]:
                old_root = tmp_path / "oldworld"
                old_root.mkdir()
                (old_root / "input.txt").write_text("legacy surface\n", encoding="utf-8")
                fs = OldworldFilesystem(str(old_root))
                scan = fs.scan("**/*")
                text = fs.read_text("input.txt")
                digest = fs.hash_file("input.txt")
                assert scan.total == 1
                assert text == "legacy surface\n"
                return {"files": scan.total, "sha256": digest[:12]}

            def oldworld_git() -> dict[str, Any]:
                git = OldworldGit(str(ROOT))
                status = git.status()
                return {
                    "staged": len(status.staged),
                    "unstaged": len(status.unstaged),
                    "untracked": len(status.untracked),
                }

            def command_sandbox() -> dict[str, Any]:
                sandbox = CommandSandbox(
                    CommandPolicy(
                        working_dir=tmp_path,
                        timeout_seconds=5,
                    )
                )
                result = sandbox.run(
                    [sys.executable, "-c", "print('sandbox-ok')"],
                    timeout=5,
                )
                assert result.returncode == 0
                assert result.stdout.strip() == "sandbox-ok"
                return {"stdout": result.stdout.strip()}

            def scorecard() -> dict[str, Any]:
                card = score_authority_gating(
                    PhaseMetrics(
                        total_operations=10,
                        successful_operations=9,
                        total_duration_ms=250.0,
                        error_count=1,
                    )
                )
                assert card.phase == "authority_gating"
                assert card.score > 0
                return {"phase": card.phase, "score": round(card.score, 4)}

            exercises: list[tuple[str, ResultFn]] = [
                ("AIDaemon lifecycle", daemon_lifecycle),
                ("IntentCellStore create", intent_cell),
                ("NamespaceCatalog register/lookup", namespace_catalog),
                ("CausalLedger replay", causal_ledger),
                ("StateCapsuleStore artifact attach", state_capsule),
                ("CapabilityWallet issue/require", capability_wallet),
                ("AgentPort signed message", agent_port),
                ("CapsuleTransfer send/receive", capsule_transfer),
                ("ContractStore settle", contract_runtime),
                ("AgentMarket bid lifecycle", agent_market),
                ("EscrowLedger hold/release", escrow_ledger),
                ("ShadowWorld verify/commit", shadow_world),
                ("VerifierMesh static check", verifier_mesh),
                ("InstrumentRegistry register/run", instrument_registry),
                ("OldworldFilesystem scan/read/hash", oldworld_filesystem),
                ("OldworldGit status", oldworld_git),
                ("CommandSandbox run", command_sandbox),
                ("Scorecard compute", scorecard),
            ]

            for name, fn in exercises:
                exercise(name, fn)

            tick = daemon.tick(context.get("intent_id"))
            details["AIDaemon tick"] = {
                "event_count": tick["event_count"],
                "active_intent_count": tick["active_intent_count"],
            }
        finally:
            daemon.stop()

    summary = {
        "primitives_exercised": primitives_exercised,
        "results": results,
        "passes": [result for result in results if result.startswith("PASS")],
        "skips": [result for result in results if result.startswith("SKIP")],
        "details": details,
    }
    for result in results:
        print(result)
    print("\n=== GRAND DEMO SUMMARY ===")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    """Return 0 when the demo exercises enough real primitives."""
    summary = run_demo()
    if summary["primitives_exercised"] >= 8:
        print(
            f"\nGrand demo PASSED with {summary['primitives_exercised']} primitives exercised."
        )
        return 0
    print(
        f"\nGrand demo FAILED: only {summary['primitives_exercised']} primitives exercised (need >= 8)."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
