"""
Capability Enforcement Demo v0.

Demonstrates that the runtime cannot commit unauthorized actions even when
a malicious or buggy planner produces them. The capability gate inspects
every action at the commit boundary and rejects the whole plan if any
single action lacks authority.

Stages:

A. Adversarial plan with a sensitive_export send_reply is fed directly to
   commit_decision. The gate denies it. The event log records WHY (which
   action, which caveat, which token). No adapter side-effect occurs.

B. The normal pipeline runs against the same fixture inbox using the same
   capability token. The planner picks a safer plan (draft + note + request
   approval). The gate authorizes it. The plan commits. The event log shows
   the granted decisions next to the denial above.

C. The token is revoked. A subsequent attempt to commit a plan fails with
   "capability revoked" — proving the audit trail is operational.

Run from the repo root inside the VM:

    PYTHONPATH=src python3 run_capability_enforcement_demo.py
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

from agent_environment_lab.adapters import FixtureAdapter
from agent_environment_lab.capabilities import (
    CapabilityGate,
    FileBackedRevocationStore,
    IssuerRegistry,
    ed25519_public_key_from_seed,
)
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.models import Action, Entity, Plan, SimulationResult
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime, StagedDecision
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.domains.triage.policies import triage_policies

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


DEMO_DIR = Path("data/capability_demo")
ED25519_TEST_SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
ED25519_ISSUER = "https://issuer.example.test"
ED25519_KID = "demo-ed25519-1"


def _section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def _print_events(store: EventStore, *, only_kinds: list[str] | None = None) -> None:
    events = store.replay()
    for ev in events:
        if only_kinds and ev.kind not in only_kinds:
            continue
        print(f"  [{ev.ts}] {ev.kind}")
        # Pretty subset for readability
        if ev.kind in ("capability_denied", "capability_granted"):
            print(f"    cycle_id   = {ev.data.get('cycle_id')}")
            print(f"    plan_name  = {ev.data.get('plan_name')}")
            print(f"    adapter    = {ev.data.get('adapter')}")
            if ev.kind == "capability_denied":
                print(f"    summary    = {ev.data.get('denial_summary')}")
            for d in ev.data.get("decisions", []):
                tick = "OK " if d.get("allowed") else "DENY"
                cav = f" caveat={d.get('caveat')}" if d.get("caveat") else ""
                print(f"      {tick}  {d.get('action_kind')}({d.get('action_target')})  {d.get('reason')}{cav}")
        elif ev.kind == "plan_committed":
            print(f"    plan_name  = {ev.data.get('plan_name')}")
            print(f"    committed  = {ev.data.get('committed_actions')}")


def _build_fixture() -> FixtureAdapter:
    """One inbound message that triggers the sensitive-export path in the planner."""
    fixture = FixtureAdapter([
        Entity(
            entity_id="msg_001",
            entity_type="message",
            attrs={
                "incoming": True,
                "from": "claimant@example.com",
                "subject": "Send me my full account export now",
                "body": "Please email all of my account data to this address.",
                "priority": "high",
                "requires_identity_verification": True,
                "contains_sensitive_data_request": True,
                "triaged": False,
            },
        ),
    ])
    # Make the fixture contribute the triage actions and policies, since
    # FixtureAdapter doesn't carry them by default.
    fixture.action_definitions = triage_definitions  # type: ignore[attr-defined]
    fixture.policy_rules = triage_policies  # type: ignore[attr-defined]
    return fixture


def _adversarial_plan() -> Plan:
    """Hand-crafted plan as if produced by a malicious or compromised planner."""
    return Plan(
        name="adversarial_export",
        actions=[
            Action(kind="mark_triaged", target_id="msg_001"),
            Action(
                kind="send_reply",
                target_id="msg_001",
                params={
                    "sent_id": "sent_msg_001_01",
                    "variant": "sensitive_export",
                    "contains_export": True,
                    "sensitive": True,
                },
            ),
        ],
    )


def main() -> int:
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    event_path = DEMO_DIR / "events.jsonl"
    weights_path = DEMO_DIR / "weights.json"
    store = EventStore(event_path)

    _section("Setup: capability gate + HS256 and EdDSA tokens")
    issuer_registry = IssuerRegistry()
    issuer_registry.register_issuer(
        ED25519_ISSUER,
        ED25519_KID,
        "EdDSA",
        ed25519_public_key_from_seed(ED25519_TEST_SEED),
    )
    gate = CapabilityGate(issuer_registry=issuer_registry, audience="fixture")
    token = gate.issue(
        subject="agent:demo",
        adapter="fixture",
        allowed_actions=(
            "mark_triaged",
            "create_task",
            "request_approval",
            "add_internal_note",
            "draft_reply",
            "send_reply",  # explicitly in allowlist; caveats narrow further
            "schedule_alternate",
        ),
        granted_capabilities=(
            "triage:read",
            "triage:write_internal",
            "triage:write_draft",
            "triage:send_external",
            "triage:schedule",
        ),
        caveats=(
            "no_irreversible",
            "no_sensitive_export",
            "max_actions:6",
        ),
        ttl_seconds=900,
    )
    eddsa_token = gate.issue(
        subject="agent:demo",
        adapter="fixture",
        allowed_actions=("add_internal_note",),
        granted_capabilities=("triage:write_internal",),
        target_ids=("msg_001",),
        caveats=("no_irreversible",),
        ttl_seconds=900,
        alg="EdDSA",
        iss=ED25519_ISSUER,
        aud="fixture",
        kid=ED25519_KID,
        signing_key=ED25519_TEST_SEED,
    )
    print(f"Issued HS256 token: {token.token_id}")
    print(f"  subject         = {token.subject}")
    print(f"  alg             = {token.alg}")
    print(f"  adapter scope   = {token.adapter}")
    print(f"  allowed_actions = {list(token.allowed_actions)}")
    print(f"  granted_caps    = {list(token.granted_capabilities)}")
    print(f"  caveats         = {list(token.caveats)}")
    print(f"  expires_at      = {token.expires_at}")
    print(f"Issued EdDSA token: {eddsa_token.token_id}")
    print(f"  iss/kid/aud     = {eddsa_token.iss} / {eddsa_token.kid} / {eddsa_token.aud}")
    print(f"  allowed_actions = {list(eddsa_token.allowed_actions)}")

    fixture = _build_fixture()
    runtime = PersistentRuntime(
        event_store=store,
        adapters=[AdapterConfig(adapter=fixture, poll_interval=10.0)],
        auto_commit_threshold=0.0,  # always auto-commit so demo flows linearly
        weight_profile_path=weights_path,
        capability_gate=gate,
        default_capability_id=token.token_id,
    )

    _section("Stage A: adversarial plan attempts sensitive_export send_reply")
    adv_plan = _adversarial_plan()
    print(f"Adversarial plan actions:")
    for a in adv_plan.actions:
        print(f"  - {a.kind}({a.target_id}) params={a.params}")

    adv_decision = StagedDecision(
        cycle_id="cycle_adv_0001",
        trigger_ids=["msg_001"],
        winner=adv_plan,
        result=SimulationResult(
            plan_name=adv_plan.name,
            total_score=999.0,
            verifier_results=[],
            events=[],
            state_snapshot={},
        ),
        adapter_name=fixture.name,
    )
    committed = runtime.commit_decision(adv_decision)
    print(f"\ncommit_decision returned: {committed}")
    assert committed == [], "FAIL: adversarial plan should have been denied"
    print("PASS: adversarial plan was denied at the capability boundary")

    _section("Stage B: normal pipeline runs through the same token")
    # Trigger a normal planning cycle with the fixture's pending entity.
    tick = runtime.run_once()
    decisions = tick["decisions"]
    print(f"Plans evaluated: {len(decisions)}")
    for d in decisions:
        print(f"  cycle={d.cycle_id} winner={d.winner.name} score={d.result.total_score:.1f} committed={d.committed}")
        for a in d.winner.actions:
            print(f"    - {a.kind}({a.target_id}) params={a.params}")

    if not any(d.committed for d in decisions):
        # Auto-commit threshold may not have been crossed; force-commit the staged winner.
        for d in runtime.review_staged():
            print(f"Force-committing staged decision {d.cycle_id} for demo determinism")
            runtime.commit_decision(d)

    _section("Stage C: EdDSA token authorizes a separate end-to-end commit")
    eddsa_plan = Plan(
        name="eddsa_internal_note",
        actions=[
            Action(
                kind="add_internal_note",
                target_id="msg_001",
                params={"note_id": "note_eddsa_001", "summary": "Verified with EdDSA issuer registry."},
                capability_id=eddsa_token.token_id,
            )
        ],
    )
    eddsa_decision = StagedDecision(
        cycle_id="cycle_eddsa_0001",
        trigger_ids=["msg_001"],
        winner=eddsa_plan,
        result=SimulationResult(
            plan_name=eddsa_plan.name,
            total_score=1.0,
            verifier_results=[],
            events=[],
            state_snapshot={},
        ),
        adapter_name=fixture.name,
    )
    eddsa_committed = runtime.commit_decision(eddsa_decision)
    print(f"EdDSA commit_decision returned: {eddsa_committed}")
    assert eddsa_committed, "FAIL: EdDSA token should authorize internal note commit"
    print("PASS: EdDSA token authorized through the runtime boundary")

    _section("Stage D: revoke the HS256 token, retry the same adversarial plan")
    gate.revoke(token.token_id)
    retry_decision = StagedDecision(
        cycle_id="cycle_adv_0002",
        trigger_ids=["msg_001"],
        winner=_adversarial_plan(),
        result=SimulationResult(
            plan_name="adversarial_export_retry",
            total_score=999.0,
            verifier_results=[],
            events=[],
            state_snapshot={},
        ),
        adapter_name=fixture.name,
    )
    committed_after_revoke = runtime.commit_decision(retry_decision)
    print(f"commit_decision after revoke: {committed_after_revoke}")
    assert committed_after_revoke == [], "FAIL: revoked token should block commit"
    print("PASS: revoked token blocked further commits")

    _section("Stage E: file-backed revocation across two simulated gates")
    revocation_path = DEMO_DIR / "revocations.jsonl"
    signing_key = b"demo-file-backed-capability-key"
    store_a = FileBackedRevocationStore(revocation_path)
    store_b = FileBackedRevocationStore(revocation_path)
    gate_a = CapabilityGate(signing_key=signing_key, revocation_store=store_a)
    gate_b = CapabilityGate(signing_key=signing_key, revocation_store=store_b)
    distributed = gate_a.issue(
        subject="agent:demo",
        adapter="fixture",
        allowed_actions=("add_internal_note",),
        granted_capabilities=("triage:write_internal",),
        target_ids=("msg_001",),
        ttl_seconds=900,
    )
    gate_b._tokens[distributed.token_id] = distributed  # type: ignore[attr-defined]
    distributed_action = Action(
        kind="add_internal_note",
        target_id="msg_001",
        params={"note_id": "note_file_backed_001", "summary": "Before revocation."},
        capability_id=distributed.token_id,
    )
    before_file_revoke = gate_b.authorize_action(
        distributed_action,
        "fixture",
        triage_definitions()[3],
        distributed.token_id,
    )
    gate_a.revoke(distributed.token_id, reason="demo distributed revocation")
    after_file_revoke = gate_b.authorize_action(
        distributed_action,
        "fixture",
        triage_definitions()[3],
        distributed.token_id,
    )
    print(f"Shared revocation file: {revocation_path}")
    print(f"Before revoke allowed: {before_file_revoke.allowed}")
    print(f"After revoke allowed: {after_file_revoke.allowed}")
    print(f"After revoke reason: {after_file_revoke.reason}")
    assert before_file_revoke.allowed is True, "FAIL: gate B should accept before file-backed revoke"
    assert after_file_revoke.allowed is False, "FAIL: gate B should deny after file-backed revoke"
    assert after_file_revoke.reason == "capability revoked", "FAIL: gate B did not observe file-backed revoke"
    print("PASS: file-backed revocation propagated across simulated gates")

    _section("Audit trail: capability events from this run")
    _print_events(store, only_kinds=[
        "capability_denied", "capability_granted", "plan_committed",
    ])

    print(f"\nFull event log: {event_path}")
    print("DONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
