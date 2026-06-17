"""
Tests for security kill-switch drill.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid

from agent_environment_lab.ai_native.security_kill_switch_drill import (
    KillSwitchDrill,
    KillSwitchDrillResult,
    KillSwitchEvent,
    run_kill_switch_drill,
    UnknownTargetTypeError,
    TargetNotFoundError,
    DrillAlreadyExecutedError,
)

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
)


def _make_wallet(db_path: str) -> CapabilityWallet:
    return CapabilityWallet(db_path, signing_key=b"test-key-32-bytes-long!!")


def _make_ledger(db_path: str) -> CausalLedger:
    return CausalLedger(db_path)


def _make_intent_store(db_path: str) -> IntentCellStore:
    return IntentCellStore(db_path)


def test_activate_kill_switch_grant_success():
    """Activate kill switch on a single grant and verify it is denied."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        wallet_db = f.name
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        ledger_db = f.name
    wallet = _make_wallet(wallet_db)
    ledger = _make_ledger(ledger_db)
    gateway = SideEffectGateway(wallet, ledger)

    # Issue a grant
    grant = wallet.issue_for_intent(
        intent_id="intent-001",
        subject="agent-alpha",
        adapter="*",
        allowed_actions=["filesystem:exists"],
        ttl_seconds=3600,
    )
    # Verify it works before kill-switch
    req = SideEffectRequest(
        kind="filesystem",
        action="exists",
        params={"path": "."},
        grant_id=grant.grant_id,
        actor_id="agent-alpha",
    )
    result = gateway.execute(req)
    assert result.success, "Prerequisite: grant should allow the action"

    # Activate kill-switch on the grant
    drill = KillSwitchDrill(wallet=wallet, ledger=ledger, side_effect_gateway=gateway)
    drill_result = drill.activate_kill_switch("grant", grant.grant_id, reason="test")
    assert drill_result.success
    assert len(drill_result.affected_grants) == 1
    assert drill_result.affected_grants[0] == grant.grant_id

    # Verify kill switch
    verified = drill.verify_kill_switch(drill_result)
    assert verified.verification_passed, "Verification should pass after activation"

    # Attempt the same action again – should be denied
    try:
        gateway.execute(req)
        assert False, "Action should have been denied after kill-switch"
    except Exception as e:
        assert "denied" in str(e).lower() or "revoked" in str(e).lower()

    wallet.close()
    ledger.close()
    os.unlink(wallet_db)
    os.unlink(ledger_db)


def test_activate_kill_switch_intent_revokes_all_grants():
    """Kill switch an intent revokes all its grants and transitions intent state."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        wallet_db = f.name
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        intent_db = f.name
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        ledger_db = f.name

    wallet = _make_wallet(wallet_db)
    intent_store = _make_intent_store(intent_db)
    ledger = _make_ledger(ledger_db)
    gateway = SideEffectGateway(wallet, ledger)

    intent = intent_store.create(owner="alice", goal="test goal", intent_id="intent-X")
    # Issue two grants for this intent
    grant1 = wallet.issue_for_intent(
        intent_id="intent-X", subject="agent-a",
        allowed_actions=["filesystem:exists"], ttl_seconds=3600,
    )
    grant2 = wallet.issue_for_intent(
        intent_id="intent-X", subject="agent-b",
        allowed_actions=["filesystem:exists"], ttl_seconds=3600,
    )

    drill = KillSwitchDrill(
        wallet=wallet, intent_store=intent_store, ledger=ledger,
        side_effect_gateway=gateway,
    )
    drill_result = drill.drill("intent", "intent-X", reason="intent compromised")
    assert drill_result.success
    assert len(drill_result.affected_grants) == 2
    assert set(drill_result.affected_grants) == {grant1.grant_id, grant2.grant_id}
    assert drill_result.verification_passed

    # Check intent state
    updated_intent = intent_store.get("intent-X")
    assert updated_intent is not None
    assert updated_intent.status == "revoked"

    # Both grants should be revoked
    g1 = wallet.get(grant1.grant_id)
    assert g1 is not None and g1.status == "revoked"
    g2 = wallet.get(grant2.grant_id)
    assert g2 is not None and g2.status == "revoked"

    wallet.close()
    intent_store.close()
    ledger.close()
    os.unlink(wallet_db)
    os.unlink(intent_db)
    os.unlink(ledger_db)


def test_activate_kill_switch_agent_revokes_grants():
    """Kill switch an agent revokes all grants where subject matches."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        wallet_db = f.name
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        ledger_db = f.name

    wallet = _make_wallet(wallet_db)
    ledger = _make_ledger(ledger_db)
    gateway = SideEffectGateway(wallet, ledger)

    # Two grants for same subject
    grant1 = wallet.issue_for_intent(
        intent_id="i1", subject="agent-007",
        allowed_actions=["filesystem:exists"], ttl_seconds=3600,
    )
    grant2 = wallet.issue_for_intent(
        intent_id="i2", subject="agent-007",
        allowed_actions=["filesystem:exists"], ttl_seconds=3600,
    )
    # A different subject unaffected
    grant3 = wallet.issue_for_intent(
        intent_id="i3", subject="agent-008",
        allowed_actions=["filesystem:exists"], ttl_seconds=3600,
    )

    drill = KillSwitchDrill(wallet=wallet, ledger=ledger, side_effect_gateway=gateway)
    drill_result = drill.drill("agent", "agent-007", reason="agent compromised")
    assert drill_result.success
    assert set(drill_result.affected_grants) == {grant1.grant_id, grant2.grant_id}
    assert drill_result.verification_passed

    # Verify that the unaffected grant still works
    req = SideEffectRequest(
        kind="filesystem", action="exists", params={"path": "."},
        grant_id=grant3.grant_id, actor_id="agent-008",
    )
    result = gateway.execute(req)
    assert result.success, "Unaffected grant should still work"

    wallet.close()
    ledger.close()
    os.unlink(wallet_db)
    os.unlink(ledger_db)


def test_verify_kill_switch_nonexistent_target_fails():
    """Activating kill switch on a non-existent target raises TargetNotFoundError."""
    wallet = _make_wallet(":memory:")
    ledger = _make_ledger(":memory:")
    drill = KillSwitchDrill(wallet=wallet, ledger=ledger)

    try:
        drill.activate_kill_switch("grant", "nonexistent-grant", reason="test")
        assert False, "Should have raised TargetNotFoundError"
    except TargetNotFoundError as e:
        assert "nonexistent-grant" in str(e)
    wallet.close()
    ledger.close()


def test_unknown_target_type_raises():
    """Using an unknown target type raises UnknownTargetTypeError."""
    wallet = _make_wallet(":memory:")
    drill = KillSwitchDrill(wallet=wallet)
    try:
        drill.activate_kill_switch("organization", "some-org")
        assert False, "Should have raised UnknownTargetTypeError"
    except UnknownTargetTypeError:
        pass
    wallet.close()


def test_drill_result_serialization():
    """KillSwitchDrillResult can be serialized to dict and JSON and back."""
    result = KillSwitchDrillResult(
        drill_id="drill-123",
        target_type="grant",
        target_id="g-001",
        reason="test",
        success=True,
        events=[
            KillSwitchEvent(
                event_id="evt-1",
                event_type="activated",
                target_type="grant",
                target_id="g-001",
                timestamp="2025-01-01T00:00:00Z",
                details={"revoke_reason": "emergency"},
            )
        ],
        affected_grants=["g-001"],
        verification_passed=True,
        created_at="2025-01-01T00:00:00Z",
    )

    data = result.to_dict()
    assert data["drill_id"] == "drill-123"
    assert data["affected_grants"] == ["g-001"]
    assert len(data["events"]) == 1

    # JSON roundtrip
    json_str = result.to_json()
    restored = KillSwitchDrillResult.from_json(json_str)
    assert restored.drill_id == result.drill_id
    assert restored.success == result.success
    assert restored.verification_passed == result.verification_passed
    assert restored.events[0].event_id == "evt-1"

    # from_dict roundtrip
    restored2 = KillSwitchDrillResult.from_dict(data)
    assert restored2.drill_id == result.drill_id


def test_drill_already_executed_raises():
    """A KillSwitchDrill instance can only be executed once."""
    wallet = _make_wallet(":memory:")
    intent_store = _make_intent_store(":memory:")
    intent_store.create(owner="alice", goal="test", intent_id="int-1")
    wallet.issue_for_intent(
        intent_id="int-1", subject="agent-a",
        allowed_actions=["filesystem:exists"], ttl_seconds=3600,
    )

    drill = KillSwitchDrill(wallet=wallet, intent_store=intent_store)
    drill.activate_kill_switch("intent", "int-1", reason="first")
    try:
        drill.activate_kill_switch("intent", "int-1", reason="second")
        assert False, "Should have raised DrillAlreadyExecutedError"
    except DrillAlreadyExecutedError:
        pass
    wallet.close()
    intent_store.close()
