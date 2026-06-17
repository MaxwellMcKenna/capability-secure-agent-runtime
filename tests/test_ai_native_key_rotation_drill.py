"""Tests for key_rotation_drill."""

import json
import threading
import time
import unittest.mock
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pytest

from agent_environment_lab.ai_native.key_management import (
    KeyManagementError,
    KeyManagementStore,
    KeyPolicy,
    PolicyDeniedError,
)
from agent_environment_lab.ai_native.key_rotation_drill import (
    DrillAction,
    DrillReport,
    DrillStepResult,
    KeyRotationDrill,
    run_standard_drill,
)
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fresh_stores() -> tuple[KeyManagementStore, SignedIdentityStore]:
    return KeyManagementStore(), SignedIdentityStore()


# ---------------------------------------------------------------------------
# successful full drill
# ---------------------------------------------------------------------------


def test_standard_drill_success():
    ks, is_ = _fresh_stores()
    report = run_standard_drill(ks, is_, trust_domain="local")
    assert report.overall_success
    assert len(report.steps) == 8
    # all steps passed
    assert all(s.passed for s in report.steps)
    # check that key1 is rotated now
    assert ks.get_key("drill_key1").state == "rotated"
    # key2 revoked
    assert ks.get_key("drill_key2").state == "revoked"


# ---------------------------------------------------------------------------
# rotation denied by policy
# ---------------------------------------------------------------------------


def test_rotation_denied_by_policy():
    ks, is_ = _fresh_stores()
    ks.create_key(owner="test", purpose="test", key_type="Ed25519", key_id="k1")

    def deny(action: str, ctx: Dict[str, Any]) -> None:
        if action == "rotate_key":
            raise PolicyDeniedError("not allowed")

    drill = KeyRotationDrill(ks, is_, policy_check=deny, drill_id="deny-test")
    drill.rotate_key("k1")
    report = drill.report()
    assert not report.overall_success
    assert len(report.steps) == 1
    assert not report.steps[0].passed
    assert "not allowed" in (report.steps[0].error or "")


# ---------------------------------------------------------------------------
# stale key rejection (after rotation, old key should become invalid
# after grace period)
# ---------------------------------------------------------------------------


def test_stale_key_rejection_after_grace_period():
    ks, is_ = _fresh_stores()
    # create a key
    key = ks.create_key("owner", "purpose", key_id="test_key")
    payload = "hello"
    sig_hex = ks.sign("test_key", payload)

    # rotate the key far in the past
    past_time = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ks.rotate_key("test_key", rotated_at=past_time)

    # verify with current time: old key should be outside grace period
    # and thus verification should fail
    valid = ks.verify("test_key", payload, sig_hex, allow_rotated_keys=True)
    assert not valid

    # newly signed message with the new key should work
    new_sig = ks.sign("test_key", payload)  # uses current active key
    assert ks.verify("test_key", payload, new_sig)


# ---------------------------------------------------------------------------
# serialization roundtrip
# ---------------------------------------------------------------------------


def test_drill_report_serialization():
    ks, is_ = _fresh_stores()
    report = run_standard_drill(ks, is_)
    raw = report.to_dict()
    assert raw["drill_id"] == "drill-standard"
    assert raw["overall_success"]
    restored = DrillReport.from_dict(raw)
    assert restored.drill_id == report.drill_id
    assert restored.overall_success == report.overall_success
    assert len(restored.steps) == len(report.steps)


# ---------------------------------------------------------------------------
# recovery failure: invalid envelope id
# ---------------------------------------------------------------------------


def test_recovery_fails_for_missing_envelope():
    ks, is_ = _fresh_stores()
    drill = KeyRotationDrill(ks, is_, drill_id="recovery-test")
    drill.recover_key("nonexistent", b"doesnt-matter-32bytes!")
    report = drill.report()
    assert not report.overall_success
    assert len(report.steps) == 1
    assert "not found" in (report.steps[0].error or "").lower()


# ---------------------------------------------------------------------------
# trust domain update
# ---------------------------------------------------------------------------


def test_trust_domain_update():
    ks, is_ = _fresh_stores()
    # create initial identity
    is_.create_identity("agent1", "Agent One", trust_domain="local")
    drill = KeyRotationDrill(ks, is_, drill_id="domain-test")
    drill.update_trust_domain("agent1", "agent2", "production")
    report = drill.report()
    assert report.overall_success
    # old identity should be deleted
    assert is_.lookup("agent1") is None
    new_id = is_.lookup("agent2")
    assert new_id is not None
    assert new_id.trust_domain == "production"


# ---------------------------------------------------------------------------
# edge case: rotate a non-existent key
# ---------------------------------------------------------------------------


def test_rotate_nonexistent_key_reports_error():
    ks, is_ = _fresh_stores()
    drill = KeyRotationDrill(ks, is_, drill_id="edge-test")
    drill.rotate_key("ghost")
    report = drill.report()
    assert not report.overall_success
    assert any("not found" in (s.error or "").lower() for s in report.steps)
