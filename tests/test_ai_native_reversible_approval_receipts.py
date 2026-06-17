"""Tests for reversible_approval_receipts."""
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agent_environment_lab.ai_native.reversible_approval_receipts import (
    ApprovalReceipt,
    CaveatViolationError,
    InvalidStatusTransitionError,
    ReceiptConsumedError,
    ReceiptExpiredError,
    ReceiptNotFoundError,
    ReceiptRevokedError,
    ReceiptStore,
    ScopeMismatchError,
    _check_caveats,
    _is_action_in_scope,
)

# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------

class TestIsActionInScope:
    def test_empty_scope_allows_any_action(self):
        assert _is_action_in_scope({}, "foo", {}) is True

    def test_allowed_actions_restriction(self):
        scope = {"allowed_actions": ["start_mission", "pause_mission"]}
        assert _is_action_in_scope(scope, "start_mission", {}) is True
        assert _is_action_in_scope(scope, "fail_mission", {}) is False

    def test_parameter_restriction(self):
        scope = {"mission_id": "m1"}
        assert _is_action_in_scope(scope, "start", {"mission_id": "m1"}) is True
        assert _is_action_in_scope(scope, "start", {"mission_id": "m2"}) is False

    def test_list_restriction(self):
        scope = {"status": ["pending", "active"]}
        assert _is_action_in_scope(scope, "check", {"status": "active"}) is True
        assert _is_action_in_scope(scope, "check", {"status": "completed"}) is False

    def test_missing_param_is_ignored(self):
        scope = {"target": "t1"}
        assert _is_action_in_scope(scope, "op", {}) is True  # target not present -> ok

    def test_combined_restrictions(self):
        scope = {"allowed_actions": ["exec"], "env": ["staging", "dev"]}
        assert _is_action_in_scope(scope, "exec", {"env": "staging"}) is True
        assert _is_action_in_scope(scope, "exec", {"env": "prod"}) is False
        assert _is_action_in_scope(scope, "deploy", {"env": "staging"}) is False


class TestCheckCaveats:
    def test_no_caveats(self):
        _check_caveats([], "any", {})

    def test_no_irreversible(self):
        _check_caveats(["no_irreversible"], "op", {"reversible": True})
        with pytest.raises(CaveatViolationError, match="no_irreversible"):
            _check_caveats(["no_irreversible"], "op", {"reversible": False})

    def test_no_external_communication(self):
        with pytest.raises(CaveatViolationError, match="no_external_communication"):
            _check_caveats(["no_external_communication"], "op", {"external_communication": True})
        _check_caveats(["no_external_communication"], "op", {"external_communication": False})

    def test_no_sensitive_data(self):
        with pytest.raises(CaveatViolationError, match="no_sensitive_data"):
            _check_caveats(["no_sensitive_data"], "op", {"sensitive": True})

    def test_deny_action(self):
        with pytest.raises(CaveatViolationError, match="denies action kind"):
            _check_caveats(["deny_action:delete"], "delete", {})

    def test_require_param(self):
        _check_caveats(["require_param:env=staging"], "op", {"env": "staging"})
        with pytest.raises(CaveatViolationError, match="requires"):
            _check_caveats(["require_param:env=staging"], "op", {"env": "prod"})

    def test_expires_caveat_not_reached(self):
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        _check_caveats([f"expires:{future}"], "op", {})

    def test_expires_caveat_past(self):
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        with pytest.raises(CaveatViolationError, match="expired"):
            _check_caveats([f"expires:{past}"], "op", {})

    def test_unknown_caveat_fail_safe(self):
        with pytest.raises(CaveatViolationError, match="fail-safe deny"):
            _check_caveats(["unknown:123"], "op", {})


# ---------------------------------------------------------------------------
# Integration tests for ReceiptStore
# ---------------------------------------------------------------------------

class TestReceiptStore:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.store = ReceiptStore()

    def test_issue_basic(self):
        receipt = self.store.issue(
            intent_id="intent-1",
            issuer="alice",
            action="transition_mission",
            scope={"allowed_actions": ["transition_mission"]},
        )
        assert receipt.receipt_id
        assert receipt.status == "active"
        assert receipt.uses_remaining == 1
        assert receipt.max_uses == 1

    def test_verify_success(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="exec", scope={})
        assert self.store.verify(receipt.receipt_id, "exec") is True

    def test_verify_out_of_scope(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="read", scope={"allowed_actions": ["read"]})
        assert self.store.verify(receipt.receipt_id, "write") is False

    def test_verify_caveat_violation(self):
        receipt = self.store.issue(
            intent_id="i1", issuer="bob", action="exec", caveats=["no_irreversible"]
        )
        assert self.store.verify(receipt.receipt_id, "exec", {"reversible": False}) is False

    def test_verify_dry_run_does_not_consume(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op", max_uses=2)
        assert self.store.verify(receipt.receipt_id, "op", dry_run=True) is True
        assert receipt.uses_remaining == 2  # unchanged

    def test_verify_consumes_use(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op", max_uses=2)
        assert self.store.verify(receipt.receipt_id, "op") is True
        assert receipt.uses_remaining == 1
        assert receipt.status == "active"
        # second use
        assert self.store.verify(receipt.receipt_id, "op") is True
        assert receipt.uses_remaining == 0
        assert receipt.status == "consumed"
        # third use fails
        assert self.store.verify(receipt.receipt_id, "op") is False

    def test_verify_after_revocation(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op")
        self.store.revoke(receipt.receipt_id)
        assert self.store.verify(receipt.receipt_id, "op") is False

    def test_revoke_active(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op")
        self.store.revoke(receipt.receipt_id)
        assert receipt.status == "revoked"

    def test_revoke_already_revoked_raises(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op")
        self.store.revoke(receipt.receipt_id)
        with pytest.raises(InvalidStatusTransitionError):
            self.store.revoke(receipt.receipt_id)

    def test_unrevoke_restores_active(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op")
        self.store.revoke(receipt.receipt_id)
        self.store.unrevoke(receipt.receipt_id)
        assert receipt.status == "active"
        # can be used again
        assert self.store.verify(receipt.receipt_id, "op") is True

    def test_unrevoke_non_revoked_raises(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op")
        with pytest.raises(InvalidStatusTransitionError):
            self.store.unrevoke(receipt.receipt_id)

    def test_expiry_auto_transition_on_verify(self):
        past = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op", expires_at=past)
        assert self.store.verify(receipt.receipt_id, "op") is False
        assert receipt.status == "expired"

    def test_require_unknown_raises(self):
        with pytest.raises(ReceiptNotFoundError):
            self.store.require("nonexistent")

    def test_ledger_integration(self, tmp_path):
        from agent_environment_lab.ai_native.causal_ledger import CausalLedger
        db_path = tmp_path / "ledger.db"
        ledger = CausalLedger(str(db_path))
        store = ReceiptStore(ledger=ledger)

        rec = store.issue(intent_id="i1", issuer="x", action="a")
        # Two events should have been recorded: receipt.issued
        events = ledger.list()
        assert any(e.event_type == "receipt.issued" for e in events)

        store.verify(rec.receipt_id, "a")
        events = ledger.list()
        assert any(e.event_type == "receipt.used" for e in events)

        store.revoke(rec.receipt_id)
        events = ledger.list()
        assert any(e.event_type == "receipt.revoked" for e in events)

        store.unrevoke(rec.receipt_id)
        events = ledger.list()
        assert any(e.event_type == "receipt.unrevoked" for e in events)

    def test_malformed_expiry_on_verify(self):
        receipt = self.store.issue(intent_id="i1", issuer="bob", action="op", expires_at="not_a_timestamp")
        assert self.store.verify(receipt.receipt_id, "op") is False
        assert receipt.status == "expired"
