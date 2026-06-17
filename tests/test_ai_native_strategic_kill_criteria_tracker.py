"""Tests for strategic kill criteria tracker."""

from agent_environment_lab.ai_native.strategic_kill_criteria_tracker import (
    AuthorityDeniedError,
    CriterionNotFoundError,
    InvalidOperatorError,
    InvalidStatusTransitionError,
    KillCriterion,
    KillCriteriaTracker,
    KillDecision,
    MetricSnapshot,
)
import pytest
from unittest.mock import MagicMock


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_wallet(allowed: bool = True, reason: str = ""):
    wallet = MagicMock()
    auth_result = MagicMock()
    auth_result.allowed = allowed
    auth_result.reason = reason
    wallet.authorize_action.return_value = auth_result
    return wallet


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestKillCriterion:
    def test_valid_operator(self):
        crit = KillCriterion(
            description="cost overrun",
            metric_name="cost",
            operator=">",
            threshold=1000,
        )
        assert crit.operator == ">"

    def test_invalid_operator(self):
        with pytest.raises(InvalidOperatorError):
            KillCriterion(metric_name="n", operator="!=", threshold=0)


class TestMetricSnapshot:
    def test_default_ids(self):
        snap = MetricSnapshot(values={"a": 1})
        assert snap.snapshot_id
        assert snap.measured_at

    def test_roundtrip(self):
        snap = MetricSnapshot(
            snapshot_id="s1",
            measured_at="2024-01-01T00:00:00Z",
            values={"x": 10.0}
        )
        assert snap.snapshot_id == "s1"
        assert snap.values["x"] == 10.0


class TestKillDecision:
    def test_triggered_sets_status_triggered(self):
        dec = KillDecision(
            criterion_id="c1",
            snapshot_id="s1",
            actual_value=200,
            triggered=True,
            status="acknowledged"  # will be corrected
        )
        assert dec.status == "triggered"


class TestTrackerBasic:
    def setup_method(self):
        self.tracker = KillCriteriaTracker()

    def test_add_criterion(self):
        crit = KillCriterion(metric_name="cost", threshold=100)
        self.tracker.add_criterion(crit)
        assert len(self.tracker.get_criteria()) == 1
        assert self.tracker.get_criterion(crit.criterion_id) == crit

    def test_add_duplicate_raises(self):
        crit = KillCriterion(metric_name="cost")
        self.tracker.add_criterion(crit)
        with pytest.raises(KeyError):
            self.tracker.add_criterion(crit)

    def test_remove_criterion(self):
        crit = KillCriterion(metric_name="cost")
        self.tracker.add_criterion(crit)
        removed = self.tracker.remove_criterion(crit.criterion_id)
        assert removed == crit
        assert len(self.tracker.get_criteria()) == 0

    def test_remove_missing_raises(self):
        with pytest.raises(CriterionNotFoundError):
            self.tracker.remove_criterion("nonexistent")

    def test_evaluate_no_criteria(self):
        snap = MetricSnapshot(values={"cost": 120})
        decisions = self.tracker.evaluate(snap)
        assert decisions == []

    def test_evaluate_single_criterion_triggered(self):
        crit = KillCriterion(metric_name="cost", operator=">=", threshold=100)
        self.tracker.add_criterion(crit)
        snap = MetricSnapshot(values={"cost": 150})
        decisions = self.tracker.evaluate(snap)
        assert len(decisions) == 1
        assert decisions[0].triggered is True
        assert decisions[0].action_taken == crit.recommended_action
        assert decisions[0].actual_value == 150

    def test_evaluate_not_triggered(self):
        crit = KillCriterion(metric_name="cost", operator=">=", threshold=200)
        self.tracker.add_criterion(crit)
        snap = MetricSnapshot(values={"cost": 150})
        decisions = self.tracker.evaluate(snap)
        assert len(decisions) == 0

    def test_evaluate_missing_metric(self):
        crit = KillCriterion(metric_name="latency", operator=">", threshold=5)
        self.tracker.add_criterion(crit)
        snap = MetricSnapshot(values={"cost": 100})
        decisions = self.tracker.evaluate(snap)
        assert len(decisions) == 0

    def test_decision_recorded(self):
        crit = KillCriterion(metric_name="cost", operator=">", threshold=0)
        self.tracker.add_criterion(crit)
        snap = MetricSnapshot(values={"cost": 100})
        self.tracker.evaluate(snap)
        decisions = self.tracker.get_decisions()
        assert len(decisions) == 1

    def test_record_decision_explicitly(self):
        dec = KillDecision(criterion_id="manual", snapshot_id="s", actual_value=1.0)
        self.tracker.record_decision(dec)
        assert self.tracker.get_decision(dec.decision_id) == dec

    def test_update_decision_status_valid(self):
        crit = KillCriterion(metric_name="cost", threshold=0)
        self.tracker.add_criterion(crit)
        self.tracker.evaluate(MetricSnapshot(values={"cost": 10}))
        dec = self.tracker.get_decisions()[0]
        assert dec.status == "triggered"
        self.tracker.update_decision_status(dec.decision_id, "acknowledged")
        assert dec.status == "acknowledged"
        self.tracker.update_decision_status(dec.decision_id, "executed")
        assert dec.status == "executed"
        self.tracker.update_decision_status(dec.decision_id, "resolved")
        assert dec.status == "resolved"

    def test_update_decision_status_invalid_transition(self):
        crit = KillCriterion(metric_name="cost", threshold=0)
        self.tracker.add_criterion(crit)
        self.tracker.evaluate(MetricSnapshot(values={"cost": 10}))
        dec = self.tracker.get_decisions()[0]
        with pytest.raises(InvalidStatusTransitionError):
            self.tracker.update_decision_status(dec.decision_id, "executed")  # from triggered, only acknowledged allowed

    def test_export_summary(self):
        crit = KillCriterion(metric_name="cost", threshold=0)
        self.tracker.add_criterion(crit)
        self.tracker.evaluate(MetricSnapshot(values={"cost": 10}))
        summary = self.tracker.export_summary()
        assert summary["criteria_count"] == 1
        assert summary["enabled_criteria_count"] == 1
        assert summary["decision_count"] == 1
        assert len(summary["triggered_decisions"]) == 1


class TestTrackerWithAuthority:
    def test_authority_allowed(self):
        wallet = make_mock_wallet(allowed=True)
        tracker = KillCriteriaTracker(wallet=wallet)
        crit = KillCriterion(metric_name="x", threshold=1)
        tracker.add_criterion(crit, grant_id="grant-ok")
        wallet.authorize_action.assert_called_once()
        # evaluate
        tracker.evaluate(MetricSnapshot(values={"x": 2}), grant_id="grant-ok")

    def test_authority_denied_add_criterion(self):
        wallet = make_mock_wallet(allowed=False, reason="not allowed")
        tracker = KillCriteriaTracker(wallet=wallet)
        crit = KillCriterion(metric_name="x", threshold=1)
        with pytest.raises(AuthorityDeniedError) as excinfo:
            tracker.add_criterion(crit, grant_id="grant-bad")
        assert "not allowed" in str(excinfo.value)

    def test_authority_denied_evaluate(self):
        wallet = make_mock_wallet(allowed=False, reason="forbidden")
        tracker = KillCriteriaTracker(wallet=wallet)
        crit = KillCriterion(metric_name="x", threshold=1)
        tracker.add_criterion(crit)  # no grant, allowed
        with pytest.raises(AuthorityDeniedError):
            tracker.evaluate(MetricSnapshot(values={"x": 2}), grant_id="bad")

    def test_no_wallet_bypasses_authority(self):
        tracker = KillCriteriaTracker()  # no wallet
        # no error even with grant_id
        crit = KillCriterion(metric_name="cost", threshold=0)
        tracker.add_criterion(crit, grant_id="ignored")
        tracker.evaluate(MetricSnapshot(values={"cost": 1}), grant_id="ignored")
        assert len(tracker.get_decisions()) == 1


class TestTrackerWithLedger:
    def test_ledger_records_triggered_event(self):
        mock_ledger = MagicMock()
        tracker = KillCriteriaTracker(ledger=mock_ledger)
        crit = KillCriterion(metric_name="cost", threshold=10)
        tracker.add_criterion(crit)
        tracker.evaluate(MetricSnapshot(values={"cost": 15}))
        mock_ledger.append.assert_called_once()
        call_args = mock_ledger.append.call_args[1]
        assert call_args["event_type"] == "kill_criteria.triggered"
        assert call_args["passed"] is True
        assert call_args["evidence"]["actual_value"] == 15


class TestEdgeCases:
    def test_all_operators(self):
        for op in (">", "<", ">=", "<=", "=="):
            crit = KillCriterion(metric_name="m", operator=op, threshold=5)
            tracker = KillCriteriaTracker()
            tracker.add_criterion(crit)
            # trigger scenarios: for >, value 6 triggers; for <, value 4 triggers; >= value 5 triggers; <= 5 triggers; == 5 triggers
            if op in (">=", "<=", "=="):
                snap = MetricSnapshot(values={"m": 5})
                decisions = tracker.evaluate(snap)
                assert len(decisions) == 1
            elif op == ">":
                snap = MetricSnapshot(values={"m": 6})
                decisions = tracker.evaluate(snap)
                assert len(decisions) == 1
                # no trigger if equal
                self.tracker2 = KillCriteriaTracker()
                self.tracker2.add_criterion(crit)
                snap2 = MetricSnapshot(values={"m": 5})
                dec2 = self.tracker2.evaluate(snap2)
                assert len(dec2) == 0
            elif op == "<":
                snap = MetricSnapshot(values={"m": 4})
                decisions = tracker.evaluate(snap)
                assert len(decisions) == 1

    def test_disabled_criterion_not_evaluated(self):
        crit = KillCriterion(metric_name="cost", threshold=0, enabled=False)
        tracker = KillCriteriaTracker()
        tracker.add_criterion(crit)
        decisions = tracker.evaluate(MetricSnapshot(values={"cost": 100}))
        assert len(decisions) == 0

    def test_manual_decision_does_not_autocorrect_status_if_not_triggered(self):
        # a manually recorded non-triggered decision retains its status
        dec = KillDecision(
            criterion_id="c", snapshot_id="s", actual_value=0,
            triggered=False, status="acknowledged"
        )
        tracker = KillCriteriaTracker()
        tracker.record_decision(dec)
        stored = tracker.get_decision(dec.decision_id)
        assert stored.status == "acknowledged"

    def test_get_decision_raises_keyerror(self):
        tracker = KillCriteriaTracker()
        with pytest.raises(KeyError):
            tracker.get_decision("nonexistent")
