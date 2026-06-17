"""
Tests for worker budget accounting module.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest

from agent_environment_lab.ai_native.worker_budget_accounting import (
    BudgetExhaustedError,
    BudgetPolicy,
    BudgetUsage,
    CampaignNotFoundError,
    InvalidStatusTransitionError,
    UnknownBudgetPolicyError,
    WorkerBudgetAccounting,
    WorkerBudgetRecord,
)


class TestWorkerBudgetAccounting(unittest.TestCase):
    """Test suite for WorkerBudgetAccounting."""

    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self._tmp.close()
        self.db_path = self._tmp.name
        self.accounting = WorkerBudgetAccounting(self.db_path)

    def tearDown(self) -> None:
        self.accounting.close()
        if os.path.exists(self.db_path):
            os.unlink(self.db_path)

    # ------------------------------------------------------------------
    # Campaign creation
    # ------------------------------------------------------------------

    def test_create_campaign_default_policy(self) -> None:
        """Create a campaign with default unlimited policy."""
        record = self.accounting.create_campaign("campaign-1")
        self.assertEqual(record.campaign_id, "campaign-1")
        self.assertEqual(record.budget_policy, "unlimited")
        self.assertEqual(record.status, "active")
        self.assertEqual(record.model_calls, 0)
        self.assertEqual(record.estimated_tokens, 0)
        self.assertEqual(record.wall_time_seconds, 0.0)
        self.assertEqual(record.retry_count, 0)
        self.assertEqual(record.rescue_count, 0)

    def test_create_campaign_fixed_policy(self) -> None:
        """Create a campaign with fixed budget policy."""
        record = self.accounting.create_campaign(
            "campaign-fixed",
            budget_policy="fixed",
            metadata={
                "max_model_calls": 10,
                "max_estimated_tokens": 5000,
                "max_wall_time_seconds": 60.0,
                "max_retries": 3,
                "max_rescues": 1,
            },
        )
        self.assertEqual(record.budget_policy, "fixed")
        self.assertEqual(record.metadata["max_model_calls"], 10)

    def test_create_campaign_per_task_policy(self) -> None:
        """Create a campaign with per_task budget policy."""
        record = self.accounting.create_campaign(
            "campaign-per-task",
            budget_policy="per_task",
        )
        self.assertEqual(record.budget_policy, "per_task")

    def test_create_campaign_invalid_policy(self) -> None:
        """Creating a campaign with an invalid policy raises."""
        with self.assertRaises(UnknownBudgetPolicyError):
            self.accounting.create_campaign("bad", budget_policy="invalid")

    def test_create_campaign_empty_id(self) -> None:
        """Creating a campaign with empty ID raises."""
        with self.assertRaises(ValueError):
            self.accounting.create_campaign("")

    def test_create_campaign_duplicate(self) -> None:
        """Creating a duplicate campaign raises."""
        self.accounting.create_campaign("dup")
        with self.assertRaises(ValueError):
            self.accounting.create_campaign("dup")

    # ------------------------------------------------------------------
    # Campaign retrieval
    # ------------------------------------------------------------------

    def test_get_campaign_exists(self) -> None:
        """Get an existing campaign."""
        self.accounting.create_campaign("get-me")
        record = self.accounting.get_campaign("get-me")
        self.assertIsNotNone(record)
        self.assertEqual(record.campaign_id, "get-me")

    def test_get_campaign_not_found(self) -> None:
        """Get a non-existent campaign returns None."""
        record = self.accounting.get_campaign("nonexistent")
        self.assertIsNone(record)

    def test_require_campaign_exists(self) -> None:
        """Require an existing campaign."""
        self.accounting.create_campaign("req-me")
        record = self.accounting.require_campaign("req-me")
        self.assertEqual(record.campaign_id, "req-me")

    def test_require_campaign_not_found(self) -> None:
        """Require a non-existent campaign raises."""
        with self.assertRaises(CampaignNotFoundError):
            self.accounting.require_campaign("nonexistent")

    def test_list_campaigns(self) -> None:
        """List all campaigns."""
        self.accounting.create_campaign("a")
        self.accounting.create_campaign("b")
        campaigns = self.accounting.list_campaigns()
        self.assertEqual(len(campaigns), 2)

    def test_list_campaigns_filter_status(self) -> None:
        """List campaigns filtered by status."""
        self.accounting.create_campaign("active-1")
        self.accounting.create_campaign("active-2")
        self.accounting.create_campaign("to-exhaust")
        self.accounting.exhaust_campaign("to-exhaust", reason="test")
        active = self.accounting.list_campaigns(status="active")
        exhausted = self.accounting.list_campaigns(status="exhausted")
        self.assertEqual(len(active), 2)
        self.assertEqual(len(exhausted), 1)

    def test_list_campaigns_filter_policy(self) -> None:
        """List campaigns filtered by budget policy."""
        self.accounting.create_campaign("u1", budget_policy="unlimited")
        self.accounting.create_campaign("u2", budget_policy="unlimited")
        self.accounting.create_campaign("f1", budget_policy="fixed")
        unlimited = self.accounting.list_campaigns(budget_policy="unlimited")
        fixed = self.accounting.list_campaigns(budget_policy="fixed")
        self.assertEqual(len(unlimited), 2)
        self.assertEqual(len(fixed), 1)

    # ------------------------------------------------------------------
    # Model call recording
    # ------------------------------------------------------------------

    def test_record_model_call(self) -> None:
        """Record a model call increments counters."""
        self.accounting.create_campaign("mc-1")
        record = self.accounting.record_model_call(
            "mc-1",
            estimated_tokens=100,
            wall_time_seconds=2.5,
        )
        self.assertEqual(record.model_calls, 1)
        self.assertEqual(record.estimated_tokens, 100)
        self.assertEqual(record.wall_time_seconds, 2.5)

    def test_record_multiple_model_calls(self) -> None:
        """Record multiple model calls accumulates."""
        self.accounting.create_campaign("mc-multi")
        self.accounting.record_model_call("mc-multi", estimated_tokens=50, wall_time_seconds=1.0)
        self.accounting.record_model_call("mc-multi", estimated_tokens=150, wall_time_seconds=3.0)
        record = self.accounting.get_campaign("mc-multi")
        self.assertEqual(record.model_calls, 2)
        self.assertEqual(record.estimated_tokens, 200)
        self.assertEqual(record.wall_time_seconds, 4.0)

    def test_record_model_call_budget_exhausted(self) -> None:
        """Model call exceeding budget raises."""
        self.accounting.create_campaign(
            "mc-budget",
            budget_policy="fixed",
            metadata={"max_model_calls": 2},
        )
        self.accounting.record_model_call("mc-budget")
        self.accounting.record_model_call("mc-budget")
        with self.assertRaises(BudgetExhaustedError):
            self.accounting.record_model_call("mc-budget")

    def test_record_model_call_token_budget_exhausted(self) -> None:
        """Model call exceeding token budget raises."""
        self.accounting.create_campaign(
            "mc-token-budget",
            budget_policy="fixed",
            metadata={"max_estimated_tokens": 100},
        )
        self.accounting.record_model_call("mc-token-budget", estimated_tokens=60)
        self.accounting.record_model_call("mc-token-budget", estimated_tokens=40)
        with self.assertRaises(BudgetExhaustedError):
            self.accounting.record_model_call("mc-token-budget", estimated_tokens=10)

    def test_record_model_call_wall_time_budget_exhausted(self) -> None:
        """Model call exceeding wall time budget raises."""
        self.accounting.create_campaign(
            "mc-wall-budget",
            budget_policy="fixed",
            metadata={"max_wall_time_seconds": 10.0},
        )
        self.accounting.record_model_call("mc-wall-budget", wall_time_seconds=6.0)
        self.accounting.record_model_call("mc-wall-budget", wall_time_seconds=4.0)
        with self.assertRaises(BudgetExhaustedError):
            self.accounting.record_model_call("mc-wall-budget", wall_time_seconds=1.0)

    def test_record_model_call_unlimited_no_limit(self) -> None:
        """Unlimited policy never raises BudgetExhaustedError."""
        self.accounting.create_campaign("mc-unlimited")
        for _ in range(100):
            self.accounting.record_model_call("mc-unlimited", estimated_tokens=1000, wall_time_seconds=10.0)
        record = self.accounting.get_campaign("mc-unlimited")
        self.assertEqual(record.model_calls, 100)

    def test_record_model_call_negative_tokens(self) -> None:
        """Negative estimated_tokens raises ValueError."""
        self.accounting.create_campaign("mc-neg")
        with self.assertRaises(ValueError):
            self.accounting.record_model_call("mc-neg", estimated_tokens=-1)

    def test_record_model_call_negative_wall_time(self) -> None:
        """Negative wall_time_seconds raises ValueError."""
        self.accounting.create_campaign("mc-neg-wall")
        with self.assertRaises(ValueError):
            self.accounting.record_model_call("mc-neg-wall", wall_time_seconds=-1.0)

    # ------------------------------------------------------------------
    # Retry recording
    # ------------------------------------------------------------------

    def test_record_retry(self) -> None:
        """Record a retry increments retry_count."""
        self.accounting.create_campaign("retry-1")
        record = self.accounting.record_retry("retry-1")
        self.assertEqual(record.retry_count, 1)

    def test_record_multiple_retries(self) -> None:
        """Record multiple retries accumulates."""
        self.accounting.create_campaign("retry-multi")
        self.accounting.record_retry("retry-multi")
        self.accounting.record_retry("retry-multi")
        record = self.accounting.get_campaign("retry-multi")
        self.assertEqual(record.retry_count, 2)

    def test_record_retry_budget_exhausted(self) -> None:
        """Retry exceeding budget raises."""
        self.accounting.create_campaign(
            "retry-budget",
            budget_policy="fixed",
            metadata={"max_retries": 2},
        )
        self.accounting.record_retry("retry-budget")
        self.accounting.record_retry("retry-budget")
        with self.assertRaises(BudgetExhaustedError):
            self.accounting.record_retry("retry-budget")

    def test_record_retry_unlimited_no_limit(self) -> None:
        """Unlimited policy never raises on retry."""
        self.accounting.create_campaign("retry-unlimited")
        for _ in range(50):
            self.accounting.record_retry("retry-unlimited")
        record = self.accounting.get_campaign("retry-unlimited")
        self.assertEqual(record.retry_count, 50)

    # ------------------------------------------------------------------
    # Rescue recording
    # ------------------------------------------------------------------

    def test_record_rescue(self) -> None:
        """Record a rescue increments rescue_count."""
        self.accounting.create_campaign("rescue-1")
        record = self.accounting.record_rescue("rescue-1")
        self.assertEqual(record.rescue_count, 1)

    def test_record_multiple_rescues(self) -> None:
        """Record multiple rescues accumulates."""
        self.accounting.create_campaign("rescue-multi")
        self.accounting.record_rescue("rescue-multi")
        self.accounting.record_rescue("rescue-multi")
        record = self.accounting.get_campaign("rescue-multi")
        self.assertEqual(record.rescue_count, 2)

    def test_record_rescue_budget_exhausted(self) -> None:
        """Rescue exceeding budget raises."""
        self.accounting.create_campaign(
            "rescue-budget",
            budget_policy="fixed",
            metadata={"max_rescues": 1},
        )
        self.accounting.record_rescue("rescue-budget")
        with self.assertRaises(BudgetExhaustedError):
            self.accounting.record_rescue("rescue-budget")

    def test_record_rescue_unlimited_no_limit(self) -> None:
        """Unlimited policy never raises on rescue."""
        self.accounting.create_campaign("rescue-unlimited")
        for _ in range(25):
            self.accounting.record_rescue("rescue-unlimited")
        record = self.accounting.get_campaign("rescue-unlimited")
        self.assertEqual(record.rescue_count, 25)

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def test_exhaust_campaign(self) -> None:
        """Exhaust a campaign transitions to exhausted."""
        self.accounting.create_campaign("exhaust-me")
        record = self.accounting.exhaust_campaign("exhaust-me", reason="budget used up")
        self.assertEqual(record.status, "exhausted")

    def test_revoke_campaign(self) -> None:
        """Revoke a campaign transitions to revoked."""
        self.accounting.create_campaign("revoke-me")
        record = self.accounting.revoke_campaign("revoke-me", reason="policy violation")
        self.assertEqual(record.status, "revoked")

    def test_expire_campaign(self) -> None:
        """Expire a campaign transitions to expired."""
        self.accounting.create_campaign("expire-me")
        record = self.accounting.expire_campaign("expire-me", reason="TTL reached")
        self.assertEqual(record.status, "expired")

    def test_transition_from_exhausted_to_revoked(self) -> None:
        """Exhausted -> revoked is valid."""
        self.accounting.create_campaign("exhaust-revoke")
        self.accounting.exhaust_campaign("exhaust-revoke")
        record = self.accounting.revoke_campaign("exhaust-revoke")
        self.assertEqual(record.status, "revoked")

    def test_transition_from_revoked_to_exhausted_invalid(self) -> None:
        """Revoked -> exhausted is invalid."""
        self.accounting.create_campaign("revoked-no-exhaust")
        self.accounting.revoke_campaign("revoked-no-exhaust")
        with self.assertRaises(InvalidStatusTransitionError):
            self.accounting.exhaust_campaign("revoked-no-exhaust")

    def test_transition_from_active_to_active_invalid(self) -> None:
        """Active -> active is not a valid transition (no-op not allowed)."""
        self.accounting.create_campaign("active-stay")
        # There's no direct active->active method; this tests that the
        # transition validation catches it if called internally.
        with self.assertRaises(InvalidStatusTransitionError):
            self.accounting._transition_campaign("active-stay", "active")

    # ------------------------------------------------------------------
    # Usage queries
    # ------------------------------------------------------------------

    def test_get_usage_unlimited(self) -> None:
        """Usage for unlimited policy shows sentinel remaining."""
        self.accounting.create_campaign("usage-unlimited")
        self.accounting.record_model_call("usage-unlimited", estimated_tokens=100, wall_time_seconds=5.0)
        usage = self.accounting.get_usage("usage-unlimited")
        self.assertEqual(usage.model_calls, 1)
        self.assertEqual(usage.estimated_tokens, 100)
        self.assertEqual(usage.wall_time_seconds, 5.0)
        self.assertEqual(usage.budget_policy, "unlimited")
        self.assertEqual(usage.model_calls_remaining, 999999999)

    def test_get_usage_fixed(self) -> None:
        """Usage for fixed policy shows correct remaining."""
        self.accounting.create_campaign(
            "usage-fixed",
            budget_policy="fixed",
            metadata={
                "max_model_calls": 10,
                "max_estimated_tokens": 1000,
                "max_wall_time_seconds": 60.0,
                "max_retries": 3,
                "max_rescues": 1,
            },
        )
        self.accounting.record_model_call("usage-fixed", estimated_tokens=200, wall_time_seconds=10.0)
        self.accounting.record_retry("usage-fixed")
        usage = self.accounting.get_usage("usage-fixed")
        self.assertEqual(usage.model_calls, 1)
        self.assertEqual(usage.estimated_tokens, 200)
        self.assertEqual(usage.wall_time_seconds, 10.0)
        self.assertEqual(usage.retry_count, 1)
        self.assertEqual(usage.rescue_count, 0)
        self.assertEqual(usage.model_calls_remaining, 9)
        self.assertEqual(usage.estimated_tokens_remaining, 800)
        self.assertAlmostEqual(usage.wall_time_remaining, 50.0)
        self.assertEqual(usage.retries_remaining, 2)
        self.assertEqual(usage.rescues_remaining, 1)

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def test_campaign_events(self) -> None:
        """Events are recorded for campaign operations."""
        self.accounting.create_campaign("events-1")
        self.accounting.record_model_call("events-1", estimated_tokens=50)
        self.accounting.record_retry("events-1")
        self.accounting.record_rescue("events-1")
        self.accounting.exhaust_campaign("events-1", reason="done")
        events = self.accounting.campaign_events(campaign_id="events-1")
        self.assertGreaterEqual(len(events), 4)
        event_types = [e.event_type for e in events]
        self.assertIn("campaign_created", event_types)
        self.assertIn("model_call", event_types)
        self.assertIn("retry", event_types)
        self.assertIn("rescue", event_types)
        self.assertIn("status_change", event_types)

    def test_campaign_events_filter_type(self) -> None:
        """Events can be filtered by event_type."""
        self.accounting.create_campaign("events-filter")
        self.accounting.record_model_call("events-filter")
        self.accounting.record_retry("events-filter")
        model_events = self.accounting.campaign_events(campaign_id="events-filter", event_type="model_call")
        retry_events = self.accounting.campaign_events(campaign_id="events-filter", event_type="retry")
        self.assertEqual(len(model_events), 1)
        self.assertEqual(len(retry_events), 1)

    def test_all_events(self) -> None:
        """All events across campaigns are returned."""
        self.accounting.create_campaign("all-a")
        self.accounting.create_campaign("all-b")
        self.accounting.record_model_call("all-a")
        self.accounting.record_retry("all-b")
        events = self.accounting.all_events()
        self.assertGreaterEqual(len(events), 4)

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_record_model_call_nonexistent_campaign(self) -> None:
        """Recording a model call on a nonexistent campaign raises."""
        with self.assertRaises(CampaignNotFoundError):
            self.accounting.record_model_call("nonexistent")

    def test_record_retry_nonexistent_campaign(self) -> None:
        """Recording a retry on a nonexistent campaign raises."""
        with self.assertRaises(CampaignNotFoundError):
            self.accounting.record_retry("nonexistent")

    def test_record_rescue_nonexistent_campaign(self) -> None:
        """Recording a rescue on a nonexistent campaign raises."""
        with self.assertRaises(CampaignNotFoundError):
            self.accounting.record_rescue("nonexistent")

    def test_status_transition_nonexistent_campaign(self) -> None:
        """Status transition on a nonexistent campaign raises."""
        with self.assertRaises(CampaignNotFoundError):
            self.accounting.exhaust_campaign("nonexistent")

    def test_get_usage_nonexistent_campaign(self) -> None:
        """Getting usage for a nonexistent campaign raises."""
        with self.assertRaises(CampaignNotFoundError):
            self.accounting.get_usage("nonexistent")

    def test_campaign_events_nonexistent(self) -> None:
        """Events for a nonexistent campaign returns empty list."""
        events = self.accounting.campaign_events(campaign_id="nonexistent")
        self.assertEqual(events, [])

    def test_metadata_preserved(self) -> None:
        """Metadata is preserved through operations."""
        self.accounting.create_campaign(
            "meta-test",
            metadata={"key": "value", "number": 42},
        )
        record = self.accounting.get_campaign("meta-test")
        self.assertEqual(record.metadata["key"], "value")
        self.assertEqual(record.metadata["number"], 42)

    def test_timestamps_set(self) -> None:
        """Timestamps are set on creation."""
        record = self.accounting.create_campaign("timestamps")
        self.assertGreater(record.created_at, 0)
        self.assertGreater(record.updated_at, 0)
        self.assertEqual(record.created_at, record.updated_at)

    def test_updated_at_changes(self) -> None:
        """Updated_at changes after an operation."""
        self.accounting.create_campaign("updated")
        original = self.accounting.get_campaign("updated")
        time.sleep(0.01)
        self.accounting.record_model_call("updated")
        updated = self.accounting.get_campaign("updated")
        self.assertGreater(updated.updated_at, original.updated_at)

    # ------------------------------------------------------------------
    # BudgetPolicy dataclass (used for configuration)
    # ------------------------------------------------------------------

    def test_budget_policy_dataclass(self) -> None:
        """BudgetPolicy dataclass works correctly."""
        policy = BudgetPolicy(
            policy_type="fixed",
            max_model_calls=10,
            max_estimated_tokens=5000,
            max_wall_time_seconds=60.0,
            max_retries=3,
            max_rescues=1,
            description="Test policy",
        )
        self.assertEqual(policy.policy_type, "fixed")
        self.assertEqual(policy.max_model_calls, 10)
        self.assertEqual(policy.max_estimated_tokens, 5000)
        self.assertEqual(policy.max_wall_time_seconds, 60.0)
        self.assertEqual(policy.max_retries, 3)
        self.assertEqual(policy.max_rescues, 1)
        self.assertEqual(policy.description, "Test policy")

    def test_budget_policy_defaults(self) -> None:
        """BudgetPolicy defaults are zero."""
        policy = BudgetPolicy(policy_type="unlimited")
        self.assertEqual(policy.max_model_calls, 0)
        self.assertEqual(policy.max_estimated_tokens, 0)
        self.assertEqual(policy.max_wall_time_seconds, 0.0)
        self.assertEqual(policy.max_retries, 0)
        self.assertEqual(policy.max_rescues, 0)

    # ------------------------------------------------------------------
    # WorkerBudgetRecord dataclass
    # ------------------------------------------------------------------

    def test_worker_budget_record_defaults(self) -> None:
        """WorkerBudgetRecord defaults are zero."""
        record = WorkerBudgetRecord(campaign_id="test")
        self.assertEqual(record.model_calls, 0)
        self.assertEqual(record.estimated_tokens, 0)
        self.assertEqual(record.wall_time_seconds, 0.0)
        self.assertEqual(record.retry_count, 0)
        self.assertEqual(record.rescue_count, 0)
        self.assertEqual(record.budget_policy, "unlimited")
        self.assertEqual(record.status, "active")

    # ------------------------------------------------------------------
    # BudgetUsage dataclass
    # ------------------------------------------------------------------

    def test_budget_usage_dataclass(self) -> None:
        """BudgetUsage dataclass works correctly."""
        usage = BudgetUsage(
            campaign_id="test",
            model_calls=5,
            estimated_tokens=1000,
            wall_time_seconds=30.0,
            retry_count=2,
            rescue_count=1,
            budget_policy="fixed",
            status="active",
            model_calls_remaining=5,
            estimated_tokens_remaining=4000,
            wall_time_remaining=30.0,
            retries_remaining=1,
            rescues_remaining=0,
        )
        self.assertEqual(usage.campaign_id, "test")
        self.assertEqual(usage.model_calls, 5)
        self.assertEqual(usage.estimated_tokens, 1000)
        self.assertEqual(usage.wall_time_seconds, 30.0)
        self.assertEqual(usage.retry_count, 2)
        self.assertEqual(usage.rescue_count, 1)
        self.assertEqual(usage.model_calls_remaining, 5)
        self.assertEqual(usage.estimated_tokens_remaining, 4000)
        self.assertEqual(usage.wall_time_remaining, 30.0)
        self.assertEqual(usage.retries_remaining, 1)
        self.assertEqual(usage.rescues_remaining, 0)


if __name__ == "__main__":
    unittest.main()
