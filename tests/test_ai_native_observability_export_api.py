"""
Tests for observability_export_api.
"""

import unittest
from unittest.mock import MagicMock, patch

from agent_environment_lab.ai_native.observability_export_api import (
    ExportRequest,
    ExportResult,
    ObservabilityExporter,
    ExportPolicyDeniedError,
    InvalidExportTypeError,
    EXPORT_TYPES,
)


class TestObservabilityExporter(unittest.TestCase):

    def setUp(self):
        # Create mocks for dependencies
        self.obs_facade = MagicMock()
        self.ledger = MagicMock()
        self.wallet = MagicMock()
        self.allocator = MagicMock()
        self.attention_scheduler = None
        self.proofs = []

        # Setup obs_facade metrics/traces/health to return empty JSON strings
        self.obs_facade.metrics.export_json.return_value = "{}"
        self.obs_facade.traces.export_json.return_value = "{}"
        self.obs_facade.health.export_json.return_value = "{}"

        # By default, wallet.authorize_action returns a decision object with allowed=False
        self._default_decision = MagicMock()
        self._default_decision.allowed = False

        # Set up wallet.require to return a mock grant (no error)
        self.wallet.require.return_value = MagicMock(spec_set=["grant_id"])

        # Setup allocator.list_allocations and list_budgets to return empty lists
        self.allocator.list_allocations.return_value = []
        self.allocator.list_budgets.return_value = []

    def _create_exporter(self):
        return ObservabilityExporter(
            obs_facade=self.obs_facade,
            ledger=self.ledger,
            wallet=self.wallet,
            allocator=self.allocator,
            attention_scheduler=self.attention_scheduler,
            proofs=self.proofs,
        )

    def test_export_with_no_policy_ref_denied(self):
        """Request with missing policy_ref should be denied."""
        exporter = self._create_exporter()
        request = ExportRequest(
            export_types=["metrics"],
            policy_ref="",  # missing
            requester="test",
        )
        result = exporter.export(request)
        self.assertEqual(result.status, "denied")
        self.assertIn("policy", result.errors)

    def test_export_with_denied_authorization_returns_denied(self):
        """When the wallet authorisation fails, the result should be denied."""
        self.wallet.authorize_action.return_value = MagicMock(allowed=False)
        exporter = self._create_exporter()
        request = ExportRequest(
            export_types=["metrics"],
            policy_ref="ai://capability/grant-1",
            requester="test",
        )
        result = exporter.export(request)
        self.assertEqual(result.status, "denied")
        self.assertIn("policy", result.errors)

    def test_export_with_valid_authorization_produces_data(self):
        """A successful authorisation should produce a completed result with data."""
        self.wallet.authorize_action.return_value = MagicMock(allowed=True)
        exporter = self._create_exporter()
        request = ExportRequest(
            export_types=["metrics", "traces", "health"],
            policy_ref="ai://capability/grant-2",
            requester="test",
        )
        result = exporter.export(request)
        self.assertEqual(result.status, "completed")
        self.assertIn("metrics", result.data)
        self.assertIn("traces", result.data)
        self.assertIn("health", result.data)

    def test_invalid_export_type_causes_failure(self):
        """An unrecognised export type should lead to 'denied' or 'failed' status."""
        self.wallet.authorize_action.return_value = MagicMock(allowed=True)
        exporter = self._create_exporter()
        request = ExportRequest(
            export_types=["bogus_type"],
            policy_ref="ai://capability/grant-3",
            requester="test",
        )
        result = exporter.export(request)
        self.assertNotEqual(result.status, "completed")
        self.assertIn("error", result.errors)

    def test_export_result_serialisation_roundtrip(self):
        """ExportResult should survive a dict round-trip."""
        original = ExportResult(
            request_id="req-1",
            status="completed",
            data={"metrics": {"count": 1}},
            errors={},
            exported_at="2024-01-01T00:00:00Z",
            metadata={"tag": "v1"},
        )
        d = original.to_dict()
        restored = ExportResult(**d)
        self.assertEqual(restored.request_id, original.request_id)
        self.assertEqual(restored.status, original.status)
        self.assertEqual(restored.data, original.data)

    def test_export_request_defaults_are_set(self):
        """ExportRequest should auto-generate request_id and created_at."""
        req = ExportRequest(export_types=["metrics"], policy_ref="ai://capability/test")
        self.assertTrue(len(req.request_id) > 0)
        self.assertTrue(len(req.created_at) > 0)
        self.assertEqual(req.state, "pending")


if __name__ == "__main__":
    unittest.main()
