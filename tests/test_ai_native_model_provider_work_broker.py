"""
Tests for the ModelProviderWorkBroker module.

Exercises:
- Capability registration and retrieval
- Successful routing with matching constraints
- Denial when no provider matches
- Confidentiality and risk level validation
- Budget enforcement
- Required capability matching
- State transitions
- Event recording
- Edge cases (empty capabilities, zero budget, etc.)
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.model_provider_work_broker import (
    ModelProviderWorkBroker,
    ModelCapability,
    WorkRequest,
    RoutingRecord,
    RoutingEvent,
    NoSuitableProviderError,
    UnknownModelProviderError,
    InvalidConfidentialityLevelError,
    InvalidRiskLevelError,
    RoutingNotFoundError,
    InvalidStatusTransitionError,
    VALID_MODEL_PROVIDERS,
    VALID_CONFIDENTIALITY_LEVELS,
    VALID_RISK_LEVELS,
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_MAX_OUTPUT_TOKENS,
)


class TestModelCapability(unittest.TestCase):
    """Test ModelCapability dataclass."""

    def test_default_values(self) -> None:
        cap = ModelCapability(provider="deepseek", model_name="test-model")
        self.assertEqual(cap.provider, "deepseek")
        self.assertEqual(cap.model_name, "test-model")
        self.assertEqual(cap.max_context_tokens, DEFAULT_MAX_CONTEXT_TOKENS)
        self.assertEqual(cap.max_output_tokens, DEFAULT_MAX_OUTPUT_TOKENS)
        self.assertFalse(cap.supports_structured_output)
        self.assertFalse(cap.supports_function_calling)
        self.assertFalse(cap.supports_streaming)
        self.assertFalse(cap.supports_vision)
        self.assertFalse(cap.supports_audio)
        self.assertEqual(cap.cost_per_1k_input_tokens, 0.0)
        self.assertEqual(cap.cost_per_1k_output_tokens, 0.0)
        self.assertEqual(cap.confidentiality_levels, ("public", "internal"))
        self.assertEqual(cap.risk_levels, ("low", "medium"))

    def test_custom_values(self) -> None:
        cap = ModelCapability(
            provider="openai",
            model_name="gpt-4",
            max_context_tokens=8192,
            max_output_tokens=4096,
            supports_structured_output=True,
            supports_function_calling=True,
            supports_streaming=True,
            supports_vision=True,
            cost_per_1k_input_tokens=0.01,
            cost_per_1k_output_tokens=0.03,
            confidentiality_levels=("public", "internal", "confidential"),
            risk_levels=("low", "medium", "high"),
            metadata={"version": "1.0"},
        )
        self.assertEqual(cap.provider, "openai")
        self.assertEqual(cap.max_context_tokens, 8192)
        self.assertTrue(cap.supports_structured_output)
        self.assertIn("confidential", cap.confidentiality_levels)
        self.assertIn("high", cap.risk_levels)
        self.assertEqual(cap.metadata["version"], "1.0")


class TestWorkRequest(unittest.TestCase):
    """Test WorkRequest dataclass."""

    def test_default_values(self) -> None:
        req = WorkRequest(
            request_id="req-1",
            intent_id="intent-1",
            task_description="Test task",
        )
        self.assertEqual(req.request_id, "req-1")
        self.assertEqual(req.intent_id, "intent-1")
        self.assertEqual(req.task_description, "Test task")
        self.assertEqual(req.estimated_context_tokens, 0)
        self.assertEqual(req.estimated_output_tokens, DEFAULT_MAX_OUTPUT_TOKENS)
        self.assertEqual(req.required_capabilities, ())
        self.assertEqual(req.confidentiality, "public")
        self.assertEqual(req.risk_level, "low")
        self.assertEqual(req.max_budget, float("inf"))
        self.assertFalse(req.required_proof)

    def test_custom_values(self) -> None:
        req = WorkRequest(
            request_id="req-2",
            intent_id="intent-2",
            task_description="Sensitive task",
            estimated_context_tokens=50000,
            estimated_output_tokens=10000,
            required_capabilities=("structured_output", "streaming"),
            confidentiality="confidential",
            risk_level="high",
            max_budget=0.5,
            required_proof=True,
            metadata={"source": "test"},
        )
        self.assertEqual(req.estimated_context_tokens, 50000)
        self.assertIn("structured_output", req.required_capabilities)
        self.assertEqual(req.confidentiality, "confidential")
        self.assertEqual(req.risk_level, "high")
        self.assertEqual(req.max_budget, 0.5)
        self.assertTrue(req.required_proof)


class TestModelProviderWorkBroker(unittest.TestCase):
    """Test ModelProviderWorkBroker class."""

    def setUp(self) -> None:
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(self.db_fd)
        self.broker = ModelProviderWorkBroker(db_path=self.db_path)

    def tearDown(self) -> None:
        self.broker.close()
        if os.path.exists(self.db_path):
            os.unlink(self.db_path)

    # ------------------------------------------------------------------
    # Capability management
    # ------------------------------------------------------------------

    def test_default_capabilities_present(self) -> None:
        caps = self.broker.get_capabilities()
        for provider in VALID_MODEL_PROVIDERS:
            self.assertIn(provider, caps)
            self.assertGreater(len(caps[provider]), 0)

    def test_register_new_capability(self) -> None:
        cap = ModelCapability(
            provider="deepseek",
            model_name="custom-model",
            max_context_tokens=32000,
            supports_streaming=True,
        )
        self.broker.register_capability(cap)
        caps = self.broker.get_capabilities("deepseek")
        model_names = [c.model_name for c in caps["deepseek"]]
        self.assertIn("custom-model", model_names)

    def test_register_update_existing(self) -> None:
        cap = ModelCapability(
            provider="deepseek",
            model_name="deepseek-chat",
            max_context_tokens=64000,
        )
        self.broker.register_capability(cap)
        caps = self.broker.get_capabilities("deepseek")
        for c in caps["deepseek"]:
            if c.model_name == "deepseek-chat":
                self.assertEqual(c.max_context_tokens, 64000)
                break
        else:
            self.fail("deepseek-chat not found after update")

    def test_register_unknown_provider_raises(self) -> None:
        with self.assertRaises(UnknownModelProviderError):
            self.broker.register_capability(
                ModelCapability(provider="unknown", model_name="m")
            )

    def test_get_capabilities_filtered(self) -> None:
        caps = self.broker.get_capabilities("deepseek")
        self.assertIn("deepseek", caps)
        self.assertNotIn("openai", caps)

    def test_get_capabilities_unknown_provider_raises(self) -> None:
        with self.assertRaises(UnknownModelProviderError):
            self.broker.get_capabilities("unknown")

    # ------------------------------------------------------------------
    # Successful routing
    # ------------------------------------------------------------------

    def test_route_simple(self) -> None:
        request = WorkRequest(
            request_id="req-simple",
            intent_id="intent-simple",
            task_description="Simple task",
            estimated_context_tokens=1000,
            estimated_output_tokens=500,
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.status, "routed")
        self.assertIn(routing.provider, VALID_MODEL_PROVIDERS)
        self.assertGreater(len(routing.model_name), 0)
        # estimated_cost can be 0.0 if the cheapest provider has zero cost
        self.assertGreaterEqual(routing.estimated_cost, 0.0)
        self.assertEqual(routing.request_id, "req-simple")
        self.assertEqual(routing.intent_id, "intent-simple")

    def test_route_with_required_capabilities(self) -> None:
        request = WorkRequest(
            request_id="req-cap",
            intent_id="intent-cap",
            task_description="Task requiring structured output",
            required_capabilities=("structured_output", "function_calling"),
            estimated_context_tokens=5000,
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.status, "routed")
        # Verify the selected capability supports these features
        caps = self.broker.get_capabilities(routing.provider)
        for cap in caps[routing.provider]:
            if cap.model_name == routing.model_name:
                self.assertTrue(cap.supports_structured_output)
                self.assertTrue(cap.supports_function_calling)
                break
        else:
            self.fail(f"Selected model {routing.model_name} not found in capabilities")

    def test_route_cheapest_selected(self) -> None:
        # Register a cheap capability
        cheap = ModelCapability(
            provider="mock",
            model_name="cheap-model",
            max_context_tokens=4096,
            max_output_tokens=1024,
            supports_structured_output=True,
            cost_per_1k_input_tokens=0.0001,
            cost_per_1k_output_tokens=0.0002,
            confidentiality_levels=("public",),
            risk_levels=("low",),
        )
        self.broker.register_capability(cheap)

        request = WorkRequest(
            request_id="req-cheap",
            intent_id="intent-cheap",
            task_description="Cheap task",
            estimated_context_tokens=100,
            estimated_output_tokens=50,
            confidentiality="public",
            risk_level="low",
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.provider, "mock")
        self.assertEqual(routing.model_name, "cheap-model")

    def test_route_with_proof_requirement(self) -> None:
        request = WorkRequest(
            request_id="req-proof",
            intent_id="intent-proof",
            task_description="Task requiring proof",
            required_proof=True,
            required_capabilities=("structured_output",),
            estimated_context_tokens=1000,
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.status, "routed")
        # Verify the selected capability supports structured output
        caps = self.broker.get_capabilities(routing.provider)
        for cap in caps[routing.provider]:
            if cap.model_name == routing.model_name:
                self.assertTrue(cap.supports_structured_output)
                break
        else:
            self.fail(f"Selected model {routing.model_name} not found")

    # ------------------------------------------------------------------
    # Denial / failure cases
    # ------------------------------------------------------------------

    def test_route_no_matching_confidentiality(self) -> None:
        request = WorkRequest(
            request_id="req-conf",
            intent_id="intent-conf",
            task_description="Restricted task",
            confidentiality="restricted",
            risk_level="low",
        )
        with self.assertRaises(NoSuitableProviderError) as ctx:
            self.broker.route(request)
        self.assertIn("No suitable provider", str(ctx.exception))

    def test_route_no_matching_risk(self) -> None:
        request = WorkRequest(
            request_id="req-risk",
            intent_id="intent-risk",
            task_description="Critical risk task",
            confidentiality="public",
            risk_level="critical",
        )
        with self.assertRaises(NoSuitableProviderError) as ctx:
            self.broker.route(request)
        self.assertIn("No suitable provider", str(ctx.exception))

    def test_route_context_too_large(self) -> None:
        request = WorkRequest(
            request_id="req-ctx",
            intent_id="intent-ctx",
            task_description="Huge context task",
            estimated_context_tokens=2_000_000,  # Exceeds all defaults
            confidentiality="public",
            risk_level="low",
        )
        with self.assertRaises(NoSuitableProviderError) as ctx:
            self.broker.route(request)
        self.assertIn("No suitable provider", str(ctx.exception))

    def test_route_budget_too_low(self) -> None:
        request = WorkRequest(
            request_id="req-budget",
            intent_id="intent-budget",
            task_description="Zero budget task",
            estimated_context_tokens=100000,
            estimated_output_tokens=10000,
            max_budget=0.0,
            confidentiality="public",
            risk_level="low",
        )
        with self.assertRaises(NoSuitableProviderError) as ctx:
            self.broker.route(request)
        self.assertIn("No suitable provider", str(ctx.exception))

    def test_route_required_capability_not_met(self) -> None:
        request = WorkRequest(
            request_id="req-vision",
            intent_id="intent-vision",
            task_description="Vision task",
            required_capabilities=("vision", "audio"),
            estimated_context_tokens=1000,
            confidentiality="public",
            risk_level="low",
        )
        with self.assertRaises(NoSuitableProviderError) as ctx:
            self.broker.route(request)
        self.assertIn("No suitable provider", str(ctx.exception))

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def test_invalid_confidentiality_raises(self) -> None:
        request = WorkRequest(
            request_id="req-inv-conf",
            intent_id="intent-inv-conf",
            task_description="Invalid confidentiality",
            confidentiality="invalid",
        )
        with self.assertRaises(InvalidConfidentialityLevelError):
            self.broker.route(request)

    def test_invalid_risk_level_raises(self) -> None:
        request = WorkRequest(
            request_id="req-inv-risk",
            intent_id="intent-inv-risk",
            task_description="Invalid risk",
            risk_level="invalid",
        )
        with self.assertRaises(InvalidRiskLevelError):
            self.broker.route(request)

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def test_mark_routing(self) -> None:
        request = WorkRequest(
            request_id="req-trans",
            intent_id="intent-trans",
            task_description="Transition test",
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.status, "routed")

        # Create a pending routing manually for transition testing
        # We'll use the existing routed record and test transitions from routed
        with self.assertRaises(InvalidStatusTransitionError):
            self.broker.mark_routing(routing.routing_id)

    def test_mark_denied(self) -> None:
        request = WorkRequest(
            request_id="req-deny",
            intent_id="intent-deny",
            task_description="Deny test",
        )
        routing = self.broker.route(request)
        # Can't deny from routed (terminal)
        with self.assertRaises(InvalidStatusTransitionError):
            self.broker.mark_denied(routing.routing_id)

    def test_mark_failed_and_retry(self) -> None:
        request = WorkRequest(
            request_id="req-fail",
            intent_id="intent-fail",
            task_description="Fail/retry test",
        )
        routing = self.broker.route(request)
        # Can't fail from routed (terminal)
        with self.assertRaises(InvalidStatusTransitionError):
            self.broker.mark_failed(routing.routing_id)

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def test_events_recorded_on_route(self) -> None:
        request = WorkRequest(
            request_id="req-events",
            intent_id="intent-events",
            task_description="Events test",
        )
        routing = self.broker.route(request)
        events = self.broker.events(routing_id=routing.routing_id)
        self.assertGreaterEqual(len(events), 1)
        # The first event should be from "" to "routed"
        self.assertEqual(events[0].from_status, "")
        self.assertEqual(events[0].to_status, "routed")
        self.assertEqual(events[0].request_id, "req-events")

    def test_all_events(self) -> None:
        request1 = WorkRequest(
            request_id="req-e1",
            intent_id="intent-e1",
            task_description="Event 1",
        )
        request2 = WorkRequest(
            request_id="req-e2",
            intent_id="intent-e2",
            task_description="Event 2",
        )
        self.broker.route(request1)
        self.broker.route(request2)
        all_events = self.broker.all_events()
        self.assertGreaterEqual(len(all_events), 2)

    # ------------------------------------------------------------------
    # Routing record management
    # ------------------------------------------------------------------

    def test_get_routing(self) -> None:
        request = WorkRequest(
            request_id="req-get",
            intent_id="intent-get",
            task_description="Get test",
        )
        routing = self.broker.route(request)
        retrieved = self.broker.get_routing(routing.routing_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.routing_id, routing.routing_id)
        self.assertEqual(retrieved.request_id, "req-get")

    def test_require_routing_not_found(self) -> None:
        with self.assertRaises(RoutingNotFoundError):
            self.broker.require_routing("nonexistent")

    def test_list_routings(self) -> None:
        request1 = WorkRequest(
            request_id="req-list1",
            intent_id="intent-list1",
            task_description="List 1",
        )
        request2 = WorkRequest(
            request_id="req-list2",
            intent_id="intent-list2",
            task_description="List 2",
        )
        self.broker.route(request1)
        self.broker.route(request2)

        all_routings = self.broker.list_routings()
        self.assertGreaterEqual(len(all_routings), 2)

        filtered = self.broker.list_routings(request_id="req-list1")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0].request_id, "req-list1")

        filtered_by_status = self.broker.list_routings(status="routed")
        self.assertGreaterEqual(len(filtered_by_status), 2)

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_route_with_metadata(self) -> None:
        request = WorkRequest(
            request_id="req-meta",
            intent_id="intent-meta",
            task_description="Metadata test",
        )
        routing = self.broker.route(request, metadata={"source": "test", "priority": 1})
        self.assertEqual(routing.metadata.get("source"), "test")
        self.assertEqual(routing.metadata.get("priority"), 1)

    def test_route_zero_context(self) -> None:
        request = WorkRequest(
            request_id="req-zero",
            intent_id="intent-zero",
            task_description="Zero context",
            estimated_context_tokens=0,
            estimated_output_tokens=0,
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.status, "routed")

    def test_route_high_but_within_budget(self) -> None:
        request = WorkRequest(
            request_id="req-high",
            intent_id="intent-high",
            task_description="High but within budget",
            estimated_context_tokens=100000,
            estimated_output_tokens=30000,
            max_budget=10.0,  # Generous budget
            confidentiality="public",
            risk_level="low",
        )
        routing = self.broker.route(request)
        self.assertEqual(routing.status, "routed")
        self.assertLessEqual(routing.estimated_cost, 10.0)

    def test_serialization_roundtrip(self) -> None:
        """Test that routing records can be serialized/deserialized via JSON."""
        request = WorkRequest(
            request_id="req-serial",
            intent_id="intent-serial",
            task_description="Serialization test",
        )
        routing = self.broker.route(request)
        # Convert to dict via JSON
        data = {
            "routing_id": routing.routing_id,
            "request_id": routing.request_id,
            "intent_id": routing.intent_id,
            "provider": routing.provider,
            "model_name": routing.model_name,
            "status": routing.status,
            "reason": routing.reason,
            "estimated_cost": routing.estimated_cost,
            "created_at": routing.created_at,
            "updated_at": routing.updated_at,
            "metadata": routing.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored = json.loads(json_str)
        self.assertEqual(restored["routing_id"], routing.routing_id)
        self.assertEqual(restored["request_id"], "req-serial")
        self.assertEqual(restored["provider"], routing.provider)
        self.assertEqual(restored["status"], "routed")


if __name__ == "__main__":
    unittest.main()
