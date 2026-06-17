"""
Tests for the workflow decomposition engine (DS-355).
"""

import json
import unittest
from agent_environment_lab.ai_native.workflow_decomposition_engine import (
    WorkflowStep,
    WorkflowDefinition,
    DecompositionContext,
    DecompositionResult,
    DecomposedIntent,
    DecomposedInstrument,
    ApprovalGate,
    ProofRequirement,
    StateUpdate,
    RollbackEntry,
    WorkflowDecompositionEngine,
    MissingCapabilityError,
    PolicyDeniedError,
    InvalidDefinitionError,
    result_allowed,
    result_approval_required,
    result_rollback_exists,
    find_intent_by_id,
    find_instrument_by_id,
)


def make_minimal_context() -> DecompositionContext:
    """Return a default context with no capabilities but allow-all policy."""
    return DecompositionContext()


class TestWorkflowDecompositionEngine(unittest.TestCase):
    """Test suite for WorkflowDecompositionEngine."""

    def setUp(self):
        self.engine = WorkflowDecompositionEngine()

    # ------------------------------------------------------------------
    # Success cases
    # ------------------------------------------------------------------

    def test_success_empty_workflow(self):
        """Decomposing an empty workflow should succeed with no entries."""
        wf = WorkflowDefinition(
            workflow_id="empty",
            name="Empty Workflow",
            steps=(),
        )
        result = self.engine.decompose(wf)
        self.assertTrue(result_allowed(result))
        self.assertEqual(result.state, "completed")
        self.assertEqual(result.workflow_id, "empty")
        self.assertEqual(len(result.intents), 0)
        self.assertEqual(len(result.instruments), 0)
        self.assertEqual(len(result.approval_gates), 0)
        self.assertEqual(len(result.proof_requirements), 0)
        self.assertEqual(len(result.state_updates), 0)
        self.assertEqual(len(result.rollback_plan), 0)
        self.assertIsNone(result.error)

    def test_success_simple_workflow(self):
        """A simple two-step workflow with no special requirements."""
        step1 = WorkflowStep(
            step_id="step1",
            description="Initialize system",
            action="init",
        )
        step2 = WorkflowStep(
            step_id="step2",
            description="Run computation",
            action="compute",
        )
        wf = WorkflowDefinition(
            workflow_id="wf1",
            name="Simple",
            steps=(step1, step2),
        )
        result = self.engine.decompose(wf)
        self.assertTrue(result_allowed(result))
        self.assertEqual(result.state, "completed")

        # Intents
        self.assertEqual(len(result.intents), 2)
        self.assertEqual(result.intents[0].intent_id, "step1")
        self.assertEqual(result.intents[0].goal, "Initialize system")
        self.assertEqual(result.intents[1].intent_id, "step2")
        self.assertEqual(result.intents[1].goal, "Run computation")

        # Instruments
        self.assertEqual(len(result.instruments), 2)
        self.assertEqual(result.instruments[0].instrument_id, "inst-step1")
        self.assertEqual(result.instruments[0].name, "init")
        self.assertEqual(result.instruments[1].instrument_id, "inst-step2")
        self.assertEqual(result.instruments[1].name, "compute")

        # No approvals, proofs, state updates, rollbacks by default
        self.assertEqual(len(result.approval_gates), 0)
        self.assertEqual(len(result.proof_requirements), 0)
        self.assertEqual(len(result.state_updates), 0)
        self.assertEqual(len(result.rollback_plan), 0)

    def test_success_with_approval_gate(self):
        """Steps requiring human approval produce an approval gate."""
        step = WorkflowStep(
            step_id="s1",
            description="Delete production data",
            action="delete",
            human_approval=True,
        )
        wf = WorkflowDefinition(
            workflow_id="wf-approve",
            name="With Approval",
            steps=(step,),
        )
        result = self.engine.decompose(wf)
        self.assertTrue(result_allowed(result))
        self.assertEqual(len(result.approval_gates), 1)
        gate = result.approval_gates[0]
        self.assertEqual(gate.gate_id, "approval-s1")
        self.assertTrue(gate.required)
        self.assertIn("Human approval", gate.description)
        # Should still have intent and instrument
        self.assertEqual(len(result.intents), 1)
        self.assertEqual(len(result.instruments), 1)

    def test_success_with_proof_requirements(self):
        """Side effects generate proof requirements."""
        step = WorkflowStep(
            step_id="s1",
            description="Send email",
            action="email",
            side_effects=("network_access", "smtp_connection"),
        )
        wf = WorkflowDefinition(
            workflow_id="wf-proofs",
            name="With Proofs",
            steps=(step,),
        )
        ctx = DecompositionContext(default_verifier="email-verifier")
        result = self.engine.decompose(wf, context=ctx)
        self.assertTrue(result_allowed(result))
        self.assertEqual(len(result.proof_requirements), 2)
        self.assertEqual(result.proof_requirements[0].claim, "Side-effect: network_access")
        self.assertEqual(result.proof_requirements[0].verifier, "email-verifier")
        self.assertEqual(result.proof_requirements[1].claim, "Side-effect: smtp_connection")

    def test_success_with_state_update(self):
        """Steps with metadata state_key produce a state update entry."""
        step = WorkflowStep(
            step_id="s1",
            description="Set config",
            action="config_set",
            metadata={"state_key": "config.x", "before": "old", "after": "new"},
        )
        wf = WorkflowDefinition(
            workflow_id="wf-state",
            name="Stateful",
            steps=(step,),
        )
        result = self.engine.decompose(wf)
        self.assertTrue(result_allowed(result))
        self.assertEqual(len(result.state_updates), 1)
        upd = result.state_updates[0]
        self.assertEqual(upd.key, "config.x")
        self.assertEqual(upd.before_value, "old")
        self.assertEqual(upd.after_value, "new")

    def test_success_with_rollback(self):
        """Steps with a rollback_action produce a rollback entry."""
        step = WorkflowStep(
            step_id="s1",
            description="Create resource",
            action="create",
            rollback_action="destroy",
        )
        wf = WorkflowDefinition(
            workflow_id="wf-rollback",
            name="With Rollback",
            steps=(step,),
        )
        result = self.engine.decompose(wf)
        self.assertTrue(result_allowed(result))
        self.assertEqual(len(result.rollback_plan), 1)
        rb = result.rollback_plan[0]
        self.assertEqual(rb.rollback_id, "rollback-s1")
        self.assertEqual(rb.target_step_id, "s1")
        self.assertEqual(rb.action, "destroy")

    def test_success_with_required_capabilities_present(self):
        """Capabilities that are present in context allow decomposition."""
        step = WorkflowStep(
            step_id="s1",
            description="Deploy",
            action="deploy",
            required_capabilities=("k8s_admin", "docker_build"),
        )
        wf = WorkflowDefinition(
            workflow_id="wf-cap",
            name="Capable",
            steps=(step,),
        )
        ctx = DecompositionContext(capabilities=frozenset({"k8s_admin", "docker_build"}))
        result = self.engine.decompose(wf, context=ctx)
        self.assertTrue(result_allowed(result))
        self.assertEqual(len(result.intents), 1)

    # ------------------------------------------------------------------
    # Denial / failure cases
    # ------------------------------------------------------------------

    def test_failure_missing_capability(self):
        """Missing required capability causes decomposition to fail."""
        step = WorkflowStep(
            step_id="s1",
            description="Delete everything",
            action="destroy",
            required_capabilities=("admin",),
        )
        wf = WorkflowDefinition(
            workflow_id="wf-badcap",
            name="Needs Admin",
            steps=(step,),
        )
        ctx = DecompositionContext(capabilities=frozenset({"readonly"}))
        result = self.engine.decompose(wf, context=ctx)
        self.assertFalse(result_allowed(result))
        self.assertEqual(result.state, "failed")
        self.assertIsNotNone(result.error)
        self.assertIn("admin", result.error)
        self.assertIn("not present", result.error)

    def test_failure_policy_denied(self):
        """Policy denying an action prevents decomposition."""
        step = WorkflowStep(
            step_id="s1",
            description="Shutdown server",
            action="shutdown",
        )
        wf = WorkflowDefinition(
            workflow_id="wf-deny",
            name="Denied Action",
            steps=(step,),
        )
        ctx = DecompositionContext(
            policy_decisions={"shutdown": False},
        )
        result = self.engine.decompose(wf, context=ctx)
        self.assertFalse(result_allowed(result))
        self.assertEqual(result.state, "failed")
        self.assertIn("denied by policy", result.error)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_serialization_roundtrip(self):
        """DecompositionResult can be serialized to dict and back."""
        result = DecompositionResult(
            workflow_id="wf1",
            intents=[DecomposedIntent(intent_id="i1", goal="Test", owner="me")],
            instruments=[DecomposedInstrument(instrument_id="inst-i1", name="run")],
            approval_gates=[ApprovalGate(gate_id="g1", description="Human needed")],
            proof_requirements=[ProofRequirement(proof_id="p1", claim="doX", verifier="v1")],
            state_updates=[StateUpdate(capsule_id="c1", key="k", before_value=1, after_value=2)],
            rollback_plan=[RollbackEntry(rollback_id="rb1", target_step_id="s1", action="undo")],
            state="completed",
            error=None,
        )
        d = result.to_dict()
        new_result = DecompositionResult.from_dict(d)
        # Compare fields
        self.assertEqual(result.workflow_id, new_result.workflow_id)
        self.assertEqual(result.state, new_result.state)
        self.assertEqual(result.error, new_result.error)
        self.assertEqual(len(result.intents), len(new_result.intents))
        self.assertEqual(result.intents[0].intent_id, new_result.intents[0].intent_id)
        self.assertEqual(len(result.instruments), len(new_result.instruments))
        self.assertEqual(len(result.approval_gates), len(new_result.approval_gates))
        self.assertEqual(len(result.proof_requirements), len(new_result.proof_requirements))
        self.assertEqual(len(result.state_updates), len(new_result.state_updates))
        self.assertEqual(len(result.rollback_plan), len(new_result.rollback_plan))

    def test_json_serialization(self):
        """DecompositionResult can be serialized to JSON and back."""
        result = DecompositionResult(
            workflow_id="wf-j",
            intents=[DecomposedIntent(intent_id="j1", goal="JsonGoal", owner="any")],
            state="completed",
        )
        json_str = result.to_json()
        loaded = DecompositionResult.from_json(json_str)
        self.assertEqual(result.workflow_id, loaded.workflow_id)
        self.assertEqual(result.state, loaded.state)
        self.assertEqual(len(result.intents), len(loaded.intents))
        self.assertEqual(result.intents[0].goal, loaded.intents[0].goal)

    # ------------------------------------------------------------------
    # Edge case
    # ------------------------------------------------------------------

    def test_edge_case_step_with_empty_id(self):
        """A step with an empty step_id should still decompose but may be unusual."""
        step = WorkflowStep(
            step_id="",
            description="edge",
            action="nothing",
        )
        wf = WorkflowDefinition(
            workflow_id="wf-empty-id",
            name="Empty Step ID",
            steps=(step,),
        )
        result = self.engine.decompose(wf)
        # The engine does not enforce step_id non-empty; it will just create intent with "".
        # This is acceptable as the engine doesn't validate business rules.
        self.assertTrue(result_allowed(result))
        self.assertEqual(result.intents[0].intent_id, "")

    def test_edge_case_workflow_with_cycles(self):
        """Workflows with dependency cycles are currently processed linearly and succeed."""
        # Since we treat steps sequentially, no cycle detection; this test confirms it doesn't crash.
        step1 = WorkflowStep(
            step_id="a",
            description="A",
            action="a",
            metadata={"depends": "b"},
        )
        step2 = WorkflowStep(
            step_id="b",
            description="B",
            action="b",
            metadata={"depends": "a"},
        )
        wf = WorkflowDefinition(
            workflow_id="cycle",
            name="Cycle",
            steps=(step1, step2),
        )
        result = self.engine.decompose(wf)
        self.assertTrue(result_allowed(result))
        # No error expected; engine processes steps linearly.
        self.assertEqual(len(result.intents), 2)

    # ------------------------------------------------------------------
    # Convenience functions
    # ------------------------------------------------------------------

    def test_convenience_functions(self):
        result = DecompositionResult(
            workflow_id="wf",
            approval_gates=[ApprovalGate(gate_id="g", description="Need approval")],
            rollback_plan=[RollbackEntry(rollback_id="r", target_step_id="1", action="revert")],
            state="completed",
        )
        self.assertTrue(result_allowed(result))
        self.assertTrue(result_approval_required(result))
        self.assertTrue(result_rollback_exists(result))
        # Try finding non-existent
        self.assertIsNone(find_intent_by_id(result, "none"))
        self.assertIsNone(find_instrument_by_id(result, "none"))

    def test_convenience_functions_no_requirements(self):
        result = DecompositionResult(
            workflow_id="wf",
            approval_gates=[],
            rollback_plan=[],
            state="completed",
        )
        self.assertTrue(result_allowed(result))
        self.assertFalse(result_approval_required(result))
        self.assertFalse(result_rollback_exists(result))


if __name__ == "__main__":
    unittest.main()
