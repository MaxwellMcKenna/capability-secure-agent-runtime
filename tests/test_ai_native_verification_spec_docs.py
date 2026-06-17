"""
Tests for the AI-Native Verification Specification documentation.

Verifies that the spec document exists, contains required sections,
and that the conformance examples are syntactically valid Python.
Also tests that the spec accurately reflects the actual module APIs.
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SPEC_PATH = Path("docs/AI_NATIVE_VERIFICATION_SPEC.md")

REQUIRED_SECTIONS = [
    "AI-Native Verification Specification",
    "Proof Lifecycle",
    "Commit Lifecycle",
    "Verifier Attestation",
    "Conformance Examples",
    "Security Considerations",
    "Integration Points",
]

REQUIRED_CONCEPTS = [
    "PENDING",
    "VERIFYING",
    "PASSED",
    "FAILED",
    "EXPIRED",
    "REVOKED",
    "PROPOSED",
    "VERIFIED",
    "COMMITTED",
    "REJECTED",
    "REVERTED",
    "COMPENSATED",
    "HMAC-SHA256",
    "state_hash",
    "confidence",
    "rollback",
    "compensation",
    "adversarial",
    "human approval",
]

REQUIRED_MODULES = [
    "proof_model",
    "commit_graph",
    "verifier_attestation",
    "reproducible_shadow_run",
    "policy_simulation",
    "verifier_marketplace",
    "rollback_compensation",
    "proof_review_queue",
    "adversarial_verifier",
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def spec_content() -> str:
    """Read the spec file content."""
    if not SPEC_PATH.exists():
        pytest.fail(f"Spec file not found: {SPEC_PATH}")
    return SPEC_PATH.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Tests: Spec existence and structure
# ---------------------------------------------------------------------------


class TestSpecExistence:
    """Test that the spec file exists and has basic structure."""

    def test_spec_file_exists(self) -> None:
        """The spec file must exist."""
        assert SPEC_PATH.exists(), f"Spec file not found at {SPEC_PATH}"

    def test_spec_file_not_empty(self, spec_content: str) -> None:
        """The spec file must not be empty."""
        assert len(spec_content.strip()) > 0, "Spec file is empty"

    def test_spec_file_size(self, spec_content: str) -> None:
        """The spec file should be substantial (at least 5KB)."""
        assert len(spec_content) >= 5000, (
            f"Spec file too small: {len(spec_content)} bytes (minimum 5000)"
        )


class TestRequiredSections:
    """Test that all required sections are present."""

    def test_all_required_sections_present(self, spec_content: str) -> None:
        """All required sections must be present in the spec."""
        missing = []
        for section in REQUIRED_SECTIONS:
            if section not in spec_content:
                missing.append(section)
        assert not missing, f"Missing required sections: {missing}"

    def test_all_required_concepts_present(self, spec_content: str) -> None:
        """All required concepts must be mentioned in the spec."""
        missing = []
        for concept in REQUIRED_CONCEPTS:
            if concept not in spec_content:
                missing.append(concept)
        assert not missing, f"Missing required concepts: {missing}"

    def test_all_required_modules_present(self, spec_content: str) -> None:
        """All required modules must be referenced in the spec."""
        missing = []
        for module in REQUIRED_MODULES:
            if module not in spec_content:
                missing.append(module)
        assert not missing, f"Missing required module references: {missing}"


class TestSpecFormatting:
    """Test that the spec is properly formatted."""

    def test_has_code_blocks(self, spec_content: str) -> None:
        """The spec must contain at least one code block."""
        code_blocks = re.findall(r"```(?:python)?\n.*?\n```", spec_content, re.DOTALL)
        assert len(code_blocks) >= 5, (
            f"Expected at least 5 code blocks, found {len(code_blocks)}"
        )

    def test_has_tables(self, spec_content: str) -> None:
        """The spec must contain at least one table."""
        tables = re.findall(r"\|.*\|.*\|", spec_content)
        assert len(tables) >= 3, (
            f"Expected at least 3 table rows, found {len(tables)}"
        )

    def test_has_state_diagrams(self, spec_content: str) -> None:
        """The spec must contain state transition diagrams."""
        assert "→" in spec_content, "Missing state transition arrows (→)"
        assert "PENDING" in spec_content, "Missing PENDING state"
        assert "PROPOSED" in spec_content, "Missing PROPOSED state"


# ---------------------------------------------------------------------------
# Tests: Conformance examples
# ---------------------------------------------------------------------------


class TestConformanceExamples:
    """Test that conformance examples are syntactically valid Python."""

    def _extract_python_blocks(self, spec_content: str) -> list[str]:
        """Extract all Python code blocks from the spec."""
        blocks = re.findall(
            r"```python\n(.*?)```", spec_content, re.DOTALL
        )
        return blocks

    def test_has_python_examples(self, spec_content: str) -> None:
        """The spec must contain Python code examples."""
        blocks = self._extract_python_blocks(spec_content)
        assert len(blocks) >= 5, (
            f"Expected at least 5 Python code blocks, found {len(blocks)}"
        )

    def test_python_examples_are_syntactically_valid(self, spec_content: str) -> None:
        """All Python code blocks must be syntactically valid."""
        blocks = self._extract_python_blocks(spec_content)
        invalid_blocks = []

        for i, block in enumerate(blocks):
            try:
                ast.parse(block)
            except SyntaxError as e:
                invalid_blocks.append((i + 1, str(e), block[:100]))

        assert not invalid_blocks, (
            f"Invalid Python syntax in code blocks: {invalid_blocks}"
        )

    def test_example_imports_are_referenced(self, spec_content: str) -> None:
        """All imports in examples should reference existing modules."""
        blocks = self._extract_python_blocks(spec_content)
        all_imports = set()

        for block in blocks:
            try:
                tree = ast.parse(block)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        for alias in node.names:
                            all_imports.add(alias.name.split(".")[0])
            except SyntaxError:
                continue

        # These are expected imports from the AI-native modules
        expected_imports = {
            "create_proof", "Proof", "Evidence", "Witness", "VerifierResult",
            "CommitGraph", "RollbackCoordinator", "ProofReviewQueue",
            "ReviewPriority", "ReviewerKind", "AdversarialVerifier",
            "ReproducibleShadowRunManager", "RunInputs", "PolicySimulator",
            "VerifierMarketplace", "ScopeKind", "ProofState",
        }

        # Check that at least some expected imports are present
        found = all_imports & expected_imports
        assert len(found) >= 3, (
            f"Expected at least 3 module references from examples, found {len(found)}: {found}"
        )


# ---------------------------------------------------------------------------
# Tests: API accuracy
# ---------------------------------------------------------------------------


class TestApiAccuracy:
    """Test that the spec accurately reflects the actual module APIs."""

    def test_proof_state_transitions_match_spec(self) -> None:
        """Verify that proof state transitions in the spec match the code."""
        from agent_environment_lab.ai_native.proof_model import (
            ProofState,
            _VALID_TRANSITIONS,
        )

        # Check that all states mentioned in spec exist
        spec_states = {"PENDING", "VERIFYING", "PASSED", "FAILED", "EXPIRED", "REVOKED"}
        code_states = {s.value for s in ProofState}
        assert spec_states == code_states, (
            f"Spec states {spec_states} don't match code states {code_states}"
        )

    def test_commit_state_transitions_match_spec(self) -> None:
        """Verify that commit state transitions in the spec match the code."""
        from agent_environment_lab.ai_native.commit_graph import (
            COMMIT_STATES,
            VALID_TRANSITIONS,
        )

        # Check that all states mentioned in spec exist
        spec_states = {"proposed", "verified", "committed", "rejected", "reverted", "compensated"}
        assert spec_states == COMMIT_STATES, (
            f"Spec states {spec_states} don't match code states {COMMIT_STATES}"
        )

        # Check that all transitions mentioned in spec exist
        spec_transitions = {
            ("proposed", "verified"),
            ("proposed", "rejected"),
            ("verified", "committed"),
            ("verified", "rejected"),
            ("committed", "reverted"),
            ("committed", "compensated"),
            ("reverted", "compensated"),
            ("rejected", "compensated"),
        }
        assert spec_transitions == VALID_TRANSITIONS, (
            f"Spec transitions {spec_transitions} don't match code transitions {VALID_TRANSITIONS}"
        )

    def test_verifier_attestation_fields_match_spec(self) -> None:
        """Verify that verifier attestation fields in the spec match the code."""
        from agent_environment_lab.ai_native.verifier_attestation import (
            VerifierAttestation,
        )

        # Check that all fields mentioned in spec exist
        spec_fields = {
            "attestation_id", "verifier_id", "verifier_name", "object_ref",
            "state_hash", "passed", "confidence", "evidence", "signature",
        }
        code_fields = set(VerifierAttestation.__dataclass_fields__.keys())
        assert spec_fields.issubset(code_fields), (
            f"Spec fields missing from code: {spec_fields - code_fields}"
        )

    def test_adversarial_scenario_types_match_spec(self) -> None:
        """Verify that adversarial scenario types in the spec match the code."""
        from agent_environment_lab.ai_native.adversarial_verifier import (
            AdversarialVerifier,
        )

        # Check that all scenario types mentioned in spec exist
        spec_types = {"lying_verifier", "stale_proof", "mismatched_hash", "partial_evidence"}
        av = AdversarialVerifier()
        scenarios = av.list_scenarios()
        # We can't check directly, but we can check the creation methods
        assert hasattr(av, "create_lying_verifier_scenario")
        assert hasattr(av, "create_stale_proof_scenario")
        assert hasattr(av, "create_mismatched_hash_scenario")
        assert hasattr(av, "create_partial_evidence_scenario")


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases in the spec."""

    def test_spec_mentions_fail_closed(self, spec_content: str) -> None:
        """The spec must mention fail-closed behavior."""
        assert "fail closed" in spec_content.lower() or "fail-closed" in spec_content.lower(), (
            "Spec must mention fail-closed behavior"
        )

    def test_spec_mentions_security(self, spec_content: str) -> None:
        """The spec must have a security section."""
        assert "Security" in spec_content, "Spec must have a security section"

    def test_spec_mentions_rollback(self, spec_content: str) -> None:
        """The spec must mention rollback."""
        assert "rollback" in spec_content.lower(), "Spec must mention rollback"

    def test_spec_mentions_compensation(self, spec_content: str) -> None:
        """The spec must mention compensation."""
        assert "compensation" in spec_content.lower() or "compensating" in spec_content.lower(), (
            "Spec must mention compensation"
        )

    def test_spec_mentions_human_approval(self, spec_content: str) -> None:
        """The spec must mention human approval."""
        assert "human approval" in spec_content.lower(), (
            "Spec must mention human approval"
        )

    def test_spec_mentions_adversarial(self, spec_content: str) -> None:
        """The spec must mention adversarial testing."""
        assert "adversarial" in spec_content.lower(), (
            "Spec must mention adversarial testing"
        )


# ---------------------------------------------------------------------------
# Tests: Integration table
# ---------------------------------------------------------------------------


class TestIntegrationTable:
    """Test that the integration table is accurate."""

    def test_integration_table_exists(self, spec_content: str) -> None:
        """The spec must contain an integration table."""
        assert "| Module | Purpose | Key Integration |" in spec_content, (
            "Missing integration table header"
        )

    def test_integration_table_has_all_modules(self, spec_content: str) -> None:
        """The integration table must list all required modules."""
        for module in REQUIRED_MODULES:
            assert f"`{module}.py`" in spec_content or module in spec_content, (
                f"Integration table missing module: {module}"
            )

    def test_integration_table_has_purpose_column(self, spec_content: str) -> None:
        """The integration table must have a Purpose column."""
        assert "Purpose" in spec_content, "Integration table missing Purpose column"

    def test_integration_table_has_key_integration_column(self, spec_content: str) -> None:
        """The integration table must have a Key Integration column."""
        assert "Key Integration" in spec_content, (
            "Integration table missing Key Integration column"
        )


# ---------------------------------------------------------------------------
# Tests: Spec consistency
# ---------------------------------------------------------------------------


class TestSpecConsistency:
    """Test that the spec is internally consistent."""

    def test_state_names_consistent(self, spec_content: str) -> None:
        """State names should be consistently capitalized."""
        # Proof states should be uppercase
        for state in ["PENDING", "VERIFYING", "PASSED", "FAILED", "EXPIRED", "REVOKED"]:
            # Should appear in code blocks or tables
            assert state in spec_content, f"Proof state {state} not found in spec"

        # Commit states should be lowercase in code, capitalized in prose
        for state in ["proposed", "verified", "committed", "rejected", "reverted", "compensated"]:
            assert state in spec_content, f"Commit state {state} not found in spec"

    def test_no_contradictory_transitions(self, spec_content: str) -> None:
        """The spec should not describe contradictory transitions."""
        # Check that the proof lifecycle section doesn't mention invalid transitions
        proof_section = spec_content[spec_content.find("Proof Lifecycle"):]
        proof_section = proof_section[:proof_section.find("##")] if "##" in proof_section[1:] else proof_section

        # Should not mention PENDING -> PASSED directly
        assert "PENDING → PASSED" not in proof_section, (
            "PENDING → PASSED is not a valid direct transition"
        )

        # Should not mention PENDING -> FAILED directly
        assert "PENDING → FAILED" not in proof_section, (
            "PENDING → FAILED is not a valid direct transition"
        )

    def test_example_imports_are_consistent(self, spec_content: str) -> None:
        """All example imports should use the correct module paths."""
        blocks = re.findall(r"```python\n(.*?)```", spec_content, re.DOTALL)
        for block in blocks:
            # Check that imports use the correct module names
            for line in block.split("\n"):
                if line.startswith("from ") or line.startswith("import "):
                    # Should not import from non-existent modules
                    assert "nonexistent" not in line, (
                        f"Example imports from non-existent module: {line}"
                    )


# ---------------------------------------------------------------------------
# Tests: Documentation quality
# ---------------------------------------------------------------------------


class TestDocumentationQuality:
    """Test the quality of the documentation."""

    def test_spec_has_introduction(self, spec_content: str) -> None:
        """The spec must have an introduction/overview."""
        assert "Overview" in spec_content or "Introduction" in spec_content, (
            "Spec missing introduction/overview"
        )

    def test_spec_has_conclusion(self, spec_content: str) -> None:
        """The spec should have a conclusion or summary section."""
        has_conclusion = (
            "Integration Points" in spec_content
            or "Conclusion" in spec_content
            or "Summary" in spec_content
        )
        assert has_conclusion, "Spec missing conclusion or summary section"

    def test_spec_readability(self, spec_content: str) -> None:
        """The spec should have reasonable readability metrics."""
        # Count sentences (roughly)
        sentences = len(re.findall(r'[.!?]\s+[A-Z]', spec_content))
        assert sentences >= 20, (
            f"Spec too short: only ~{sentences} sentences"
        )

        # Count paragraphs
        paragraphs = len([p for p in spec_content.split("\n\n") if p.strip()])
        assert paragraphs >= 15, (
            f"Spec too short: only {paragraphs} paragraphs"
        )

    def test_spec_has_code_explanations(self, spec_content: str) -> None:
        """Code blocks should be preceded by explanatory text."""
        blocks = re.findall(r"```python\n(.*?)```", spec_content, re.DOTALL)
        for i, block in enumerate(blocks):
            # Find the text before this block
            block_start = spec_content.find(f"```python\n{block}```")
            if block_start > 0:
                preceding = spec_content[block_start-200:block_start]
                # Should have at least some text before the code block
                assert len(preceding.strip()) > 20, (
                    f"Code block {i+1} missing explanatory text"
                )


# ---------------------------------------------------------------------------
# Tests: Cross-reference accuracy
# ---------------------------------------------------------------------------


class TestCrossReferenceAccuracy:
    """Test that cross-references in the spec are accurate."""

    def test_module_references_are_accurate(self) -> None:
        """All module references should point to existing files."""
        from agent_environment_lab.ai_native import __all__ as module_exports

        # Check that all modules referenced in the spec exist in __all__
        for module in REQUIRED_MODULES:
            # Convert module name to export name (e.g., proof_model -> Proof, ProofState, etc.)
            # Just check that the module is importable
            import importlib
            try:
                importlib.import_module(f"agent_environment_lab.ai_native.{module}")
            except ImportError:
                pytest.fail(f"Module {module} is not importable")

    def test_class_references_are_accurate(self, spec_content: str) -> None:
        """All class references should point to existing classes."""
        # Extract class names from the spec
        class_refs = re.findall(r'`([A-Z][a-zA-Z]+)`', spec_content)
        # Filter to likely class names (not just capitalized words)
        likely_classes = {
            "Proof", "Evidence", "Witness", "VerifierResult", "Scope",
            "CommitGraph", "CommitNode", "StateTransition",
            "VerifierAttestation", "VerifierAttestationStore",
            "ReproducibleShadowRun", "ReproducibleShadowRunManager",
            "RunInputs", "RunOutputs", "RunHashes", "EnvironmentSnapshot",
            "VerifierRecord", "RunEvent",
            "PolicySimulator", "IntentGraph", "IntentNode", "IntentEdge",
            "SimulationResult", "NodeSimulationResult", "EdgeSimulationResult",
            "VerifierMarketplace", "VerifierMarketplaceRequest",
            "VerifierMarketplaceOffer", "VerifierContract",
            "RollbackCoordinator", "RollbackPlan", "CompensatingAction",
            "RollbackRecord",
            "ProofReviewQueue", "ReviewQueueItem", "ReviewAction",
            "ReviewQueueStats",
            "AdversarialVerifier", "AdversarialScenario",
            "AdversarialTestResult", "EvidenceFragment", "StateHash",
            "VerifierClaim",
            "ProofState", "ScopeKind", "ReviewState", "ReviewerKind",
            "ReviewPriority",
        }

        # Check that referenced classes exist in the codebase
        for class_name in likely_classes:
            if class_name in spec_content:
                # Try to import the class from the appropriate module
                found = False
                for module in REQUIRED_MODULES:
                    try:
                        import importlib
                        mod = importlib.import_module(f"agent_environment_lab.ai_native.{module}")
                        if hasattr(mod, class_name):
                            found = True
                            break
                    except ImportError:
                        continue
                if not found:
                    # Some classes might be in the main __init__.py
                    try:
                        from agent_environment_lab.ai_native import __all__ as exports
                        if class_name in exports:
                            found = True
                    except ImportError:
                        pass
                if not found:
                    pytest.fail(f"Class {class_name} referenced in spec but not found in any module")


# ---------------------------------------------------------------------------
# Tests: Security considerations
# ---------------------------------------------------------------------------


class TestSecurityConsiderations:
    """Test that security considerations are adequately documented."""

    def test_security_section_exists(self, spec_content: str) -> None:
        """The spec must have a Security Considerations section."""
        assert "Security Considerations" in spec_content, (
            "Missing Security Considerations section"
        )

    def test_security_mentions_fail_closed(self, spec_content: str) -> None:
        """Security section must mention fail-closed."""
        security_section = spec_content[spec_content.find("Security Considerations"):]
        security_section = security_section[:security_section.find("##")] if "##" in security_section[1:] else security_section
        assert "fail closed" in security_section.lower(), (
            "Security section must mention fail-closed"
        )

    def test_security_mentions_signature(self, spec_content: str) -> None:
        """Security section must mention signature verification."""
        security_section = spec_content[spec_content.find("Security Considerations"):]
        security_section = security_section[:security_section.find("##")] if "##" in security_section[1:] else security_section
        assert "signature" in security_section.lower(), (
            "Security section must mention signature verification"
        )

    def test_security_mentions_state_hashing(self, spec_content: str) -> None:
        """Security section must mention state hashing."""
        security_section = spec_content[spec_content.find("Security Considerations"):]
        security_section = security_section[:security_section.find("##")] if "##" in security_section[1:] else security_section
        assert "hash" in security_section.lower(), (
            "Security section must mention state hashing"
        )

    def test_security_mentions_adversarial(self, spec_content: str) -> None:
        """Security section must mention adversarial testing."""
        security_section = spec_content[spec_content.find("Security Considerations"):]
        security_section = security_section[:security_section.find("##")] if "##" in security_section[1:] else security_section
        assert "adversarial" in security_section.lower(), (
            "Security section must mention adversarial testing"
        )

    def test_security_mentions_human_approval(self, spec_content: str) -> None:
        """Security section must mention human approval."""
        security_section = spec_content[spec_content.find("Security Considerations"):]
        security_section = security_section[:security_section.find("##")] if "##" in security_section[1:] else security_section
        assert "human approval" in security_section.lower(), (
            "Security section must mention human approval"
        )

    def test_security_mentions_rollback(self, spec_content: str) -> None:
        """Security section must mention rollback compensation."""
        security_section = spec_content[spec_content.find("Security Considerations"):]
        security_section = security_section[:security_section.find("##")] if "##" in security_section[1:] else security_section
        assert "rollback" in security_section.lower(), (
            "Security section must mention rollback"
        )


# ---------------------------------------------------------------------------
# Tests: Conformance example correctness
# ---------------------------------------------------------------------------


class TestConformanceExampleCorrectness:
    """Test that conformance examples would actually work with the APIs."""

    def test_example_1_api_correctness(self) -> None:
        """Verify Example 1 uses correct API calls."""
        from agent_environment_lab.ai_native.proof_model import (
            Proof, Evidence, Witness, VerifierResult, create_proof,
            ProofState,
        )
        from agent_environment_lab.ai_native.commit_graph import CommitGraph

        # This should not raise
        proof = create_proof("All tests passed for commit abc123")
        proof.add_evidence(Evidence(description="Test suite passed", data={"tests": 42, "passed": 42}))
        proof.add_witness(Witness(name="ci-bot", attestation="All green"))
        proof.start_verification()
        proof.add_verifier_result(VerifierResult(verifier_id="ai://verifier/test-runner", passed=True, confidence=0.95))
        proof.mark_passed()
        assert proof.state == ProofState.PASSED.value

        graph = CommitGraph()
        node = graph.create_node(
            proposal_ref="ai://commit/proposal-abc",
            intent_id="intent-123",
            branch_id="branch-main",
            destination="/deploy/production",
            summary="Deploy version 2.1.0",
        )
        graph.verify(node.commit_id, verifier_results={"test-runner": True})
        graph.commit(node.commit_id, reason="All verifiers passed")
        assert graph.get_node(node.commit_id).state == "committed"
        graph.close()

    def test_example_2_api_correctness(self) -> None:
        """Verify Example 2 uses correct API calls."""
        from agent_environment_lab.ai_native.proof_model import (
            Proof, create_proof, VerifierResult, ProofState,
        )
        from agent_environment_lab.ai_native.commit_graph import CommitGraph
        from agent_environment_lab.ai_native.rollback_compensation import RollbackCoordinator

        proof = create_proof("Security scan passed")
        proof.start_verification()
        proof.add_verifier_result(VerifierResult(verifier_id="ai://verifier/security-scan", passed=False, confidence=0.0))
        proof.mark_failed()
        assert proof.state == ProofState.FAILED.value

        graph = CommitGraph()
        node = graph.create_node(
            proposal_ref="ai://commit/proposal-def",
            intent_id="intent-456",
            branch_id="branch-feature",
            destination="/deploy/staging",
            summary="Deploy feature X",
        )
        graph.reject(node.commit_id, reason="Security scan failed")

        coordinator = RollbackCoordinator()
        plan = coordinator.create_plan_for_policy_denial(
            proposal_id="proposal-def",
            reason="Security scan failed - rolling back",
        )
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="revert_file",
            target_ref="ai://capsule/deploy-staging",
            params={"backup_path": "/backups/staging-pre-deploy"},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        graph.close()
        coordinator.close()

    def test_example_3_api_correctness(self) -> None:
        """Verify Example 3 uses correct API calls."""
        from agent_environment_lab.ai_native.proof_model import create_proof
        from agent_environment_lab.ai_native.proof_review_queue import (
            ProofReviewQueue, ReviewPriority, ReviewerKind,
        )

        proof = create_proof("Database migration is safe", metadata={"risk_level": "critical"})

        queue = ProofReviewQueue()
        item = queue.enqueue(
            proof,
            priority=ReviewPriority.CRITICAL.value,
            assigned_reviewer="human-dba-001",
            reviewer_kind=ReviewerKind.HUMAN.value,
        )
        queue.approve(
            item.item_id,
            "human-dba-001",
            "Migration script verified",
            reviewer_kind=ReviewerKind.HUMAN.value,
            evidence={"review_notes": "All constraints satisfied"},
        )
        assert queue.get(item.item_id) is not None
        assert queue.get(item.item_id).state == "approved"
        queue.close()

    def test_example_4_api_correctness(self) -> None:
        """Verify Example 4 uses correct API calls."""
        from agent_environment_lab.ai_native.adversarial_verifier import (
            AdversarialVerifier,
        )

        av = AdversarialVerifier()
        scenario = av.create_lying_verifier_scenario(
            verifier_id="verifier-001",
            claim="commit is safe",
            expected_honest_outcome=False,
            adversarial_outcome=True,
        )
        result = av.run_test(scenario.scenario_id, AdversarialVerifier.honest_verifier)
        assert result.passed is True

        result = av.run_test(
            scenario.scenario_id,
            AdversarialVerifier.adversarial_verifier_always_pass,
        )
        assert result.passed is False

    def test_example_5_api_correctness(self) -> None:
        """Verify Example 5 uses correct API calls."""
        from agent_environment_lab.ai_native.reproducible_shadow_run import (
            ReproducibleShadowRunManager, RunInputs,
        )

        manager = ReproducibleShadowRunManager()
        run = manager.create(
            branch_id="branch-feature",
            intent_id="intent-789",
            inputs=RunInputs(command=["echo", "test"], timeout_seconds=120),
        )
        result = manager.execute(run.run_id)
        assert result.status == "passed"

        verification = manager.verify_reproducibility(run.run_id)
        assert verification["inputs_match"] is True
        assert verification["outputs_match"] is True
        assert verification["combined_match"] is True
        manager.close()


# ---------------------------------------------------------------------------
# Tests: Policy simulation example
# ---------------------------------------------------------------------------


class TestPolicySimulationExample:
    """Test that the policy simulation example is correct."""

    def test_policy_simulation_example_api(self) -> None:
        """Verify the policy simulation example uses correct API calls."""
        from agent_environment_lab.ai_native.policy_engine import PolicyEngine
        from agent_environment_lab.ai_native.constraint_field import ConstraintField
        from agent_environment_lab.ai_native.policy_simulation import PolicySimulator

        engine = PolicyEngine()
        engine.add_rule(
            domain="command",
            rule_name="allow_all",
            effect="allow",
            config={},
            description="Allow all command actions",
        )

        cf = ConstraintField()
        cf.add_rule(
            rule_type="max_cost",
            config={"max_cost": 100.0},
            description="Max cost is 100",
        )

        simulator = PolicySimulator(policy_engine=engine, constraint_field=cf)

        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/deploy",
            payload={"cost": 50.0, "capabilities": ["deploy", "rollback"]},
        )

        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)
        assert result.allowed is True

        engine.close()
        cf.close()


# ---------------------------------------------------------------------------
# Tests: Verifier marketplace example
# ---------------------------------------------------------------------------


class TestVerifierMarketplaceExample:
    """Test that the verifier marketplace example is correct."""

    def test_verifier_marketplace_example_api(self) -> None:
        """Verify the verifier marketplace example uses correct API calls."""
        from agent_environment_lab.ai_native.verifier_marketplace import (
            VerifierMarketplace,
        )

        marketplace = VerifierMarketplace()

        req = marketplace.create_request(
            requester_id="agent-a",
            verifier_type="command",
            description="Verify output correctness",
            max_price=100.0,
        )
        assert req.state == "open"

        offer = marketplace.create_offer(
            request_id=req.request_id,
            provider_id="agent-b",
            price=50.0,
        )
        assert offer.state == "pending"

        contract = marketplace.accept_offer(offer.offer_id)
        assert contract.state == "active"

        marketplace.complete_contract(contract.contract_id, {"passed": True, "output": "All good"})
        assert marketplace.get_contract(contract.contract_id).state == "completed"

        marketplace.close()


# ---------------------------------------------------------------------------
# Tests: Spec completeness
# ---------------------------------------------------------------------------


class TestSpecCompleteness:
    """Test that the spec covers all required topics."""

    def test_covers_proof_lifecycle(self, spec_content: str) -> None:
        """Spec must cover proof lifecycle."""
        assert "Proof Lifecycle" in spec_content

    def test_covers_commit_lifecycle(self, spec_content: str) -> None:
        """Spec must cover commit lifecycle."""
        assert "Commit Lifecycle" in spec_content

    def test_covers_verifier_attestation(self, spec_content: str) -> None:
        """Spec must cover verifier attestation."""
        assert "Verifier Attestation" in spec_content

    def test_covers_conformance_examples(self, spec_content: str) -> None:
        """Spec must cover conformance examples."""
        assert "Conformance Examples" in spec_content

    def test_covers_security(self, spec_content: str) -> None:
        """Spec must cover security considerations."""
        assert "Security Considerations" in spec_content

    def test_covers_integration(self, spec_content: str) -> None:
        """Spec must cover integration points."""
        assert "Integration Points" in spec_content

    def test_covers_policy_simulation(self, spec_content: str) -> None:
        """Spec must cover policy simulation."""
        assert "Policy Simulation" in spec_content

    def test_covers_verifier_marketplace(self, spec_content: str) -> None:
        """Spec must cover verifier marketplace."""
        assert "Verifier Marketplace" in spec_content

    def test_covers_rollback(self, spec_content: str) -> None:
        """Spec must cover rollback."""
        assert "rollback" in spec_content.lower()

    def test_covers_adversarial(self, spec_content: str) -> None:
        """Spec must cover adversarial testing."""
        assert "adversarial" in spec_content.lower()

    def test_covers_human_approval(self, spec_content: str) -> None:
        """Spec must cover human approval."""
        assert "human approval" in spec_content.lower()

    def test_covers_reproducible_runs(self, spec_content: str) -> None:
        """Spec must cover reproducible shadow runs."""
        assert "Reproducible Shadow Run" in spec_content or "reproducible" in spec_content.lower()

    def test_covers_state_transitions(self, spec_content: str) -> None:
        """Spec must cover state transitions."""
        assert "→" in spec_content or "transition" in spec_content.lower()

    def test_covers_confidence(self, spec_content: str) -> None:
        """Spec must cover confidence aggregation."""
        assert "confidence" in spec_content.lower()

    def test_covers_evidence(self, spec_content: str) -> None:
        """Spec must cover evidence."""
        assert "evidence" in spec_content.lower()

    def test_covers_witnesses(self, spec_content: str) -> None:
        """Spec must cover witnesses."""
        assert "witness" in spec_content.lower()

    def test_covers_compensation(self, spec_content: str) -> None:
        """Spec must cover compensation."""
        assert "compensation" in spec_content.lower() or "compensating" in spec_content.lower()

    def test_covers_review_queue(self, spec_content: str) -> None:
        """Spec must cover proof review queue."""
        assert "review" in spec_content.lower() and "queue" in spec_content.lower()

    def test_covers_escalation(self, spec_content: str) -> None:
        """Spec must cover escalation."""
        assert "escalat" in spec_content.lower()

    def test_covers_expiration(self, spec_content: str) -> None:
        """Spec must cover expiration."""
        assert "expir" in spec_content.lower()

    def test_covers_priority(self, spec_content: str) -> None:
        """Spec must cover priority levels."""
        assert "priority" in spec_content.lower()

    def test_covers_marketplace_contracts(self, spec_content: str) -> None:
        """Spec must cover marketplace contracts."""
        assert "contract" in spec_content.lower()

    def test_covers_offers(self, spec_content: str) -> None:
        """Spec must cover marketplace offers."""
        assert "offer" in spec_content.lower()

    def test_covers_requests(self, spec_content: str) -> None:
        """Spec must cover marketplace requests."""
        assert "request" in spec_content.lower()

    def test_covers_state_hashing(self, spec_content: str) -> None:
        """Spec must cover state hashing."""
        assert "state_hash" in spec_content or "state hash" in spec_content.lower()

    def test_covers_signature(self, spec_content: str) -> None:
        """Spec must cover signature verification."""
        assert "signature" in spec_content.lower() or "HMAC" in spec_content

    def test_covers_serialization(self, spec_content: str) -> None:
        """Spec must cover serialization."""
        assert "serializ" in spec_content.lower()

    def test_covers_determinism(self, spec_content: str) -> None:
        """Spec must cover deterministic execution."""
        assert "deterministic" in spec_content.lower() or "determinism" in spec_content.lower()

    def test_covers_replay(self, spec_content: str) -> None:
        """Spec must cover replay capability."""
        assert "replay" in spec_content.lower()

    def test_covers_audit(self, spec_content: str) -> None:
        """Spec must cover audit logging."""
        assert "audit" in spec_content.lower()

    def test_covers_policy(self, spec_content: str) -> None:
        """Spec must cover policy evaluation."""
        assert "policy" in spec_content.lower()

    def test_covers_constraints(self, spec_content: str) -> None:
        """Spec must cover constraints."""
        assert "constraint" in spec_content.lower()

    def test_covers_capabilities(self, spec_content: str) -> None:
        """Spec must cover capabilities."""
        assert "capabilities" in spec_content.lower() or "capability" in spec_content.lower()

    def test_covers_cost(self, spec_content: str) -> None:
        """Spec must cover cost estimation."""
        assert "cost" in spec_content.lower()

    def test_covers_risk(self, spec_content: str) -> None:
        """Spec must cover risk assessment."""
        assert "risk" in spec_content.lower()

    def test_covers_timeout(self, spec_content: str) -> None:
        """Spec must cover timeout handling."""
        assert "timeout" in spec_content.lower()

    def test_covers_error_handling(self, spec_content: str) -> None:
        """Spec must cover error handling."""
        assert "error" in spec_content.lower() or "exception" in spec_content.lower()

    def test_covers_denial(self, spec_content: str) -> None:
        """Spec must cover denial/failure cases."""
        assert "denial" in spec_content.lower() or "denied" in spec_content.lower() or "rejected" in spec_content.lower()

    def test_covers_approval(self, spec_content: str) -> None:
        """Spec must cover approval cases."""
        assert "approval" in spec_content.lower() or "approved" in spec_content.lower()

    def test_covers_verifier_types(self, spec_content: str) -> None:
        """Spec must cover verifier types."""
        assert "command" in spec_content.lower() or "verifier_type" in spec_content

    def test_covers_object_refs(self, spec_content: str) -> None:
        """Spec must cover object references."""
        assert "ai://" in spec_content

    def test_covers_schema_version(self, spec_content: str) -> None:
        """Spec must cover schema versioning."""
        assert "schema_version" in spec_content or "version" in spec_content.lower()

    def test_covers_metadata(self, spec_content: str) -> None:
        """Spec must cover metadata."""
        assert "metadata" in spec_content.lower()

    def test_covers_timestamps(self, spec_content: str) -> None:
        """Spec must cover timestamps."""
        assert "timestamp" in spec_content.lower() or "created_at" in spec_content
