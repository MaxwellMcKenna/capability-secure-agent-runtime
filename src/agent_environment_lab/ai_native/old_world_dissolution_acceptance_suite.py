"""
Old-World Dissolution Acceptance Suite (DS-359).

Runs an end-to-end acceptance suite for the Old-World Dissolution Adapters:
affordance extraction, file projection, API gateway, browser quarantine,
workflow decomposition, credential minimisation, evidence capture, and
risk classification.

Every scenario models an explicit stateful workflow that later waves can
inspect, replay, or verify.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.affordance_extraction_model import (
    AffordanceExtractionModel,
)
from agent_environment_lab.ai_native.adapter_risk_classifier import (
    AffordanceRiskClassifier,
    OldworldAffordance,
    ClassificationNotFoundError,
    InvalidStateTransitionError,
    ProofRejectedError,
)
from agent_environment_lab.ai_native.api_boundary_gateway import (
    ApiBoundaryGateway,
    ApiCapability,
    ApiCallRequest,
    ApiEgressPolicy,
)
from agent_environment_lab.ai_native.browser_action_quarantine import (
    BrowserActionQuarantine,
    BrowserActionRequest,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.credential_minimization_layer import CredentialMinimizer
from agent_environment_lab.ai_native.file_tree_dissolution_adapter import (
    FileTreeDissolutionAdapter,
)
from agent_environment_lab.ai_native.old_world_evidence_capture import OldWorldEvidenceCapture
from agent_environment_lab.ai_native.oldworld_filesystem import OldworldFilesystem
from agent_environment_lab.ai_native.oldworld_git import OldworldGit
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
    compute_state_hash,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierRun
from agent_environment_lab.ai_native.workflow_decomposition_engine import (
    WorkflowDecompositionEngine,
    WorkflowDefinition,
    WorkflowStep,
    DecompositionContext,
)

# ---------------------------------------------------------------------------
# Scenario result
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceScenario:
    """Result of a single acceptance scenario."""
    name: str
    passed: bool
    error: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "error": self.error,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AcceptanceScenario:
        return cls(
            name=data["name"],
            passed=data["passed"],
            error=data.get("error"),
            details=data.get("details", {}),
        )


# ---------------------------------------------------------------------------
# Acceptance Suite
# ---------------------------------------------------------------------------


class OldWorldDissolutionAcceptanceSuite:
    """Runs the full acceptance suite for old-world dissolution adapters."""

    def __init__(self, work_dir: Optional[str] = None) -> None:
        """Initialise the suite with a working directory.

        All temporary files and databases are created under `work_dir`.
        If None, a temporary directory is created.
        """
        self._work_dir = Path(work_dir or tempfile.mkdtemp(prefix="acceptance_"))
        os.makedirs(self._work_dir, exist_ok=True)

        # Persistent stores used across scenarios
        self._wallet = CapabilityWallet(str(self._work_dir / "wallet.db"))
        self._ledger = CausalLedger(db_path=str(self._work_dir / "ledger.db"))
        self._capsule_store = StateCapsuleStore(str(self._work_dir / "capsules.db"))
        self._attestation_store = VerifierAttestationStore(str(self._work_dir / "attestations.db"))

        # The side-effect gateway used for evidence capture
        self._gateway = SideEffectGateway(
            wallet=self._wallet,
            ledger=self._ledger,
        )

        # A mock verifier mesh that always passes
        self._verifier_mesh = _make_always_pass_verifier_mesh()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all(self) -> List[AcceptanceScenario]:
        """Execute all acceptance scenarios and return a list of results."""
        scenarios = []
        for name, method in self._scenario_methods():
            try:
                passed = method()
                scenarios.append(AcceptanceScenario(name=name, passed=passed))
            except Exception as exc:
                scenarios.append(
                    AcceptanceScenario(name=name, passed=False, error=str(exc))
                )
        return scenarios

    def shutdown(self) -> None:
        """Close persistent stores and clean up temporary directories."""
        self._wallet.close()
        self._ledger.close()
        self._capsule_store.close()
        self._attestation_store.close()
        # Optionally remove work_dir (not done by default to allow inspection)
        # shutil.rmtree(str(self._work_dir), ignore_errors=True)

    # ------------------------------------------------------------------
    # Scenario definitions
    # ------------------------------------------------------------------

    def _scenario_methods(self):
        return [
            ("affordance_extraction", self._scenario_affordance_extraction),
            ("file_projection", self._scenario_file_projection),
            ("api_gateway", self._scenario_api_gateway),
            ("browser_quarantine", self._scenario_browser_quarantine),
            ("workflow_decomposition", self._scenario_workflow_decomposition),
            ("credential_minimisation", self._scenario_credential_minimisation),
            ("evidence_capture", self._scenario_evidence_capture),
            ("risk_classification", self._scenario_risk_classification),
        ]

    # ------------------------------------------------------------------
    # 1. Affordance extraction
    # ------------------------------------------------------------------

    def _scenario_affordance_extraction(self) -> bool:
        """Extract affordances from filesystem, git, and command adapters."""
        model = AffordanceExtractionModel()

        # Filesystem adapter
        fs_root = self._work_dir / "fs_root"
        fs_root.mkdir()
        (fs_root / "readme.txt").write_text("hello")
        fs_adapter = OldworldFilesystem(str(fs_root))
        fs_specs = model.extract(fs_adapter)
        assert len(fs_specs) == 3, f"Expected 3 filesystem specs, got {len(fs_specs)}"

        # Command adapter
        cmd_adapter = CommandSandbox(CommandPolicy())
        cmd_specs = model.extract(cmd_adapter)
        assert len(cmd_specs) == 2, "Expected 2 command specs"

        # Git adapter (skip if git not available)
        if shutil.which("git"):
            git_root = self._work_dir / "git_repo"
            git_root.mkdir()
            import subprocess
            subprocess.run(["git", "init", "."], cwd=str(git_root), check=True, capture_output=True)
            git_adapter = OldworldGit(str(git_root))
            git_specs = model.extract(git_adapter)
            assert len(git_specs) == 4, f"Expected 4 git specs, got {len(git_specs)}"

        return True

    # ------------------------------------------------------------------
    # 2. File projection (dissolution + projection round-trip)
    # ------------------------------------------------------------------

    def _scenario_file_projection(self) -> bool:
        """Dissolve a directory tree and project it back, verifying equality."""
        # Create a source tree
        source = self._work_dir / "source_tree"
        source.mkdir()
        (source / "file1.txt").write_text("hello")
        (source / "subdir").mkdir()
        (source / "subdir" / "file2.bin").write_bytes(b"\x00\x01\x02")
        (source / "empty_dir").mkdir()

        # Grant for dissolution (require filesystem:read)
        dissolve_grant = self._wallet.issue_for_intent(
            intent_id="acceptance-file-project",
            subject="tester",
            allowed_actions=["filesystem:read"],
        )

        adapter = FileTreeDissolutionAdapter(
            store=self._capsule_store,
            ledger=self._ledger,
            wallet=self._wallet,
        )
        dissolve_result = adapter.dissolve(
            str(source),
            grant_id=dissolve_grant.grant_id,
            owner="acceptance",
        )

        # Grant for projection (filesystem:write)
        project_grant = self._wallet.issue_for_intent(
            intent_id="acceptance-file-project",
            subject="tester",
            allowed_actions=["filesystem:write"],
        )
        target = self._work_dir / "projected"
        project_result = adapter.project(
            dissolve_result.dissolution_id,
            str(target),
            grant_id=project_grant.grant_id,
        )

        assert project_result.success, f"Projection failed: {project_result.errors}"
        assert project_result.files_created == 2, f"Expected 2 files, got {project_result.files_created}"
        assert project_result.directories_created == 3, f"Expected 3 dirs, got {project_result.directories_created}"

        # Verify file contents match
        assert (target / "file1.txt").read_text() == "hello"
        assert (target / "subdir" / "file2.bin").read_bytes() == b"\x00\x01\x02"
        assert (target / "empty_dir").is_dir()

        return True

    # ------------------------------------------------------------------
    # 3. API gateway
    # ------------------------------------------------------------------

    def _scenario_api_gateway(self) -> bool:
        """Register an API capability and execute a call through the gateway."""
        api = ApiCapability(
            api_id="test_api",
            name="Test API",
            method="GET",
            endpoint_template="https://httpbin.org/get",
        )

        # Mock HTTP call
        def mock_http(url: str, method: str = "GET", params: dict = None) -> Tuple[int, Any]:
            return 200, {"url": url, "ok": True}

        gateway = ApiBoundaryGateway(
            wallet=self._wallet,
            ledger=self._ledger,
            http_call=mock_http,
        )
        gateway.register_api(api)

        grant = self._wallet.issue_for_intent(
            intent_id="acceptance-api",
            subject="tester",
            allowed_actions=["api:test_api"],
        )
        request = ApiCallRequest(
            api_id="test_api",
            grant_id=grant.grant_id,
            actor_id="acceptance",
        )
        result = gateway.execute(request)
        assert result.success, f"API call failed: {result.error}"
        assert result.response_body == {"url": "https://httpbin.org/get", "ok": True}

        # Test replay
        replayed = gateway.replay(request.request_id)
        assert replayed.success
        assert replayed.response_body["ok"] is True

        return True

    # ------------------------------------------------------------------
    # 4. Browser quarantine
    # ------------------------------------------------------------------

    def _scenario_browser_quarantine(self) -> bool:
        """Execute a quarantined browser action with grant and attestation."""
        # Create a passed attestation
        attest = create_attestation(
            verifier_id="browser-verifier",
            verifier_name="TestVerifier",
            object_ref="ai://capability/browser_navigate",
            state_hash=compute_state_hash({"allow": True}),
            passed=True,
        )
        self._attestation_store.store(attest)

        # Build quarantine (require proof)
        quarantine = BrowserActionQuarantine(
            wallet=self._wallet,
            ledger=self._ledger,
            attestation_store=self._attestation_store,
            require_proof=True,
        )

        grant = self._wallet.issue_for_intent(
            intent_id="acceptance-browser",
            subject="tester",
            allowed_actions=["browser:navigate"],
        )

        request = BrowserActionRequest(
            action_kind="navigate",
            target_url="https://example.com",
            grant_id=grant.grant_id,
            attestation_id=attest.attestation_id,
        )
        result = quarantine.execute(request)
        assert result.success, f"Browser action failed: {result.error}"
        assert result.data["status"] == "navigated"

        return True

    # ------------------------------------------------------------------
    # 5. Workflow decomposition
    # ------------------------------------------------------------------

    def _scenario_workflow_decomposition(self) -> bool:
        """Decompose an old-world workflow into intents/instruments."""
        step1 = WorkflowStep(
            step_id="step1",
            description="Initialise",
            action="init",
        )
        step2 = WorkflowStep(
            step_id="step2",
            description="Deploy with approval",
            action="deploy",
            human_approval=True,
            required_capabilities=("admin",),
            side_effects=("network_write",),
        )
        workflow = WorkflowDefinition(
            workflow_id="acceptance-wf",
            name="Acceptance Workflow",
            steps=(step1, step2),
        )

        engine = WorkflowDecompositionEngine()
        # Provide capabilities for step2
        ctx = DecompositionContext(
            capabilities=frozenset({"admin"}),
            default_verifier="test-verifier",
            owner="acceptance",
        )
        result = engine.decompose(workflow, context=ctx)
        assert result.state == "completed", f"Decomposition failed: {result.error}"
        assert len(result.intents) == 2
        assert result.intents[0].intent_id == "step1"
        assert len(result.approval_gates) == 1
        assert len(result.proof_requirements) == 1  # for network_write
        assert result.rollback_plan == []  # no rollback_action

        # Round-trip serialization
        json_str = result.to_json()
        restored = engine.decompose(workflow, context=ctx)  # just to get a fresh one? We'll parse.
        restored2 = type(result).from_json(json_str)
        assert restored2.workflow_id == result.workflow_id

        return True

    # ------------------------------------------------------------------
    # 6. Credential minimisation
    # ------------------------------------------------------------------

    def _scenario_credential_minimisation(self) -> bool:
        """Bind a raw credential and verify proper attenuation."""
        minimizer = CredentialMinimizer(wallet=self._wallet, ledger=self._ledger)

        bound = minimizer.bind(
            intent_id="acceptance-cred",
            credential_type="api_key",
            credential_identifier="my-key",
            allowed_actions=["api:call"],
            ttl_seconds=600,
        )
        assert bound.status == "active"
        assert bound.credential_type == "api_key"

        # Retrieve
        retrieved = minimizer.get_binding(bound.grant_id)
        assert retrieved.grant_id == bound.grant_id

        # Revocation
        minimizer.revoke_binding(bound.grant_id)
        revoked = minimizer.get_binding(bound.grant_id)
        assert revoked.status == "revoked"

        return True

    # ------------------------------------------------------------------
    # 7. Evidence capture
    # ------------------------------------------------------------------

    def _scenario_evidence_capture(self) -> bool:
        """Capture file hash and verify the proof."""
        evidence_dir = self._work_dir / "evidence_dir"
        evidence_dir.mkdir()
        (evidence_dir / "target.txt").write_text("capture me")

        capturer = OldWorldEvidenceCapture(
            gateway=self._gateway,
            verifier_mesh=self._verifier_mesh,
        )

        # Issue a grant for filesystem:read
        grant = self._wallet.issue_for_intent(
            intent_id="acceptance-evidence",
            subject="tester",
            allowed_actions=["filesystem:read"],
        )

        proof = capturer.capture_file_hash(
            path=str(evidence_dir / "target.txt"),
            grant_id=grant.grant_id,
            intent_id="acceptance-evidence",
            actor_id="tester",
            algorithm="sha256",
        )
        assert proof.state == "pending", f"Unexpected proof state: {proof.state}"
        assert proof.evidence, "No evidence in proof"

        # Verify the proof (should pass because verifier_mesh always passes)
        verified = capturer.verify_proof(proof, verifier_id="test-verifier")
        assert verified.state == "passed", f"Verification failed: {verified.verifier_results}"

        return True

    # ------------------------------------------------------------------
    # 8. Risk classification
    # ------------------------------------------------------------------

    def _scenario_risk_classification(self) -> bool:
        """Classify an affordance and approve it with a trivial verifier."""
        def always_pass(_profile, _proof):
            return True

        classifier = AffordanceRiskClassifier(verifier=always_pass)
        affordance = OldworldAffordance(
            affordance_id="risk-test",
            kind="command",
            description="Run a dangerous command",
            authority_level="high",
            reversible=False,
            privacy_sensitivity="medium",
            cost_model={"estimated_cost": 500},
            nondeterminism="stochastic",
            proof_difficulty="hard",
        )
        profile = classifier.classify(affordance)
        assert profile.state == "scored"
        assert profile.overall_risk > 0.6  # should be high risk

        approved = classifier.approve(profile.classification_id, proof={"approved": True})
        assert approved.state == "approved"

        # Ensure rejection fails for already approved
        with pytest_raises(InvalidStateTransitionError):
            classifier.reject(profile.classification_id, reason="post hoc")

        return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import pytest
# avoid import errors if pytest not available; define a lightweight version
try:
    from pytest import raises as pytest_raises
except ImportError:
    class pytest_raises:
        def __init__(self, exc_type):
            self.exc_type = exc_type
        def __enter__(self):
            return self
        def __exit__(self, typ, val, tb):
            if typ is None:
                raise AssertionError(f"Expected {self.exc_type} but none raised")
            return issubclass(typ, self.exc_type)


def _make_always_pass_verifier_mesh() -> VerifierMesh:
    """Create a VerifierMesh that unconditionally returns a passed run."""
    from unittest.mock import MagicMock
    mesh = MagicMock(spec=VerifierMesh)
    mesh.run.return_value = VerifierRun(
        verifier_id="test-verifier",
        verifier_type="command",
        stdout="ok",
        stderr="",
        returncode=0,
        passed=True,
        duration=0.0,
        started_at="2025-01-01T00:00:00Z",
        finished_at="2025-01-01T00:00:01Z",
    )
    return mesh
