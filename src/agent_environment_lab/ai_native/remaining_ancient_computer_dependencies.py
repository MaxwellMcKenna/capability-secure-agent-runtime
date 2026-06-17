"""
Remaining ancient-computer dependencies in the AI-native substrate (DS-447).

This module provides an enumeration of all places in the AI-native substrate
that still rely on files, apps, shell, browser, APIs, credentials, dashboards,
or manual DevOps as primary abstractions.

Each dependency is recorded with a category, severity, and mitigation status
so that later waves can inspect and track progress toward full replacement.
"""

from __future__ import annotations

import datetime
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Dependency category
# ---------------------------------------------------------------------------

class DependencyCategory(str, Enum):
    FILE = "file"               # Files, paths, directories
    APP = "app"                 # Executable applications (e.g., git, shell)
    SHELL = "shell"             # Command execution via shell
    BROWSER = "browser"         # Web browser / GUI
    API = "api"                 # External HTTP/gRPC APIs
    CREDENTIAL = "credential"   # Static credentials, secrets files
    DASHBOARD = "dashboard"     # Manual dashboards, monitoring UIs
    MANUAL_DEVOPS = "manual_devops"  # Manual scripts, pipelines, verifications


# ---------------------------------------------------------------------------
# Severity
# ---------------------------------------------------------------------------

class DependencySeverity(str, Enum):
    CRITICAL = "critical"   # Blocks core AI-native function
    HIGH = "high"           # Major contamination of architecture
    MEDIUM = "medium"       # Acceptable but needs migration plan
    LOW = "low"             # Minor or optional


# ---------------------------------------------------------------------------
# Dependency status
# ---------------------------------------------------------------------------

class DependencyStatus(str, Enum):
    IDENTIFIED = "identified"   # Recognized and documented
    IN_PROGRESS = "in_progress" # Active mitigation
    MITIGATED = "mitigated"     # Fully replaced / wrapped


# ---------------------------------------------------------------------------
# Dependency record
# ---------------------------------------------------------------------------

@dataclass
class AncientDependency:
    """A single identified ancient-computer dependency."""
    dependency_id: str
    category: DependencyCategory
    path_or_name: str          # source module / artifact
    description: str
    severity: DependencySeverity = DependencySeverity.MEDIUM
    status: DependencyStatus = DependencyStatus.IDENTIFIED
    ai_native_replacement: str = ""   # Brief note about planned replacement
    evidence: List[str] = field(default_factory=list)  # e.g., file references, code locations
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["category"] = self.category.value
        data["severity"] = self.severity.value
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AncientDependency:
        return cls(
            dependency_id=data["dependency_id"],
            category=DependencyCategory(data["category"]),
            path_or_name=data["path_or_name"],
            description=data["description"],
            severity=DependencySeverity(data.get("severity", "medium")),
            status=DependencyStatus(data.get("status", "identified")),
            ai_native_replacement=data.get("ai_native_replacement", ""),
            evidence=data.get("evidence", []),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Registry of remaining ancient dependencies
# ---------------------------------------------------------------------------

class RemainingAncientDependencies:
    """Manages the inventory of ancient-computer dependencies.

    Provides methods to add, filter, and export dependencies.  State
    transitions (e.g., marking a dependency as mitigated) are recorded
    in a simple internal log for later inspection and replay.
    """

    def __init__(self) -> None:
        self._dependencies: Dict[str, AncientDependency] = {}
        self._change_log: List[Dict[str, Any]] = []

    def add(self, dep: AncientDependency) -> None:
        """Register a new dependency. Raises ValueError if ID already exists."""
        if dep.dependency_id in self._dependencies:
            raise ValueError(
                f"Dependency with ID {dep.dependency_id!r} already exists"
            )
        self._dependencies[dep.dependency_id] = dep
        self._change_log.append({
            "action": "added",
            "dependency_id": dep.dependency_id,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })

    def update_status(self, dep_id: str, new_status: DependencyStatus) -> None:
        """Update the status of an existing dependency."""
        dep = self._dependencies.get(dep_id)
        if dep is None:
            raise KeyError(f"Dependency {dep_id!r} not found")
        old_status = dep.status
        dep.status = new_status
        self._change_log.append({
            "action": "status_change",
            "dependency_id": dep_id,
            "old_status": old_status.value,
            "new_status": new_status.value,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })

    def list_all(self) -> List[AncientDependency]:
        """Return all dependencies."""
        return list(self._dependencies.values())

    def filter(
        self,
        *,
        category: Optional[DependencyCategory] = None,
        severity: Optional[DependencySeverity] = None,
        status: Optional[DependencyStatus] = None,
    ) -> List[AncientDependency]:
        """Return dependencies matching the given filters."""
        result = []
        for dep in self._dependencies.values():
            if category is not None and dep.category != category:
                continue
            if severity is not None and dep.severity != severity:
                continue
            if status is not None and dep.status != status:
                continue
            result.append(dep)
        return result

    def get_change_log(self) -> List[Dict[str, Any]]:
        """Return the change log for later inspection."""
        return list(self._change_log)

    def to_list_of_dicts(self) -> List[Dict[str, Any]]:
        """Export all dependencies as a list of dicts (for serialization)."""
        return [dep.to_dict() for dep in self._dependencies.values()]

    def load_from_dicts(self, data: List[Dict[str, Any]]) -> None:
        """Import dependencies from a list of dicts (overwrites current list)."""
        self._dependencies.clear()
        self._change_log.clear()
        for item in data:
            dep = AncientDependency.from_dict(item)
            self._dependencies[dep.dependency_id] = dep
        self._change_log.append({
            "action": "load_bulk",
            "count": len(data),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })


# ---------------------------------------------------------------------------
# Canonical list of known dependencies (hardcoded from current architecture)
# ---------------------------------------------------------------------------

def generate_canonical_dependencies() -> RemainingAncientDependencies:
    """Return a pre-populated registry with all known ancient-computer dependencies."""
    reg = RemainingAncientDependencies()

    # --- File dependencies ---
    reg.add(AncientDependency(
        dependency_id="oldworld-filesystem-adapter",
        category=DependencyCategory.FILE,
        path_or_name="oldworld_filesystem.py",
        description="OldworldFilesystem adapter allows direct file read/write under capability constraints but is built around file abstractions.",
        severity=DependencySeverity.HIGH,
        ai_native_replacement="Intent-bound capsule storage with state teleportation",
        evidence=["src/agent_environment_lab/ai_native/oldworld_filesystem.py"],
    ))
    reg.add(AncientDependency(
        dependency_id="mission-suite-file-io",
        category=DependencyCategory.FILE,
        path_or_name="end_to_end_mission_suite.py",
        description="Mission suite creates temporary directories and files (branch/commit destinations) using Path and file writes.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="ShadowWorld branch management without file system exposure",
        evidence=["_ensure_dir()", "(branch_path / 'output.txt').write_text()"],
    ))
    reg.add(AncientDependency(
        dependency_id="audit-file-scan",
        category=DependencyCategory.FILE,
        path_or_name="authority_audit.py",
        description="The audit_file() function reads actual files from disk to scan for secrets, introducing a direct file dependency.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="Policy-bound memory-based scanning or capsule content inspection",
        evidence=["audit_file() in authority_audit module", "audit_text() for plain text"],
    ))

    # --- App dependencies ---
    reg.add(AncientDependency(
        dependency_id="oldworld-git-adapter",
        category=DependencyCategory.APP,
        path_or_name="oldworld_git.py",
        description="OldworldGit adapter depends on the git executable being installed and uses shell commands under the hood.",
        severity=DependencySeverity.HIGH,
        ai_native_replacement="Capsule versioning and verifiable state transitions via causal ledger",
        evidence=["src/agent_environment_lab/ai_native/oldworld_git.py"],
    ))
    reg.add(AncientDependency(
        dependency_id="command-sandbox-shell-reliance",
        category=DependencyCategory.APP,
        path_or_name="command_sandbox.py",
        description="CommandSandbox is built around blocking or allowing shell command execution, which is a fundamental old-world primitive.",
        severity=DependencySeverity.HIGH,
        ai_native_replacement="Direct instrument execution within isolated ShadowWorld instances",
        evidence=["CommandSandbox.check() and run() rely on subprocess or shell",
                  "DEFAULT_BLOCKED_COMMANDS references common shell utilities"],
    ))

    # --- Shell dependencies ---
    reg.add(AncientDependency(
        dependency_id="mission-suite-shell",
        category=DependencyCategory.SHELL,
        path_or_name="end_to_end_mission_suite.py",
        description="The mission suite executes shell commands (e.g., 'echo') as the 'work' step for demos.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="Instrument-based work with verifiable execution traces",
        evidence=["self._cm.run_command(cmd, ...) in MissionSuite.run()",
                  "work_command defaults to ['echo', 'mission-complete']"],
    ))

    # --- Browser dependency ---
    reg.add(AncientDependency(
        dependency_id="agent-port-http-server",
        category=DependencyCategory.BROWSER,
        path_or_name="agent_port_http.py",
        description="AgentPortHTTPServer is an HTTP server serving REST endpoints, which implies a browser-based or web API client connectivity model.",
        severity=DependencySeverity.LOW,
        ai_native_replacement="Native AgentPort mesh transport (InProcessAgentTransport) as primary; HTTP optional",
        evidence=["AgentPortHTTPServer class", "AgentPortHTTPClient class"],
    ))

    # --- API dependencies ---
    reg.add(AncientDependency(
        dependency_id="instrument-forge-model-api",
        category=DependencyCategory.API,
        path_or_name="instrument_forge.py",
        description="InstrumentForge relies on external model inference APIs (DeepSeek) for synthesizing instruments.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="Local AI-native loop with verifiable instrument generation",
        evidence=["DeepSeekInstrumentProvider", "calls to api.deepseek.com"],
    ))
    reg.add(AncientDependency(
        dependency_id="verifier-command-execution",
        category=DependencyCategory.API,
        path_or_name="verifier_mesh.py",
        description="Verifiers may be configured to run external commands (e.g., 'echo ok') as a proof check, relying on process execution.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="Pure evaluation via ConstraintField and proof model without subprocess",
        evidence=["VerifierSpec.verifier_type 'command' uses a command list",
                  "MissionSuite.register_verifier with command echo"],
    ))

    # --- Credential dependencies ---
    reg.add(AncientDependency(
        dependency_id="checkpoint-secret-hardcoded",
        category=DependencyCategory.CREDENTIAL,
        path_or_name="m1_grand_demo_and_failure_report.py",
        description="The grand demo uses a hardcoded checkpoint secret (b'm1-grand-demo-secret-32-bytes!!'[:32]) for attestation signing.",
        severity=DependencySeverity.HIGH,
        ai_native_replacement="Ephemeral session-bound secrets generated by CapabilityWallet",
        evidence=["DEFAULT_CHECKPOINT_SECRET constant", "Used as HMAC key in attestation signing"],
    ))
    reg.add(AncientDependency(
        dependency_id="wallet-file-backed-storage",
        category=DependencyCategory.CREDENTIAL,
        path_or_name="capability_wallet.py (inferred)",
        description="CapabilityWallet may persist grants to disk or rely on SQLite database, which is an old-world data store.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="In-memory state capsules with deterministic replay",
        evidence=["CapabilityWallet constructor accepts db_path, implying SQLite"],
    ))

    # --- Dashboard dependencies ---
    reg.add(AncientDependency(
        dependency_id="moat-metrics-dashboard",
        category=DependencyCategory.DASHBOARD,
        path_or_name="moat_metrics_dashboard_model.py",
        description="MoatMetricsDashboard models metrics for a dashboard UI; currently no UI binding, but the concept is old-world dashboard.",
        severity=DependencySeverity.LOW,
        ai_native_replacement="Inline verification and constraint-field decision displays",
        evidence=["MoatMetricsDashboard.compute() returns MoatMetrics", "No UI built yet"],
    ))
    reg.add(AncientDependency(
        dependency_id="security-scorecard-dashboard",
        category=DependencyCategory.DASHBOARD,
        path_or_name="security_scorecard.py",
        description="SecurityScorecard produces scores for categories; intended for manual review/dashboard.",
        severity=DependencySeverity.LOW,
        ai_native_replacement="Constraint-driven automatic policy decisions based on score",
        evidence=["ScorecardEngine.persist() stores history for later retrieval",
                  "to_json() export for manual inspection"],
    ))

    # --- Manual DevOps dependencies ---
    reg.add(AncientDependency(
        dependency_id="verify-shell-script",
        category=DependencyCategory.MANUAL_DEVOPS,
        path_or_name="verify.sh",
        description="The project-level verify.sh script runs tests and checks manually; no AI-native CI/CD equivalent.",
        severity=DependencySeverity.MEDIUM,
        ai_native_replacement="Self-verifying agent loop that continuously runs conformance and updates proofs",
        evidence=["./verify.sh in project root", "Expected to pass as acceptance criterion"],
    ))
    reg.add(AncientDependency(
        dependency_id="conformance-runner-manual",
        category=DependencyCategory.MANUAL_DEVOPS,
        path_or_name="conformance_runner.py",
        description="ConformanceRunner runs checks in-process but is invoked manually; results are not automatically tied to proof commitments.",
        severity=DependencySeverity.LOW,
        ai_native_replacement="Continuous proof-based conformance gating in CommitProtocol",
        evidence=["Run via test suites or manual CLI", "ConformanceRunner.run() returns report"],
    ))

    return reg
