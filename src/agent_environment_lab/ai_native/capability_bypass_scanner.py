"""
Capability Bypass Scanner: enumerate side-effecting surfaces and assert each
has capability, policy, event, and proof hooks.

This module scans the AI-native substrate for all side-effecting operations
and verifies that each one is gated by:
- Capability check (via CapabilityWallet / CapabilityGate)
- Policy check (via PolicyEngine / ConstraintField)
- Event recording (via CausalLedger)
- Proof hooks (via VerifierAttestation / Proof model)

The scanner produces a report of all surfaces and their hook status,
enabling later waves to inspect, replay, or verify the safety properties.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIDE_EFFECT_SURFACES = frozenset({
    "filesystem.read",
    "filesystem.write",
    "filesystem.delete",
    "filesystem.list",
    "filesystem.exists",
    "filesystem.stat",
    "command.execute",
    "command.check",
    "git.status",
    "git.diff_stat",
    "git.current_branch",
    "git.log",
    "git.is_repo",
    "git.run_readonly",
    "network.http_get",
    "network.http_post",
    "network.resolve_host",
    "browser.open",
    "browser.open_new_tab",
    "device.snapshot",
    "device.list_affordances",
    "device.get_affordance",
    "market.list",
    "market.bid",
    "market.listing",
    "market.cancel",
    "mesh.route",
    "mesh.send",
    "mesh.broadcast",
    "memory.store",
    "memory.retrieve",
    "memory.search",
    "memory.delete",
    "commit.propose",
    "commit.evaluate",
    "commit.commit",
    "commit.reject",
    "contract.create",
    "contract.fulfill",
    "contract.dispute",
    "escrow.deposit",
    "escrow.withdraw",
    "escrow.release",
    "reputation.update",
    "supervisor.spawn",
    "supervisor.kill",
    "supervisor.restart",
    "intent.create",
    "intent.update",
    "intent.cancel",
    "capsule.transfer",
    "capsule.sync",
    "capability.issue",
    "capability.revoke",
    "capability.attenuate",
})

REQUIRED_HOOKS = frozenset({
    "capability",
    "policy",
    "event",
    "proof",
})

HOOK_STATUS_VALUES = frozenset({
    "present",
    "missing",
    "not_applicable",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CapabilityBypassScannerError(Exception):
    """Base exception for capability bypass scanner errors."""
    pass


class UnknownSurfaceError(CapabilityBypassScannerError):
    """Raised when an unknown side-effect surface is referenced."""

    def __init__(self, surface: str) -> None:
        self.surface = surface
        super().__init__(f"Unknown side-effect surface: {surface!r}")


class UnknownHookError(CapabilityBypassScannerError):
    """Raised when an unknown hook type is referenced."""

    def __init__(self, hook: str) -> None:
        self.hook = hook
        super().__init__(f"Unknown hook type: {hook!r}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HookStatus:
    """Status of a single hook for a side-effect surface."""
    hook_type: str  # one of REQUIRED_HOOKS
    status: str  # one of HOOK_STATUS_VALUES
    details: str = ""
    evidence_ref: str = ""  # optional reference to evidence (event_id, attestation_id, etc.)

    def __post_init__(self) -> None:
        if self.hook_type not in REQUIRED_HOOKS:
            raise UnknownHookError(self.hook_type)
        if self.status not in HOOK_STATUS_VALUES:
            raise ValueError(
                f"Invalid hook status '{self.status}'. Must be one of {sorted(HOOK_STATUS_VALUES)}"
            )


@dataclass(frozen=True)
class SurfaceScanResult:
    """Result of scanning a single side-effect surface."""
    surface: str
    capability_hook: HookStatus
    policy_hook: HookStatus
    event_hook: HookStatus
    proof_hook: HookStatus
    all_hooks_present: bool
    notes: str = ""

    def __post_init__(self) -> None:
        if self.surface not in SIDE_EFFECT_SURFACES:
            raise UnknownSurfaceError(self.surface)


@dataclass(frozen=True)
class BypassScanReport:
    """Complete report from a capability bypass scan."""
    scan_id: str
    scanned_at: str
    total_surfaces: int
    surfaces_with_all_hooks: int
    surfaces_with_missing_hooks: int
    surfaces: Tuple[SurfaceScanResult, ...]
    summary: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scanner implementation
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class CapabilityBypassScanner:
    """
    Scanner that enumerates all side-effecting surfaces and verifies that
    each one has capability, policy, event, and proof hooks.

    The scanner can operate in two modes:
    1. Static analysis: checks that the surface is registered in known
       hook registries (CapabilityWallet, PolicyEngine, CausalLedger,
       VerifierAttestationStore).
    2. Dynamic analysis: executes a test action against each surface and
       verifies that all hooks fire correctly.

    This implementation focuses on static analysis, with hooks for dynamic
    verification that can be added in later waves.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        capability_registry: Optional[Dict[str, Set[str]]] = None,
        policy_registry: Optional[Dict[str, Set[str]]] = None,
        event_registry: Optional[Dict[str, Set[str]]] = None,
        proof_registry: Optional[Dict[str, Set[str]]] = None,
    ) -> None:
        """
        Initialize the scanner.

        Args:
            db_path: Path to the SQLite database for storing scan results.
            capability_registry: Dict mapping surface -> set of capability IDs.
            policy_registry: Dict mapping surface -> set of policy rule IDs.
            event_registry: Dict mapping surface -> set of event types.
            proof_registry: Dict mapping surface -> set of verifier/attestation IDs.
        """
        self._db_path = str(db_path)
        self._capability_registry = capability_registry or {}
        self._policy_registry = policy_registry or {}
        self._event_registry = event_registry or {}
        self._proof_registry = proof_registry or {}
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS bypass_scan_reports (
                scan_id TEXT PRIMARY KEY,
                scanned_at TEXT NOT NULL,
                total_surfaces INTEGER NOT NULL,
                surfaces_with_all_hooks INTEGER NOT NULL,
                surfaces_with_missing_hooks INTEGER NOT NULL,
                summary TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS surface_scan_results (
                result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id TEXT NOT NULL,
                surface TEXT NOT NULL,
                capability_status TEXT NOT NULL,
                capability_details TEXT NOT NULL DEFAULT '',
                capability_evidence_ref TEXT NOT NULL DEFAULT '',
                policy_status TEXT NOT NULL,
                policy_details TEXT NOT NULL DEFAULT '',
                policy_evidence_ref TEXT NOT NULL DEFAULT '',
                event_status TEXT NOT NULL,
                event_details TEXT NOT NULL DEFAULT '',
                event_evidence_ref TEXT NOT NULL DEFAULT '',
                proof_status TEXT NOT NULL,
                proof_details TEXT NOT NULL DEFAULT '',
                proof_evidence_ref TEXT NOT NULL DEFAULT '',
                all_hooks_present INTEGER NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (scan_id) REFERENCES bypass_scan_reports(scan_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_surface_results_scan_id
            ON surface_scan_results(scan_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_surface_results_surface
            ON surface_scan_results(surface)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Registry management
    # ------------------------------------------------------------------

    def register_capability_hook(self, surface: str, capability_id: str) -> None:
        """Register a capability hook for a side-effect surface."""
        if surface not in SIDE_EFFECT_SURFACES:
            raise UnknownSurfaceError(surface)
        if surface not in self._capability_registry:
            self._capability_registry[surface] = set()
        self._capability_registry[surface].add(capability_id)

    def register_policy_hook(self, surface: str, policy_rule_id: str) -> None:
        """Register a policy hook for a side-effect surface."""
        if surface not in SIDE_EFFECT_SURFACES:
            raise UnknownSurfaceError(surface)
        if surface not in self._policy_registry:
            self._policy_registry[surface] = set()
        self._policy_registry[surface].add(policy_rule_id)

    def register_event_hook(self, surface: str, event_type: str) -> None:
        """Register an event hook for a side-effect surface."""
        if surface not in SIDE_EFFECT_SURFACES:
            raise UnknownSurfaceError(surface)
        if surface not in self._event_registry:
            self._event_registry[surface] = set()
        self._event_registry[surface].add(event_type)

    def register_proof_hook(self, surface: str, verifier_id: str) -> None:
        """Register a proof hook for a side-effect surface."""
        if surface not in SIDE_EFFECT_SURFACES:
            raise UnknownSurfaceError(surface)
        if surface not in self._proof_registry:
            self._proof_registry[surface] = set()
        self._proof_registry[surface].add(verifier_id)

    # ------------------------------------------------------------------
    # Scanning
    # ------------------------------------------------------------------

    def scan_surface(self, surface: str) -> SurfaceScanResult:
        """
        Scan a single side-effect surface for all required hooks.

        Args:
            surface: The side-effect surface to scan.

        Returns:
            A SurfaceScanResult with the status of each hook.

        Raises:
            UnknownSurfaceError: If the surface is not recognized.
        """
        if surface not in SIDE_EFFECT_SURFACES:
            raise UnknownSurfaceError(surface)

        # Capability hook
        cap_ids = self._capability_registry.get(surface, set())
        if cap_ids:
            capability_hook = HookStatus(
                hook_type="capability",
                status="present",
                details=f"Registered capabilities: {sorted(cap_ids)}",
                evidence_ref=",".join(sorted(cap_ids)),
            )
        else:
            capability_hook = HookStatus(
                hook_type="capability",
                status="missing",
                details="No capability hooks registered for this surface",
            )

        # Policy hook
        policy_ids = self._policy_registry.get(surface, set())
        if policy_ids:
            policy_hook = HookStatus(
                hook_type="policy",
                status="present",
                details=f"Registered policy rules: {sorted(policy_ids)}",
                evidence_ref=",".join(sorted(policy_ids)),
            )
        else:
            policy_hook = HookStatus(
                hook_type="policy",
                status="missing",
                details="No policy hooks registered for this surface",
            )

        # Event hook
        event_types = self._event_registry.get(surface, set())
        if event_types:
            event_hook = HookStatus(
                hook_type="event",
                status="present",
                details=f"Registered event types: {sorted(event_types)}",
                evidence_ref=",".join(sorted(event_types)),
            )
        else:
            event_hook = HookStatus(
                hook_type="event",
                status="missing",
                details="No event hooks registered for this surface",
            )

        # Proof hook
        verifier_ids = self._proof_registry.get(surface, set())
        if verifier_ids:
            proof_hook = HookStatus(
                hook_type="proof",
                status="present",
                details=f"Registered verifiers: {sorted(verifier_ids)}",
                evidence_ref=",".join(sorted(verifier_ids)),
            )
        else:
            proof_hook = HookStatus(
                hook_type="proof",
                status="missing",
                details="No proof hooks registered for this surface",
            )

        all_present = (
            capability_hook.status == "present"
            and policy_hook.status == "present"
            and event_hook.status == "present"
            and proof_hook.status == "present"
        )

        return SurfaceScanResult(
            surface=surface,
            capability_hook=capability_hook,
            policy_hook=policy_hook,
            event_hook=event_hook,
            proof_hook=proof_hook,
            all_hooks_present=all_present,
        )

    def scan_all(self) -> BypassScanReport:
        """
        Scan all known side-effect surfaces.

        Returns:
            A BypassScanReport with results for all surfaces.
        """
        surfaces: List[SurfaceScanResult] = []
        surfaces_with_all = 0
        surfaces_with_missing = 0

        for surface in sorted(SIDE_EFFECT_SURFACES):
            result = self.scan_surface(surface)
            surfaces.append(result)
            if result.all_hooks_present:
                surfaces_with_all += 1
            else:
                surfaces_with_missing += 1

        scan_id = _generate_id()
        now = _now_iso()

        summary = {
            "total_surfaces": len(surfaces),
            "surfaces_with_all_hooks": surfaces_with_all,
            "surfaces_with_missing_hooks": surfaces_with_missing,
            "coverage_pct": round(
                (surfaces_with_all / len(surfaces)) * 100, 2
            ) if surfaces else 0.0,
            "missing_hooks_by_type": self._count_missing_by_type(surfaces),
        }

        report = BypassScanReport(
            scan_id=scan_id,
            scanned_at=now,
            total_surfaces=len(surfaces),
            surfaces_with_all_hooks=surfaces_with_all,
            surfaces_with_missing_hooks=surfaces_with_missing,
            surfaces=tuple(surfaces),
            summary=summary,
        )

        self._store_report(report)
        return report

    def _count_missing_by_type(
        self, surfaces: List[SurfaceScanResult]
    ) -> Dict[str, int]:
        """Count how many surfaces are missing each hook type."""
        counts: Dict[str, int] = {
            "capability": 0,
            "policy": 0,
            "event": 0,
            "proof": 0,
        }
        for result in surfaces:
            if result.capability_hook.status == "missing":
                counts["capability"] += 1
            if result.policy_hook.status == "missing":
                counts["policy"] += 1
            if result.event_hook.status == "missing":
                counts["event"] += 1
            if result.proof_hook.status == "missing":
                counts["proof"] += 1
        return counts

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _store_report(self, report: BypassScanReport) -> None:
        """Store a scan report in the database."""
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO bypass_scan_reports
               (scan_id, scanned_at, total_surfaces, surfaces_with_all_hooks,
                surfaces_with_missing_hooks, summary, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                report.scan_id,
                report.scanned_at,
                report.total_surfaces,
                report.surfaces_with_all_hooks,
                report.surfaces_with_missing_hooks,
                json.dumps(report.summary, default=str, sort_keys=True),
                json.dumps(report.metadata, default=str, sort_keys=True),
            ),
        )

        for result in report.surfaces:
            cur.execute(
                """INSERT INTO surface_scan_results
                   (scan_id, surface,
                    capability_status, capability_details, capability_evidence_ref,
                    policy_status, policy_details, policy_evidence_ref,
                    event_status, event_details, event_evidence_ref,
                    proof_status, proof_details, proof_evidence_ref,
                    all_hooks_present, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    report.scan_id,
                    result.surface,
                    result.capability_hook.status,
                    result.capability_hook.details,
                    result.capability_hook.evidence_ref,
                    result.policy_hook.status,
                    result.policy_hook.details,
                    result.policy_hook.evidence_ref,
                    result.event_hook.status,
                    result.event_hook.details,
                    result.event_hook.evidence_ref,
                    result.proof_hook.status,
                    result.proof_hook.details,
                    result.proof_hook.evidence_ref,
                    1 if result.all_hooks_present else 0,
                    result.notes,
                ),
            )

        self._conn.commit()

    def get_report(self, scan_id: str) -> Optional[BypassScanReport]:
        """Retrieve a scan report by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM bypass_scan_reports WHERE scan_id = ?",
            (scan_id,),
        )
        report_row = cur.fetchone()
        if report_row is None:
            return None

        cur.execute(
            "SELECT * FROM surface_scan_results WHERE scan_id = ?",
            (scan_id,),
        )
        surface_rows = cur.fetchall()

        surfaces: List[SurfaceScanResult] = []
        for row in surface_rows:
            surfaces.append(SurfaceScanResult(
                surface=row["surface"],
                capability_hook=HookStatus(
                    hook_type="capability",
                    status=row["capability_status"],
                    details=row["capability_details"],
                    evidence_ref=row["capability_evidence_ref"],
                ),
                policy_hook=HookStatus(
                    hook_type="policy",
                    status=row["policy_status"],
                    details=row["policy_details"],
                    evidence_ref=row["policy_evidence_ref"],
                ),
                event_hook=HookStatus(
                    hook_type="event",
                    status=row["event_status"],
                    details=row["event_details"],
                    evidence_ref=row["event_evidence_ref"],
                ),
                proof_hook=HookStatus(
                    hook_type="proof",
                    status=row["proof_status"],
                    details=row["proof_details"],
                    evidence_ref=row["proof_evidence_ref"],
                ),
                all_hooks_present=bool(row["all_hooks_present"]),
                notes=row["notes"],
            ))

        return BypassScanReport(
            scan_id=report_row["scan_id"],
            scanned_at=report_row["scanned_at"],
            total_surfaces=report_row["total_surfaces"],
            surfaces_with_all_hooks=report_row["surfaces_with_all_hooks"],
            surfaces_with_missing_hooks=report_row["surfaces_with_missing_hooks"],
            surfaces=tuple(surfaces),
            summary=json.loads(report_row["summary"]),
            metadata=json.loads(report_row["metadata"]),
        )

    def list_reports(self, limit: int = 10) -> List[BypassScanReport]:
        """List recent scan reports."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT scan_id FROM bypass_scan_reports ORDER BY scanned_at DESC LIMIT ?",
            (limit,),
        )
        reports: List[BypassScanReport] = []
        for row in cur.fetchall():
            report = self.get_report(row["scan_id"])
            if report is not None:
                reports.append(report)
        return reports

    # ------------------------------------------------------------------
    # Verification helpers
    # ------------------------------------------------------------------

    def verify_surface(
        self,
        surface: str,
        *,
        require_capability: bool = True,
        require_policy: bool = True,
        require_event: bool = True,
        require_proof: bool = True,
    ) -> bool:
        """
        Verify that a surface has all required hooks.

        Args:
            surface: The side-effect surface to verify.
            require_capability: Whether to require a capability hook.
            require_policy: Whether to require a policy hook.
            require_event: Whether to require an event hook.
            require_proof: Whether to require a proof hook.

        Returns:
            True if all required hooks are present, False otherwise.
        """
        result = self.scan_surface(surface)

        checks: List[bool] = []
        if require_capability:
            checks.append(result.capability_hook.status == "present")
        if require_policy:
            checks.append(result.policy_hook.status == "present")
        if require_event:
            checks.append(result.event_hook.status == "present")
        if require_proof:
            checks.append(result.proof_hook.status == "present")

        return all(checks)

    def verify_all_surfaces(
        self,
        *,
        require_capability: bool = True,
        require_policy: bool = True,
        require_event: bool = True,
        require_proof: bool = True,
    ) -> Tuple[bool, BypassScanReport]:
        """
        Verify that all surfaces have all required hooks.

        Args:
            require_capability: Whether to require a capability hook.
            require_policy: Whether to require a policy hook.
            require_event: Whether to require an event hook.
            require_proof: Whether to require a proof hook.

        Returns:
            A tuple of (all_passed, report).
        """
        report = self.scan_all()
        all_passed = all(
            self.verify_surface(
                result.surface,
                require_capability=require_capability,
                require_policy=require_policy,
                require_event=require_event,
                require_proof=require_proof,
            )
            for result in report.surfaces
        )
        return all_passed, report

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_default_scanner(
    db_path: str | Path = ":memory:",
) -> CapabilityBypassScanner:
    """
    Create a CapabilityBypassScanner with default hook registrations
    based on the existing AI-native modules.

    This function registers hooks for the known side-effect surfaces
    that are covered by the existing modules (SideEffectGateway,
    CapabilityWallet, PolicyEngine, CausalLedger, VerifierMesh, etc.).
    """
    scanner = CapabilityBypassScanner(db_path=db_path)

    # Register capability hooks for all surfaces covered by SideEffectGateway
    # The SideEffectGateway uses CapabilityWallet for all its operations
    for surface in [
        "filesystem.read",
        "filesystem.write",
        "filesystem.delete",
        "filesystem.list",
        "filesystem.exists",
        "filesystem.stat",
        "command.execute",
        "command.check",
        "git.status",
        "git.diff_stat",
        "git.current_branch",
        "git.log",
        "git.is_repo",
        "git.run_readonly",
        "network.http_get",
        "network.http_post",
        "network.resolve_host",
        "browser.open",
        "browser.open_new_tab",
        "device.snapshot",
        "device.list_affordances",
        "device.get_affordance",
    ]:
        scanner.register_capability_hook(surface, "side_effect_gateway")

    # Register policy hooks for surfaces covered by PolicyEngine
    for surface in [
        "command.execute",
        "command.check",
        "market.list",
        "market.bid",
        "market.listing",
        "market.cancel",
        "mesh.route",
        "mesh.send",
        "mesh.broadcast",
        "memory.store",
        "memory.retrieve",
        "memory.search",
        "memory.delete",
        "commit.propose",
        "commit.evaluate",
        "commit.commit",
        "commit.reject",
    ]:
        scanner.register_policy_hook(surface, "policy_engine")

    # Register event hooks for surfaces covered by CausalLedger
    for surface in SIDE_EFFECT_SURFACES:
        scanner.register_event_hook(surface, f"side_effect.{surface}")

    # Register proof hooks for surfaces covered by VerifierMesh / VerifierAttestation
    for surface in [
        "commit.propose",
        "commit.evaluate",
        "commit.commit",
        "commit.reject",
        "contract.create",
        "contract.fulfill",
        "contract.dispute",
    ]:
        scanner.register_proof_hook(surface, "verifier_mesh")

    return scanner


def scan_and_report(
    db_path: str | Path = ":memory:",
) -> BypassScanReport:
    """
    Convenience function: create a default scanner, scan all surfaces,
    and return the report.
    """
    scanner = create_default_scanner(db_path=db_path)
    try:
        return scanner.scan_all()
    finally:
        scanner.close()


def verify_safety(
    db_path: str | Path = ":memory:",
) -> Tuple[bool, BypassScanReport]:
    """
    Convenience function: verify that all surfaces have all required hooks.

    Returns:
        A tuple of (all_safe, report).
    """
    scanner = create_default_scanner(db_path=db_path)
    try:
        return scanner.verify_all_surfaces()
    finally:
        scanner.close()
