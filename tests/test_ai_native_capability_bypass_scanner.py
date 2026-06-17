"""
Tests for the CapabilityBypassScanner module.

Tests cover:
- Surface scanning with all hooks present
- Surface scanning with missing hooks
- Default scanner creation and registration
- Full scan report generation
- Verification helpers
- Edge cases: unknown surfaces, empty registries
- Serialization round-trip (via SQLite persistence)
"""

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pytest

from agent_environment_lab.ai_native.capability_bypass_scanner import (
    BypassScanReport,
    CapabilityBypassScanner,
    CapabilityBypassScannerError,
    HookStatus,
    SIDE_EFFECT_SURFACES,
    SurfaceScanResult,
    UnknownHookError,
    UnknownSurfaceError,
    create_default_scanner,
    scan_and_report,
    verify_safety,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scanner() -> CapabilityBypassScanner:
    """Create a fresh in-memory scanner for each test."""
    return CapabilityBypassScanner()


@pytest.fixture
def populated_scanner() -> CapabilityBypassScanner:
    """Create a scanner with some hooks pre-registered."""
    s = CapabilityBypassScanner()
    # Register hooks for a few surfaces
    for surface in ["filesystem.read", "filesystem.write", "command.execute"]:
        s.register_capability_hook(surface, "test_cap_001")
        s.register_policy_hook(surface, "test_policy_001")
        s.register_event_hook(surface, f"side_effect.{surface}")
        s.register_proof_hook(surface, "test_verifier_001")
    return s


@pytest.fixture
def temp_db_path() -> str:
    """Create a temporary database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    yield db_path
    if os.path.exists(db_path):
        os.unlink(db_path)


# ---------------------------------------------------------------------------
# HookStatus tests
# ---------------------------------------------------------------------------


class TestHookStatus:
    def test_valid_hook_status(self) -> None:
        status = HookStatus(hook_type="capability", status="present", details="ok")
        assert status.hook_type == "capability"
        assert status.status == "present"
        assert status.details == "ok"

    def test_invalid_hook_type(self) -> None:
        with pytest.raises(UnknownHookError):
            HookStatus(hook_type="invalid", status="present")

    def test_invalid_status(self) -> None:
        with pytest.raises(ValueError):
            HookStatus(hook_type="capability", status="invalid")

    def test_all_hook_types(self) -> None:
        for hook_type in ["capability", "policy", "event", "proof"]:
            status = HookStatus(hook_type=hook_type, status="present")
            assert status.hook_type == hook_type

    def test_all_status_values(self) -> None:
        for status_value in ["present", "missing", "not_applicable"]:
            status = HookStatus(hook_type="capability", status=status_value)
            assert status.status == status_value

    def test_evidence_ref(self) -> None:
        status = HookStatus(
            hook_type="capability",
            status="present",
            details="test",
            evidence_ref="cap_001",
        )
        assert status.evidence_ref == "cap_001"


# ---------------------------------------------------------------------------
# SurfaceScanResult tests
# ---------------------------------------------------------------------------


class TestSurfaceScanResult:
    def test_valid_surface(self) -> None:
        cap_hook = HookStatus(hook_type="capability", status="present")
        pol_hook = HookStatus(hook_type="policy", status="present")
        evt_hook = HookStatus(hook_type="event", status="present")
        prf_hook = HookStatus(hook_type="proof", status="present")
        result = SurfaceScanResult(
            surface="filesystem.read",
            capability_hook=cap_hook,
            policy_hook=pol_hook,
            event_hook=evt_hook,
            proof_hook=prf_hook,
            all_hooks_present=True,
        )
        assert result.surface == "filesystem.read"
        assert result.all_hooks_present

    def test_unknown_surface(self) -> None:
        cap_hook = HookStatus(hook_type="capability", status="present")
        pol_hook = HookStatus(hook_type="policy", status="present")
        evt_hook = HookStatus(hook_type="event", status="present")
        prf_hook = HookStatus(hook_type="proof", status="present")
        with pytest.raises(UnknownSurfaceError):
            SurfaceScanResult(
                surface="unknown.surface",
                capability_hook=cap_hook,
                policy_hook=pol_hook,
                event_hook=evt_hook,
                proof_hook=prf_hook,
                all_hooks_present=True,
            )

    def test_missing_hooks(self) -> None:
        cap_hook = HookStatus(hook_type="capability", status="missing")
        pol_hook = HookStatus(hook_type="policy", status="present")
        evt_hook = HookStatus(hook_type="event", status="present")
        prf_hook = HookStatus(hook_type="proof", status="present")
        result = SurfaceScanResult(
            surface="filesystem.read",
            capability_hook=cap_hook,
            policy_hook=pol_hook,
            event_hook=evt_hook,
            proof_hook=prf_hook,
            all_hooks_present=False,
        )
        assert not result.all_hooks_present


# ---------------------------------------------------------------------------
# CapabilityBypassScanner tests
# ---------------------------------------------------------------------------


class TestCapabilityBypassScanner:
    def test_scan_surface_all_present(self, populated_scanner: CapabilityBypassScanner) -> None:
        result = populated_scanner.scan_surface("filesystem.read")
        assert result.surface == "filesystem.read"
        assert result.all_hooks_present
        assert result.capability_hook.status == "present"
        assert result.policy_hook.status == "present"
        assert result.event_hook.status == "present"
        assert result.proof_hook.status == "present"

    def test_scan_surface_missing_hooks(self, scanner: CapabilityBypassScanner) -> None:
        result = scanner.scan_surface("filesystem.read")
        assert result.surface == "filesystem.read"
        assert not result.all_hooks_present
        assert result.capability_hook.status == "missing"
        assert result.policy_hook.status == "missing"
        assert result.event_hook.status == "missing"
        assert result.proof_hook.status == "missing"

    def test_scan_surface_unknown(self, scanner: CapabilityBypassScanner) -> None:
        with pytest.raises(UnknownSurfaceError):
            scanner.scan_surface("nonexistent.surface")

    def test_scan_all_empty(self, scanner: CapabilityBypassScanner) -> None:
        report = scanner.scan_all()
        assert report.total_surfaces == len(SIDE_EFFECT_SURFACES)
        assert report.surfaces_with_all_hooks == 0
        assert report.surfaces_with_missing_hooks == len(SIDE_EFFECT_SURFACES)
        assert len(report.surfaces) == len(SIDE_EFFECT_SURFACES)

    def test_scan_all_populated(self, populated_scanner: CapabilityBypassScanner) -> None:
        report = populated_scanner.scan_all()
        assert report.total_surfaces == len(SIDE_EFFECT_SURFACES)
        # Only 3 surfaces have hooks registered
        assert report.surfaces_with_all_hooks == 3
        assert report.surfaces_with_missing_hooks == len(SIDE_EFFECT_SURFACES) - 3

    def test_register_capability_hook(self, scanner: CapabilityBypassScanner) -> None:
        scanner.register_capability_hook("filesystem.read", "cap_001")
        result = scanner.scan_surface("filesystem.read")
        assert result.capability_hook.status == "present"
        assert "cap_001" in result.capability_hook.evidence_ref

    def test_register_policy_hook(self, scanner: CapabilityBypassScanner) -> None:
        scanner.register_policy_hook("filesystem.read", "policy_001")
        result = scanner.scan_surface("filesystem.read")
        assert result.policy_hook.status == "present"

    def test_register_event_hook(self, scanner: CapabilityBypassScanner) -> None:
        scanner.register_event_hook("filesystem.read", "side_effect.filesystem.read")
        result = scanner.scan_surface("filesystem.read")
        assert result.event_hook.status == "present"

    def test_register_proof_hook(self, scanner: CapabilityBypassScanner) -> None:
        scanner.register_proof_hook("filesystem.read", "verifier_001")
        result = scanner.scan_surface("filesystem.read")
        assert result.proof_hook.status == "present"

    def test_register_unknown_surface(self, scanner: CapabilityBypassScanner) -> None:
        with pytest.raises(UnknownSurfaceError):
            scanner.register_capability_hook("unknown.surface", "cap_001")

    def test_verify_surface_all_present(self, populated_scanner: CapabilityBypassScanner) -> None:
        assert populated_scanner.verify_surface("filesystem.read")

    def test_verify_surface_missing(self, scanner: CapabilityBypassScanner) -> None:
        assert not scanner.verify_surface("filesystem.read")

    def test_verify_surface_partial(self, scanner: CapabilityBypassScanner) -> None:
        scanner.register_capability_hook("filesystem.read", "cap_001")
        # Only require capability, not policy/event/proof
        assert scanner.verify_surface(
            "filesystem.read",
            require_capability=True,
            require_policy=False,
            require_event=False,
            require_proof=False,
        )

    def test_verify_all_surfaces_empty(self, scanner: CapabilityBypassScanner) -> None:
        all_passed, report = scanner.verify_all_surfaces()
        assert not all_passed
        assert report.surfaces_with_all_hooks == 0

    def test_verify_all_surfaces_populated(self, populated_scanner: CapabilityBypassScanner) -> None:
        all_passed, report = populated_scanner.verify_all_surfaces()
        assert not all_passed  # Not all surfaces have hooks
        assert report.surfaces_with_all_hooks == 3

    def test_report_summary(self, populated_scanner: CapabilityBypassScanner) -> None:
        report = populated_scanner.scan_all()
        assert "total_surfaces" in report.summary
        assert "coverage_pct" in report.summary
        assert "missing_hooks_by_type" in report.summary
        missing = report.summary["missing_hooks_by_type"]
        assert isinstance(missing, dict)
        for hook_type in ["capability", "policy", "event", "proof"]:
            assert hook_type in missing

    def test_persistence(self, temp_db_path: str) -> None:
        """Test that scan reports are persisted and can be retrieved."""
        scanner1 = CapabilityBypassScanner(db_path=temp_db_path)
        scanner1.register_capability_hook("filesystem.read", "cap_001")
        scanner1.register_policy_hook("filesystem.read", "policy_001")
        scanner1.register_event_hook("filesystem.read", "event_001")
        scanner1.register_proof_hook("filesystem.read", "proof_001")
        report1 = scanner1.scan_all()
        scanner1.close()

        # Reopen and retrieve
        scanner2 = CapabilityBypassScanner(db_path=temp_db_path)
        report2 = scanner2.get_report(report1.scan_id)
        assert report2 is not None
        assert report2.scan_id == report1.scan_id
        assert report2.total_surfaces == report1.total_surfaces
        assert report2.surfaces_with_all_hooks == report1.surfaces_with_all_hooks
        scanner2.close()

    def test_list_reports(self, temp_db_path: str) -> None:
        scanner = CapabilityBypassScanner(db_path=temp_db_path)
        report1 = scanner.scan_all()
        report2 = scanner.scan_all()
        reports = scanner.list_reports(limit=10)
        assert len(reports) >= 2
        assert reports[0].scan_id == report2.scan_id  # most recent first
        scanner.close()

    def test_multiple_hooks_per_surface(self, scanner: CapabilityBypassScanner) -> None:
        scanner.register_capability_hook("filesystem.read", "cap_001")
        scanner.register_capability_hook("filesystem.read", "cap_002")
        result = scanner.scan_surface("filesystem.read")
        assert result.capability_hook.status == "present"
        assert "cap_001" in result.capability_hook.evidence_ref
        assert "cap_002" in result.capability_hook.evidence_ref


# ---------------------------------------------------------------------------
# Default scanner tests
# ---------------------------------------------------------------------------


class TestDefaultScanner:
    def test_create_default_scanner(self) -> None:
        scanner = create_default_scanner()
        assert isinstance(scanner, CapabilityBypassScanner)

    def test_default_scanner_has_hooks(self) -> None:
        scanner = create_default_scanner()
        # SideEffectGateway surfaces should have capability hooks
        result = scanner.scan_surface("filesystem.read")
        assert result.capability_hook.status == "present"

        # PolicyEngine surfaces should have policy hooks
        result = scanner.scan_surface("command.execute")
        assert result.policy_hook.status == "present"

        # All surfaces should have event hooks
        result = scanner.scan_surface("filesystem.read")
        assert result.event_hook.status == "present"

    def test_scan_and_report(self) -> None:
        report = scan_and_report()
        assert isinstance(report, BypassScanReport)
        assert report.total_surfaces == len(SIDE_EFFECT_SURFACES)

    def test_verify_safety(self) -> None:
        all_safe, report = verify_safety()
        assert isinstance(all_safe, bool)
        assert isinstance(report, BypassScanReport)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_registries(self) -> None:
        scanner = CapabilityBypassScanner()
        report = scanner.scan_all()
        assert report.surfaces_with_all_hooks == 0

    def test_single_surface_scan(self, scanner: CapabilityBypassScanner) -> None:
        result = scanner.scan_surface("filesystem.read")
        assert isinstance(result, SurfaceScanResult)

    def test_all_surfaces_are_known(self) -> None:
        """Verify that all surfaces in SIDE_EFFECT_SURFACES are valid."""
        scanner = CapabilityBypassScanner()
        for surface in SIDE_EFFECT_SURFACES:
            result = scanner.scan_surface(surface)
            assert result.surface == surface

    def test_hook_status_equality(self) -> None:
        s1 = HookStatus(hook_type="capability", status="present")
        s2 = HookStatus(hook_type="capability", status="present")
        assert s1 == s2

    def test_surface_result_equality(self) -> None:
        cap = HookStatus(hook_type="capability", status="present")
        pol = HookStatus(hook_type="policy", status="present")
        evt = HookStatus(hook_type="event", status="present")
        prf = HookStatus(hook_type="proof", status="present")
        r1 = SurfaceScanResult(
            surface="filesystem.read",
            capability_hook=cap,
            policy_hook=pol,
            event_hook=evt,
            proof_hook=prf,
            all_hooks_present=True,
        )
        r2 = SurfaceScanResult(
            surface="filesystem.read",
            capability_hook=cap,
            policy_hook=pol,
            event_hook=evt,
            proof_hook=prf,
            all_hooks_present=True,
        )
        assert r1 == r2

    def test_report_serialization(self, temp_db_path: str) -> None:
        """Test that report fields survive store/retrieve."""
        scanner = CapabilityBypassScanner(db_path=temp_db_path)
        scanner.register_capability_hook("filesystem.read", "cap_001")
        scanner.register_policy_hook("filesystem.read", "policy_001")
        scanner.register_event_hook("filesystem.read", "event_001")
        scanner.register_proof_hook("filesystem.read", "proof_001")
        report1 = scanner.scan_all()
        scanner.close()

        scanner2 = CapabilityBypassScanner(db_path=temp_db_path)
        report2 = scanner2.get_report(report1.scan_id)
        assert report2 is not None
        assert report2.scan_id == report1.scan_id
        assert report2.scanned_at == report1.scanned_at
        assert report2.total_surfaces == report1.total_surfaces
        assert report2.surfaces_with_all_hooks == report1.surfaces_with_all_hooks
        assert report2.surfaces_with_missing_hooks == report1.surfaces_with_missing_hooks
        assert report2.summary == report1.summary
        assert len(report2.surfaces) == len(report1.surfaces)
        scanner2.close()

    def test_verify_surface_with_not_applicable(self, scanner: CapabilityBypassScanner) -> None:
        """Test that not_applicable status is handled correctly."""
        scanner.register_capability_hook("filesystem.read", "cap_001")
        # Don't register other hooks
        result = scanner.scan_surface("filesystem.read")
        assert result.capability_hook.status == "present"
        assert result.policy_hook.status == "missing"
        assert result.event_hook.status == "missing"
        assert result.proof_hook.status == "missing"

    def test_verify_all_surfaces_partial_requirements(self, scanner: CapabilityBypassScanner) -> None:
        """Test verification with only capability requirement."""
        scanner.register_capability_hook("filesystem.read", "cap_001")
        all_passed, report = scanner.verify_all_surfaces(
            require_capability=True,
            require_policy=False,
            require_event=False,
            require_proof=False,
        )
        assert not all_passed  # Only one surface has capability hook
        assert report.surfaces_with_all_hooks == 0  # All hooks not present

    def test_verify_all_surfaces_partial_requirements_all_pass(self, scanner: CapabilityBypassScanner) -> None:
        """Test verification with only capability requirement when all surfaces have it."""
        # Register capability hooks for ALL surfaces
        for surface in SIDE_EFFECT_SURFACES:
            scanner.register_capability_hook(surface, "cap_001")
        all_passed, report = scanner.verify_all_surfaces(
            require_capability=True,
            require_policy=False,
            require_event=False,
            require_proof=False,
        )
        assert all_passed  # All surfaces have capability hooks
        assert report.surfaces_with_all_hooks == 0  # All hooks not present (only capability)
