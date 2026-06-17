#!/usr/bin/env python3
"""
Tests for the AI-native mesh demo.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

# Ensure the src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from run_ai_native_mesh_demo import run_demo, main


def test_run_demo_returns_summary() -> None:
    """Test that run_demo returns a summary dict with expected keys."""
    summary = run_demo()
    assert isinstance(summary, dict)
    assert "steps" in summary
    assert "contract_completed" in summary
    assert "provider_reputation" in summary
    assert "instrument_registered" in summary
    assert "capsule_transferred" in summary


def test_run_demo_contract_completed() -> None:
    """Test that the contract/bid is completed."""
    summary = run_demo()
    assert summary["contract_completed"] is True


def test_run_demo_provider_reputation_positive() -> None:
    """Test that provider reputation is greater than 0."""
    summary = run_demo()
    assert summary["provider_reputation"] > 0


def test_run_demo_instrument_registered() -> None:
    """Test that an instrument was registered."""
    summary = run_demo()
    assert summary["instrument_registered"] is True


def test_run_demo_capsule_transferred() -> None:
    """Test that capsule transfer happened."""
    summary = run_demo()
    assert summary["capsule_transferred"] is True


def test_main_returns_zero() -> None:
    """Test that main() returns 0 on success."""
    ret = main()
    assert ret == 0


def test_main_returns_nonzero_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that main() returns 1 when run_demo raises an exception."""
    def failing_run_demo() -> dict[str, Any]:
        raise RuntimeError("Simulated failure")

    monkeypatch.setattr("run_ai_native_mesh_demo.run_demo", failing_run_demo)
    ret = main()
    assert ret == 1
