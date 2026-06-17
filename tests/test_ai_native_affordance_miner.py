"""
Tests for the AffordanceMiner.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.affordance_miner import Affordance, AffordanceMiner


class TestAffordanceMiner(unittest.TestCase):
    """Test suite for AffordanceMiner."""

    def test_discover_python(self):
        """Miner discovers at least python affordance."""
        miner = AffordanceMiner()
        affordances = miner.discover()
        names = [a.name for a in affordances]
        assert "python" in names, f"Expected 'python' in affordances, got {names}"

    def test_discover_unittest(self):
        """Miner discovers unittest affordance."""
        miner = AffordanceMiner()
        affordances = miner.discover()
        names = [a.name for a in affordances]
        assert "unittest" in names, f"Expected 'unittest' in affordances, got {names}"

    def test_discover_with_root(self):
        """Miner discovers repo_tests when pyproject.toml or tests/ exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            # Create a tests directory
            (tmp_path / "tests").mkdir()
            miner = AffordanceMiner()
            affordances = miner.discover(root=tmp_path)
            names = [a.name for a in affordances]
            assert "repo_tests" in names, f"Expected 'repo_tests' in affordances, got {names}"

    def test_discover_with_pyproject(self):
        """Miner discovers repo_tests when pyproject.toml exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            # Create pyproject.toml
            (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
            miner = AffordanceMiner()
            affordances = miner.discover(root=tmp_path)
            names = [a.name for a in affordances]
            assert "repo_tests" in names, f"Expected 'repo_tests' in affordances, got {names}"

    def test_to_manifest_deterministic(self):
        """Manifest is deterministic enough for assertions."""
        miner = AffordanceMiner()
        affordances = miner.discover()
        manifest1 = miner.to_manifest(affordances)
        manifest2 = miner.to_manifest(affordances)
        # Same affordances should produce same manifest (sorted by name)
        assert manifest1["count"] == manifest2["count"]
        assert manifest1["affordances"] == manifest2["affordances"]

    def test_to_manifest_structure(self):
        """Manifest has expected keys."""
        miner = AffordanceMiner()
        affordances = miner.discover()
        manifest = miner.to_manifest(affordances)
        assert "affordances" in manifest
        assert "discovered_at" in manifest
        assert "count" in manifest
        assert manifest["count"] == len(manifest["affordances"])

    def test_affordance_fields(self):
        """Affordance has all required fields."""
        aff = Affordance(
            affordance_id="test-id",
            name="test",
            kind="executable",
            command="/usr/bin/test",
        )
        assert aff.affordance_id == "test-id"
        assert aff.name == "test"
        assert aff.kind == "executable"
        assert aff.command == "/usr/bin/test"
        assert aff.input_schema == {}
        assert aff.output_schema == {}
        assert aff.reliability == 0.0
        assert aff.cost == 0.0
        assert aff.risk == "low"
        assert aff.required_capabilities == ()
        assert aff.discovered_at == ""
        assert aff.metadata == {}

    def test_discover_no_network(self):
        """Miner does not use network (only shutil.which and pathlib)."""
        miner = AffordanceMiner()
        affordances = miner.discover()
        # Just ensure it runs without error
        assert len(affordances) >= 2  # at least python and unittest
