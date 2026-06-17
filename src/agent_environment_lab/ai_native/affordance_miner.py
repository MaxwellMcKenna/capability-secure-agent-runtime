"""
Affordance Miner: VM-facing capability discovery.

Discovers available affordances (capabilities) in the local environment
using shutil.which and pathlib. No network access.
"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Affordance:
    """A discovered capability affordance in the environment."""
    affordance_id: str
    name: str
    kind: str
    command: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    reliability: float = 0.0
    cost: float = 0.0
    risk: str = "low"
    required_capabilities: tuple[str, ...] = ()
    discovered_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class AffordanceMiner:
    """Discovers VM affordances using shutil.which and pathlib."""

    def discover(self, root: str | Path | None = None) -> list[Affordance]:
        """
        Discover affordances in the environment.

        Args:
            root: Optional root path to check for project files (e.g., pyproject.toml, tests/).

        Returns:
            A list of discovered Affordance objects.
        """
        affordances: list[Affordance] = []
        now = _now_iso()

        # 1. Python executable
        python_path = shutil.which("python")
        if python_path is None:
            python_path = shutil.which("python3")
        if python_path:
            affordances.append(Affordance(
                affordance_id=_generate_id(),
                name="python",
                kind="executable",
                command=python_path,
                input_schema={"type": "object", "properties": {"script": {"type": "string"}}},
                output_schema={"type": "object", "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}, "returncode": {"type": "integer"}}},
                reliability=0.95,
                cost=0.0,
                risk="low",
                required_capabilities=("execute",),
                discovered_at=now,
                metadata={"version": sys.version},
            ))

        # 2. Git executable if available
        git_path = shutil.which("git")
        if git_path:
            affordances.append(Affordance(
                affordance_id=_generate_id(),
                name="git",
                kind="executable",
                command=git_path,
                input_schema={"type": "object", "properties": {"args": {"type": "array", "items": {"type": "string"}}}},
                output_schema={"type": "object", "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}, "returncode": {"type": "integer"}}},
                reliability=0.9,
                cost=0.0,
                risk="low",
                required_capabilities=("execute",),
                discovered_at=now,
                metadata={},
            ))

        # 3. Unittest support (always available via Python stdlib)
        affordances.append(Affordance(
            affordance_id=_generate_id(),
            name="unittest",
            kind="framework",
            command="python -m unittest",
            input_schema={"type": "object", "properties": {"pattern": {"type": "string"}}},
            output_schema={"type": "object", "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}, "returncode": {"type": "integer"}}},
            reliability=0.95,
            cost=0.0,
            risk="low",
            required_capabilities=("execute",),
            discovered_at=now,
            metadata={},
        ))

        # 4. Node/npm if available
        node_path = shutil.which("node")
        npm_path = shutil.which("npm")
        if node_path:
            affordances.append(Affordance(
                affordance_id=_generate_id(),
                name="node",
                kind="executable",
                command=node_path,
                input_schema={"type": "object", "properties": {"script": {"type": "string"}}},
                output_schema={"type": "object", "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}, "returncode": {"type": "integer"}}},
                reliability=0.9,
                cost=0.0,
                risk="low",
                required_capabilities=("execute",),
                discovered_at=now,
                metadata={},
            ))
        if npm_path:
            affordances.append(Affordance(
                affordance_id=_generate_id(),
                name="npm",
                kind="executable",
                command=npm_path,
                input_schema={"type": "object", "properties": {"args": {"type": "array", "items": {"type": "string"}}}},
                output_schema={"type": "object", "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}, "returncode": {"type": "integer"}}},
                reliability=0.85,
                cost=0.0,
                risk="low",
                required_capabilities=("execute",),
                discovered_at=now,
                metadata={},
            ))

        # 5. Repo test affordance if pyproject.toml or tests/ exists
        if root is not None:
            root_path = Path(root).resolve()
            has_pyproject = (root_path / "pyproject.toml").exists()
            has_tests_dir = (root_path / "tests").is_dir()
            if has_pyproject or has_tests_dir:
                affordances.append(Affordance(
                    affordance_id=_generate_id(),
                    name="repo_tests",
                    kind="test_suite",
                    command="python -m pytest" if shutil.which("pytest") else "python -m unittest discover",
                    input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
                    output_schema={"type": "object", "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}, "returncode": {"type": "integer"}}},
                    reliability=0.8,
                    cost=0.0,
                    risk="low",
                    required_capabilities=("execute",),
                    discovered_at=now,
                    metadata={"has_pyproject": has_pyproject, "has_tests_dir": has_tests_dir},
                ))

        return affordances

    def to_manifest(self, affordances: list[Affordance]) -> dict[str, Any]:
        """
        Convert a list of Affordance objects to a deterministic manifest dict.

        Args:
            affordances: List of Affordance objects.

        Returns:
            A dict with keys: "affordances", "discovered_at", "count".
        """
        affordance_list = []
        for aff in affordances:
            aff_dict = asdict(aff)
            # Convert tuple to list for JSON serialization
            aff_dict["required_capabilities"] = list(aff_dict["required_capabilities"])
            affordance_list.append(aff_dict)

        # Sort by name for determinism
        affordance_list.sort(key=lambda x: x["name"])

        return {
            "affordances": affordance_list,
            "discovered_at": _now_iso(),
            "count": len(affordance_list),
        }
