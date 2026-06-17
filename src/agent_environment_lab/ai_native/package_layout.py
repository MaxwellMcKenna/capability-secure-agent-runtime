"""
Package layout: installable package metadata and service entrypoints.

Provides dataclasses for defining package metadata, service entrypoints,
and a registry for discovering and listing them. Supports the production
packaging wave by making the system deployable and operable.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Valid entrypoint types
VALID_ENTRYPOINT_TYPES = frozenset({
    "console_scripts",
    "gui_scripts",
    "ai_native.daemon",
    "ai_native.worker",
    "ai_native.verifier",
    "ai_native.instrument",
    "ai_native.contract",
    "ai_native.mesh",
    "ai_native.supervisor",
    "ai_native.scheduler",
    "ai_native.market",
    "ai_native.reputation",
    "ai_native.escrow",
    "ai_native.dispute",
    "ai_native.peer",
    "ai_native.router",
    "ai_native.sync",
    "ai_native.transfer",
    "ai_native.forge",
    "ai_native.evolution",
    "ai_native.memory",
    "ai_native.audit",
    "ai_native.governance",
    "ai_native.oldworld",
    "ai_native.device",
    "ai_native.sandbox",
    "ai_native.eval",
    "ai_native.constraint",
    "ai_native.commit",
    "ai_native.cost",
    "ai_native.risk",
    "ai_native.attention",
    "ai_native.capsule",
    "ai_native.intent",
    "ai_native.capability",
    "ai_native.agent",
    "ai_native.protocol",
    "ai_native.schema",
    "ai_native.migration",
    "ai_native.backup",
    "ai_native.restore",
    "ai_native.monitor",
    "ai_native.rotate",
    "ai_native.policy",
})

# Valid package name pattern (PEP 508)
_PACKAGE_NAME_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9._-]*[a-zA-Z0-9]$")

# Valid entrypoint name pattern
_ENTRYPOINT_NAME_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_.-]*$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PackageLayoutError(Exception):
    """Base exception for package layout errors."""
    pass


class InvalidPackageNameError(PackageLayoutError):
    """Raised when a package name is invalid."""

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        super().__init__(f"Invalid package name {name!r}: {reason}")


class InvalidEntrypointTypeError(PackageLayoutError):
    """Raised when an entrypoint type is invalid."""

    def __init__(self, entrypoint_type: str) -> None:
        self.entrypoint_type = entrypoint_type
        super().__init__(f"Invalid entrypoint type: {entrypoint_type!r}")


class InvalidEntrypointNameError(PackageLayoutError):
    """Raised when an entrypoint name is invalid."""

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        super().__init__(f"Invalid entrypoint name {name!r}: {reason}")


class DuplicateEntrypointError(PackageLayoutError):
    """Raised when a duplicate entrypoint is registered."""

    def __init__(self, name: str, entrypoint_type: str) -> None:
        self.name = name
        self.entrypoint_type = entrypoint_type
        super().__init__(
            f"Duplicate entrypoint {name!r} of type {entrypoint_type!r}"
        )


class EntrypointNotFoundError(PackageLayoutError):
    """Raised when an entrypoint is not found."""

    def __init__(self, name: str, entrypoint_type: str) -> None:
        self.name = name
        self.entrypoint_type = entrypoint_type
        super().__init__(
            f"Entrypoint {name!r} of type {entrypoint_type!r} not found"
        )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServiceEntrypoint:
    """A service entrypoint for an AI-native component.

    Attributes:
        name: The entrypoint name (e.g. 'ai-daemon', 'governance-cli').
        entrypoint_type: The type of entrypoint (e.g. 'console_scripts',
            'ai_native.daemon').
        module: The Python module path (e.g. 'agent_environment_lab.ai_native.daemon').
        function: The function name to call (e.g. 'main').
        description: Optional human-readable description.
        metadata: Optional arbitrary metadata dict.
    """

    name: str
    entrypoint_type: str
    module: str
    function: str
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate fields after initialization."""
        # Validate name
        if not self.name:
            raise InvalidEntrypointNameError(self.name, "name is empty")
        if not _ENTRYPOINT_NAME_PATTERN.match(self.name):
            raise InvalidEntrypointNameError(
                self.name,
                "must match pattern [a-zA-Z_][a-zA-Z0-9_.-]*",
            )

        # Validate entrypoint type
        if self.entrypoint_type not in VALID_ENTRYPOINT_TYPES:
            raise InvalidEntrypointTypeError(self.entrypoint_type)

        # Validate module
        if not self.module:
            raise PackageLayoutError("module must be non-empty")

        # Validate function
        if not self.function:
            raise PackageLayoutError("function must be non-empty")

    def to_entrypoint_string(self) -> str:
        """Return the setuptools entrypoint string (module:function)."""
        return f"{self.module}:{self.function}"

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "name": self.name,
            "entrypoint_type": self.entrypoint_type,
            "module": self.module,
            "function": self.function,
            "description": self.description,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ServiceEntrypoint:
        """Create a ServiceEntrypoint from a dict."""
        return cls(
            name=data["name"],
            entrypoint_type=data["entrypoint_type"],
            module=data["module"],
            function=data["function"],
            description=data.get("description", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class PackageMetadata:
    """Metadata for an installable AI-native package.

    Attributes:
        name: The package name (PEP 508 compliant).
        version: The package version string.
        description: Short description of the package.
        entrypoints: List of service entrypoints.
        dependencies: List of dependency strings (PEP 508).
        python_requires: Python version requirement string.
        metadata: Optional arbitrary metadata dict.
    """

    name: str
    version: str
    description: str = ""
    entrypoints: List[ServiceEntrypoint] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    python_requires: str = ">=3.10"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate fields after initialization."""
        # Validate package name
        if not self.name:
            raise InvalidPackageNameError(self.name, "name is empty")
        if not _PACKAGE_NAME_PATTERN.match(self.name):
            raise InvalidPackageNameError(
                self.name,
                "must match PEP 508 pattern [a-zA-Z][a-zA-Z0-9._-]*[a-zA-Z0-9]",
            )

        # Validate version
        if not self.version:
            raise PackageLayoutError("version must be non-empty")

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "entrypoints": [ep.to_dict() for ep in self.entrypoints],
            "dependencies": self.dependencies,
            "python_requires": self.python_requires,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PackageMetadata:
        """Create a PackageMetadata from a dict."""
        entrypoints = [
            ServiceEntrypoint.from_dict(ep)
            for ep in data.get("entrypoints", [])
        ]
        return cls(
            name=data["name"],
            version=data["version"],
            description=data.get("description", ""),
            entrypoints=entrypoints,
            dependencies=data.get("dependencies", []),
            python_requires=data.get("python_requires", ">=3.10"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# EntrypointRegistry
# ---------------------------------------------------------------------------


class EntrypointRegistry:
    """Registry for discovering and listing service entrypoints.

    Maintains an in-memory mapping of entrypoint type -> list of
    ServiceEntrypoint objects. Supports registration, lookup, and
    serialization/deserialization.
    """

    def __init__(self) -> None:
        self._entries: Dict[str, List[ServiceEntrypoint]] = {}

    def register(self, entrypoint: ServiceEntrypoint) -> None:
        """Register a service entrypoint.

        Args:
            entrypoint: The entrypoint to register.

        Raises:
            DuplicateEntrypointError: If an entrypoint with the same name
                and type already exists.
        """
        ep_type = entrypoint.entrypoint_type
        if ep_type not in self._entries:
            self._entries[ep_type] = []

        # Check for duplicates
        for existing in self._entries[ep_type]:
            if existing.name == entrypoint.name:
                raise DuplicateEntrypointError(entrypoint.name, ep_type)

        self._entries[ep_type].append(entrypoint)

    def unregister(self, name: str, entrypoint_type: str) -> None:
        """Unregister a service entrypoint.

        Args:
            name: The entrypoint name.
            entrypoint_type: The entrypoint type.

        Raises:
            EntrypointNotFoundError: If the entrypoint is not found.
        """
        if entrypoint_type not in self._entries:
            raise EntrypointNotFoundError(name, entrypoint_type)

        for i, ep in enumerate(self._entries[entrypoint_type]):
            if ep.name == name:
                self._entries[entrypoint_type].pop(i)
                if not self._entries[entrypoint_type]:
                    del self._entries[entrypoint_type]
                return

        raise EntrypointNotFoundError(name, entrypoint_type)

    def get(self, name: str, entrypoint_type: str) -> ServiceEntrypoint:
        """Get a specific entrypoint by name and type.

        Args:
            name: The entrypoint name.
            entrypoint_type: The entrypoint type.

        Returns:
            The matching ServiceEntrypoint.

        Raises:
            EntrypointNotFoundError: If the entrypoint is not found.
        """
        if entrypoint_type not in self._entries:
            raise EntrypointNotFoundError(name, entrypoint_type)

        for ep in self._entries[entrypoint_type]:
            if ep.name == name:
                return ep

        raise EntrypointNotFoundError(name, entrypoint_type)

    def list_by_type(self, entrypoint_type: str) -> List[ServiceEntrypoint]:
        """List all entrypoints of a given type.

        Args:
            entrypoint_type: The entrypoint type to filter by.

        Returns:
            A list of matching ServiceEntrypoint objects (empty if none).
        """
        return list(self._entries.get(entrypoint_type, []))

    def list_all(self) -> Dict[str, List[ServiceEntrypoint]]:
        """List all entrypoints grouped by type.

        Returns:
            A dict mapping entrypoint type to list of ServiceEntrypoint.
        """
        return {
            ep_type: list(eps)
            for ep_type, eps in self._entries.items()
        }

    def count(self) -> int:
        """Return the total number of registered entrypoints."""
        return sum(len(eps) for eps in self._entries.values())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the registry to a JSON-serializable dict."""
        return {
            "entries": {
                ep_type: [ep.to_dict() for ep in eps]
                for ep_type, eps in self._entries.items()
            }
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EntrypointRegistry:
        """Create an EntrypointRegistry from a dict."""
        registry = cls()
        for ep_type, eps_data in data.get("entries", {}).items():
            for ep_data in eps_data:
                registry.register(ServiceEntrypoint.from_dict(ep_data))
        return registry

    def to_json(self, indent: int = 2) -> str:
        """Serialize the registry to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> EntrypointRegistry:
        """Create an EntrypointRegistry from a JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        """Save the registry to a JSON file.

        Args:
            path: The file path to save to.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EntrypointRegistry:
        """Load a registry from a JSON file.

        Args:
            path: The file path to load from.

        Returns:
            An EntrypointRegistry instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# PackageLayout
# ---------------------------------------------------------------------------


class PackageLayout:
    """Represents the layout of an installable AI-native package.

    Combines PackageMetadata with an EntrypointRegistry and provides
    methods for generating setuptools-compatible configuration.
    """

    def __init__(
        self,
        metadata: PackageMetadata,
        registry: Optional[EntrypointRegistry] = None,
    ) -> None:
        self._metadata = metadata
        self._registry = registry or EntrypointRegistry()

        # Register entrypoints from metadata
        for ep in metadata.entrypoints:
            try:
                self._registry.register(ep)
            except DuplicateEntrypointError:
                pass  # Already registered

    @property
    def metadata(self) -> PackageMetadata:
        return self._metadata

    @property
    def registry(self) -> EntrypointRegistry:
        return self._registry

    def to_setup_kwargs(self) -> Dict[str, Any]:
        """Generate keyword arguments for setuptools.setup().

        Returns a dict suitable for unpacking into setup().
        """
        entry_points: Dict[str, List[str]] = {}
        for ep_type, eps in self._registry.list_all().items():
            entry_points[ep_type] = [
                f"{ep.name}={ep.to_entrypoint_string()}"
                for ep in eps
            ]

        return {
            "name": self._metadata.name,
            "version": self._metadata.version,
            "description": self._metadata.description,
            "entry_points": entry_points,
            "install_requires": self._metadata.dependencies,
            "python_requires": self._metadata.python_requires,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "metadata": self._metadata.to_dict(),
            "registry": self._registry.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PackageLayout:
        """Create a PackageLayout from a dict."""
        metadata = PackageMetadata.from_dict(data["metadata"])
        registry = EntrypointRegistry.from_dict(data.get("registry", {"entries": {}}))
        return cls(metadata=metadata, registry=registry)

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> PackageLayout:
        """Create a PackageLayout from a JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        """Save to a JSON file.

        Args:
            path: The file path to save to.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PackageLayout:
        """Load from a JSON file.

        Args:
            path: The file path to load from.

        Returns:
            A PackageLayout instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Default entrypoints
# ---------------------------------------------------------------------------


def default_entrypoints() -> List[ServiceEntrypoint]:
    """Return the default set of AI-native service entrypoints."""
    return [
        ServiceEntrypoint(
            name="ai-daemon",
            entrypoint_type="console_scripts",
            module="agent_environment_lab.ai_native.daemon",
            function="main",
            description="AI-native daemon entrypoint",
        ),
        ServiceEntrypoint(
            name="ai-governance",
            entrypoint_type="console_scripts",
            module="agent_environment_lab.ai_native.governance_cli",
            function="main",
            description="AI-native governance CLI entrypoint",
        ),
        ServiceEntrypoint(
            name="ai-daemon-http",
            entrypoint_type="ai_native.daemon",
            module="agent_environment_lab.ai_native.daemon_http",
            function="AIDaemonHTTPServer",
            description="AI-native daemon HTTP server",
        ),
        ServiceEntrypoint(
            name="ai-supervisor",
            entrypoint_type="ai_native.supervisor",
            module="agent_environment_lab.ai_native.supervisor",
            function="Supervisor",
            description="AI-native supervisor worker",
        ),
        ServiceEntrypoint(
            name="ai-verifier-mesh",
            entrypoint_type="ai_native.verifier",
            module="agent_environment_lab.ai_native.verifier_mesh",
            function="VerifierMesh",
            description="AI-native verifier mesh",
        ),
        ServiceEntrypoint(
            name="ai-market",
            entrypoint_type="ai_native.market",
            module="agent_environment_lab.ai_native.market",
            function="AgentMarket",
            description="AI-native agent market",
        ),
        ServiceEntrypoint(
            name="ai-escrow",
            entrypoint_type="ai_native.escrow",
            module="agent_environment_lab.ai_native.escrow",
            function="EscrowLedger",
            description="AI-native escrow ledger",
        ),
        ServiceEntrypoint(
            name="ai-dispute",
            entrypoint_type="ai_native.dispute",
            module="agent_environment_lab.ai_native.dispute",
            function="DisputeResolver",
            description="AI-native dispute resolver",
        ),
        ServiceEntrypoint(
            name="ai-peer-discovery",
            entrypoint_type="ai_native.peer",
            module="agent_environment_lab.ai_native.peer_discovery",
            function="PeerRegistry",
            description="AI-native peer discovery",
        ),
        ServiceEntrypoint(
            name="ai-mesh-router",
            entrypoint_type="ai_native.router",
            module="agent_environment_lab.ai_native.mesh_router",
            function="MeshRouter",
            description="AI-native mesh router",
        ),
        ServiceEntrypoint(
            name="ai-attention-scheduler",
            entrypoint_type="ai_native.scheduler",
            module="agent_environment_lab.ai_native.attention_scheduler",
            function="AttentionScheduler",
            description="AI-native attention scheduler",
        ),
        ServiceEntrypoint(
            name="ai-instrument-forge",
            entrypoint_type="ai_native.forge",
            module="agent_environment_lab.ai_native.instrument_forge",
            function="InstrumentForge",
            description="AI-native instrument forge",
        ),
        ServiceEntrypoint(
            name="ai-evolution-engine",
            entrypoint_type="ai_native.evolution",
            module="agent_environment_lab.ai_native.instrument_evolution",
            function="EvolutionEngine",
            description="AI-native evolution engine",
        ),
        ServiceEntrypoint(
            name="ai-capsule-transfer",
            entrypoint_type="ai_native.transfer",
            module="agent_environment_lab.ai_native.capsule_transfer",
            function="CapsuleTransferService",
            description="AI-native capsule transfer service",
        ),
        ServiceEntrypoint(
            name="ai-capsule-sync",
            entrypoint_type="ai_native.sync",
            module="agent_environment_lab.ai_native.capsule_sync",
            function="CapsuleSyncJournal",
            description="AI-native capsule sync journal",
        ),
        ServiceEntrypoint(
            name="ai-commit-protocol",
            entrypoint_type="ai_native.commit",
            module="agent_environment_lab.ai_native.commit_protocol",
            function="CommitProtocol",
            description="AI-native commit protocol",
        ),
        ServiceEntrypoint(
            name="ai-constraint-field",
            entrypoint_type="ai_native.constraint",
            module="agent_environment_lab.ai_native.constraint_field",
            function="ConstraintField",
            description="AI-native constraint field",
        ),
        ServiceEntrypoint(
            name="ai-cost-model",
            entrypoint_type="ai_native.cost",
            module="agent_environment_lab.ai_native.cost_model",
            function="CostModel",
            description="AI-native cost model",
        ),
        ServiceEntrypoint(
            name="ai-reputation-ledger",
            entrypoint_type="ai_native.reputation",
            module="agent_environment_lab.ai_native.reputation",
            function="ReputationLedger",
            description="AI-native reputation ledger",
        ),
        ServiceEntrypoint(
            name="ai-market-clearing",
            entrypoint_type="ai_native.market",
            module="agent_environment_lab.ai_native.market_clearing",
            function="MarketClearingEngine",
            description="AI-native market clearing engine",
        ),
        ServiceEntrypoint(
            name="ai-memory-miner",
            entrypoint_type="ai_native.memory",
            module="agent_environment_lab.ai_native.causal_memory_miner",
            function="CausalMemoryMiner",
            description="AI-native causal memory miner",
        ),
        ServiceEntrypoint(
            name="ai-authority-audit",
            entrypoint_type="ai_native.audit",
            module="agent_environment_lab.ai_native.authority_audit",
            function="audit_wallet",
            description="AI-native authority audit",
        ),
        ServiceEntrypoint(
            name="ai-oldworld-filesystem",
            entrypoint_type="ai_native.oldworld",
            module="agent_environment_lab.ai_native.oldworld_filesystem",
            function="OldworldFilesystem",
            description="AI-native oldworld filesystem adapter",
        ),
        ServiceEntrypoint(
            name="ai-oldworld-git",
            entrypoint_type="ai_native.oldworld",
            module="agent_environment_lab.ai_native.oldworld_git",
            function="OldworldGit",
            description="AI-native oldworld git adapter",
        ),
        ServiceEntrypoint(
            name="ai-device-bus",
            entrypoint_type="ai_native.device",
            module="agent_environment_lab.ai_native.device_bus",
            function="DeviceBus",
            description="AI-native device bus",
        ),
        ServiceEntrypoint(
            name="ai-command-sandbox",
            entrypoint_type="ai_native.sandbox",
            module="agent_environment_lab.ai_native.command_sandbox",
            function="CommandSandbox",
            description="AI-native command sandbox",
        ),
        ServiceEntrypoint(
            name="ai-eval-harness",
            entrypoint_type="ai_native.eval",
            module="agent_environment_lab.ai_native.eval_harness",
            function="EvalHarness",
            description="AI-native eval harness",
        ),
        ServiceEntrypoint(
            name="ai-capability-graph",
            entrypoint_type="ai_native.capability",
            module="agent_environment_lab.ai_native.capability_graph",
            function="CapabilityGraph",
            description="AI-native capability graph",
        ),
        ServiceEntrypoint(
            name="ai-migration-runner",
            entrypoint_type="ai_native.migration",
            module="agent_environment_lab.ai_native.migrations",
            function="MigrationRunner",
            description="AI-native migration runner",
        ),
    ]


def default_package_layout() -> PackageLayout:
    """Return the default PackageLayout for the AI-native substrate."""
    metadata = PackageMetadata(
        name="agent-environment-lab",
        version="1.0.0",
        description="AI-native computer primitives for the agent-environment-lab",
        entrypoints=default_entrypoints(),
        dependencies=[],
        python_requires=">=3.10",
        metadata={
            "author": "AI-native Substrate Team",
            "license": "MIT",
            "homepage": "https://github.com/agent-environment-lab/ai-native",
        },
    )
    return PackageLayout(metadata=metadata)
