"""
Affordance extraction model for old-world dissolution adapters (DS-351).

Represents old-world actions as typed affordances with inputs, outputs,
authority, side effects, proof, and rollback. Extracts affordance specs from
OldworldFilesystem, OldworldGit, and CommandSandbox adapters.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AffordanceExtractionError(Exception):
    """Base exception for affordance extraction errors."""
    pass


class InvalidAffordanceSpecError(AffordanceExtractionError):
    """Raised when an affordance spec is invalid."""
    pass


class AffordanceRunError(AffordanceExtractionError):
    """Raised during affordance run execution."""
    pass


class InvalidStateTransitionError(AffordanceRunError):
    """Raised when an invalid state transition is attempted."""
    pass


class AffordanceRunNotFoundError(AffordanceExtractionError):
    """Raised when a run is not found."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AffordanceRunState(Enum):
    """States of an affordance run."""
    PENDING = "pending"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLING_BACK = "rolling_back"
    ROLLED_BACK = "rolled_back"


_VALID_RUN_TRANSITIONS: dict[AffordanceRunState, set[AffordanceRunState]] = {
    AffordanceRunState.PENDING: {AffordanceRunState.EXECUTING},
    AffordanceRunState.EXECUTING: {AffordanceRunState.COMPLETED, AffordanceRunState.FAILED},
    AffordanceRunState.COMPLETED: {AffordanceRunState.ROLLING_BACK},
    AffordanceRunState.FAILED: set(),
    AffordanceRunState.ROLLING_BACK: {AffordanceRunState.ROLLED_BACK},
    AffordanceRunState.ROLLED_BACK: set(),
}


# ---------------------------------------------------------------------------
# Affordance component dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AffordanceInput:
    """Specification of inputs required by an affordance."""
    description: str = ""
    schema: dict[str, Any] = field(default_factory=dict)


@dataclass
class AffordanceOutput:
    """Specification of outputs produced by an affordance."""
    description: str = ""
    schema: dict[str, Any] = field(default_factory=dict)


@dataclass
class AffordanceAuthority:
    """Required authority (capability grants) for an affordance."""
    required_capabilities: list[dict[str, str]] = field(default_factory=list)
    grant_ref_required: bool = True


@dataclass
class AffordanceSideEffect:
    """Describes a side effect of an affordance."""
    kind: str = ""
    classification: str = ""  # read, write, network, compute, device
    description: str = ""


@dataclass
class AffordanceProof:
    """Specification of proof required for an affordance."""
    verifier_id: str = ""
    required_evidence_schema: dict[str, Any] = field(default_factory=dict)
    confidence_threshold: float = 0.8


@dataclass
class AffordanceRollback:
    """Specification of rollback action for an affordance."""
    action_kind: str = ""
    params_schema: dict[str, Any] = field(default_factory=dict)
    idempotent: bool = True


# ---------------------------------------------------------------------------
# AffordanceSpec
# ---------------------------------------------------------------------------


@dataclass
class AffordanceSpec:
    """Full definition of an old-world affordance."""
    spec_id: str
    name: str
    kind: str  # e.g., "filesystem_read", "git_log", "command_execute"
    input_spec: AffordanceInput = field(default_factory=AffordanceInput)
    output_spec: AffordanceOutput = field(default_factory=AffordanceOutput)
    authority: AffordanceAuthority = field(default_factory=AffordanceAuthority)
    side_effects: list[AffordanceSideEffect] = field(default_factory=list)
    proofs: list[AffordanceProof] = field(default_factory=list)
    rollback: AffordanceRollback = field(default_factory=AffordanceRollback)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.spec_id:
            self.spec_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
            self.updated_at = self.created_at
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        d = asdict(self)
        # Convert nested dataclasses to dicts (they are already dicts in asdict)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AffordanceSpec:
        """Deserialize from a dict."""
        input_spec = AffordanceInput(**data.get("input_spec", {}))
        output_spec = AffordanceOutput(**data.get("output_spec", {}))
        authority = AffordanceAuthority(**data.get("authority", {}))
        side_effects = [
            AffordanceSideEffect(**se) for se in data.get("side_effects", [])
        ]
        proofs = [AffordanceProof(**p) for p in data.get("proofs", [])]
        rollback = AffordanceRollback(**data.get("rollback", {}))

        return cls(
            spec_id=data.get("spec_id", ""),
            name=data.get("name", ""),
            kind=data.get("kind", ""),
            input_spec=input_spec,
            output_spec=output_spec,
            authority=authority,
            side_effects=side_effects,
            proofs=proofs,
            rollback=rollback,
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> AffordanceSpec:
        """Deserialize from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def validate(self) -> None:
        """Validate the spec, raising InvalidAffordanceSpecError if invalid."""
        if not self.name:
            raise InvalidAffordanceSpecError("name is required")
        if not self.kind:
            raise InvalidAffordanceSpecError("kind is required")
        if not self.spec_id:
            raise InvalidAffordanceSpecError("spec_id is required")


# ---------------------------------------------------------------------------
# AffordanceRun
# ---------------------------------------------------------------------------


@dataclass
class AffordanceRun:
    """Execution run of an affordance, tracked with state transitions."""
    run_id: str
    spec_id: str
    state: str = AffordanceRunState.PENDING.value
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    authority_check_passed: Optional[bool] = None
    proofs_results: list[dict[str, Any]] = field(default_factory=list)
    side_effect_log: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    started_at: str = ""
    finished_at: str = ""

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = _generate_id()

    def _transition(self, new_state: AffordanceRunState) -> None:
        current = AffordanceRunState(self.state)
        if new_state not in _VALID_RUN_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )
        self.state = new_state.value

    def start(self) -> None:
        """Begin execution (PENDING -> EXECUTING)."""
        self._transition(AffordanceRunState.EXECUTING)
        self.started_at = _now_iso()

    def complete(self, outputs: dict[str, Any]) -> None:
        """Finish successfully (EXECUTING -> COMPLETED)."""
        self._transition(AffordanceRunState.COMPLETED)
        self.outputs = outputs
        self.finished_at = _now_iso()

    def fail(self, error: str) -> None:
        """Mark as failed (EXECUTING -> FAILED)."""
        self._transition(AffordanceRunState.FAILED)
        self.error = error
        self.finished_at = _now_iso()

    def start_rollback(self) -> None:
        """Begin rollback (COMPLETED -> ROLLING_BACK)."""
        self._transition(AffordanceRunState.ROLLING_BACK)

    def complete_rollback(self) -> None:
        """Finish rollback (ROLLING_BACK -> ROLLED_BACK)."""
        self._transition(AffordanceRunState.ROLLED_BACK)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AffordanceRun:
        return cls(
            run_id=data.get("run_id", ""),
            spec_id=data.get("spec_id", ""),
            state=data.get("state", AffordanceRunState.PENDING.value),
            inputs=data.get("inputs", {}),
            outputs=data.get("outputs", {}),
            authority_check_passed=data.get("authority_check_passed"),
            proofs_results=data.get("proofs_results", []),
            side_effect_log=data.get("side_effect_log", []),
            error=data.get("error"),
            started_at=data.get("started_at", ""),
            finished_at=data.get("finished_at", ""),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> AffordanceRun:
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# AffordanceExtractionModel
# ---------------------------------------------------------------------------


class AffordanceExtractionModel:
    """
    Extracts typed affordance specs from old-world adapters.

    Supports OldworldFilesystem, OldworldGit, and CommandSandbox adapters.
    """

    def extract_filesystem(self, adapter: Any) -> list[AffordanceSpec]:
        """
        Extract affordances from an OldworldFilesystem adapter.

        Expected adapter interface (implementation not enforced here):
        - read_text(path: str, max_bytes: int|None) -> str
        - scan(pattern: str, max_files: int|None) -> FileScanResult
        - stat(path: str) -> FileObject
        """
        specs: list[AffordanceSpec] = []

        # read_file
        specs.append(AffordanceSpec(
            spec_id="fs-read_file",
            name="Read file",
            kind="filesystem_read",
            input_spec=AffordanceInput(
                description="Path to file and optional max_bytes",
                schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "max_bytes": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            ),
            output_spec=AffordanceOutput(
                description="File contents as string",
                schema={"type": "string"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "filesystem", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="filesystem_read",
                    classification="read",
                    description="Reads file from disk",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        # list_directory
        specs.append(AffordanceSpec(
            spec_id="fs-list_dir",
            name="List directory",
            kind="filesystem_list",
            input_spec=AffordanceInput(
                description="Glob pattern and max files",
                schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "default": "**/*"},
                        "max_files": {"type": "integer"},
                    },
                },
            ),
            output_spec=AffordanceOutput(
                description="List of file objects",
                schema={"type": "array"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "filesystem", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="filesystem_read",
                    classification="read",
                    description="Enumerates directory contents",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        # stat_file
        specs.append(AffordanceSpec(
            spec_id="fs-stat",
            name="Get file stat",
            kind="filesystem_stat",
            input_spec=AffordanceInput(
                description="Path to file or directory",
                schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                },
            ),
            output_spec=AffordanceOutput(
                description="File metadata",
                schema={"type": "object"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "filesystem", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="filesystem_read",
                    classification="read",
                    description="Reads file stat",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        return specs

    def extract_git(self, adapter: Any) -> list[AffordanceSpec]:
        """
        Extract affordances from an OldworldGit adapter.

        Expected adapter interface:
        - status() -> GitStatus
        - diff_stat(base: str) -> GitDiffSummary
        - log(limit: int) -> list[str]
        - current_branch() -> Optional[str]
        - run_readonly(args: Sequence[str]) -> CompletedProcess
        """
        specs: list[AffordanceSpec] = []

        # git_status
        specs.append(AffordanceSpec(
            spec_id="git-status",
            name="Git status",
            kind="git_status",
            input_spec=AffordanceInput(
                description="No inputs",
                schema={"type": "object", "properties": {}},
            ),
            output_spec=AffordanceOutput(
                description="GitStatus dataclass",
                schema={"type": "object"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "git", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="git_read",
                    classification="read",
                    description="Reads working tree status",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        # git_log
        specs.append(AffordanceSpec(
            spec_id="git-log",
            name="Git log",
            kind="git_log",
            input_spec=AffordanceInput(
                description="Limit (optional)",
                schema={
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "default": 10},
                    },
                },
            ),
            output_spec=AffordanceOutput(
                description="List of commit messages",
                schema={"type": "array", "items": {"type": "string"}},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "git", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="git_read",
                    classification="read",
                    description="Reads commit history",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        # git_diff
        specs.append(AffordanceSpec(
            spec_id="git-diff",
            name="Git diff stat",
            kind="git_diff",
            input_spec=AffordanceInput(
                description="Base ref (optional)",
                schema={
                    "type": "object",
                    "properties": {
                        "base": {"type": "string", "default": "HEAD"},
                    },
                },
            ),
            output_spec=AffordanceOutput(
                description="DiffSummary",
                schema={"type": "object"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "git", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="git_read",
                    classification="read",
                    description="Computes diff stat",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        # git_run_readonly
        specs.append(AffordanceSpec(
            spec_id="git-run_readonly",
            name="Git readonly command",
            kind="git_run_readonly",
            input_spec=AffordanceInput(
                description="Git arguments (subcommand)",
                schema={
                    "type": "object",
                    "properties": {
                        "args": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["args"],
                },
            ),
            output_spec=AffordanceOutput(
                description="Command output",
                schema={"type": "object"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "git", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="git_read",
                    classification="read",
                    description="Runs a readonly git command",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        return specs

    def extract_command(self, adapter: Any) -> list[AffordanceSpec]:
        """
        Extract affordances from a CommandSandbox adapter.

        Expected adapter interface:
        - run(argv, *, timeout, grant_id) -> CommandResult
        - check(argv) -> CommandResult
        """
        specs: list[AffordanceSpec] = []

        # execute_command
        specs.append(AffordanceSpec(
            spec_id="cmd-execute",
            name="Execute command",
            kind="command_execute",
            input_spec=AffordanceInput(
                description="Command argv and optional timeout, grant_id",
                schema={
                    "type": "object",
                    "properties": {
                        "argv": {"type": "array", "items": {"type": "string"}},
                        "timeout": {"type": "number"},
                        "grant_id": {"type": "string"},
                    },
                    "required": ["argv"],
                },
            ),
            output_spec=AffordanceOutput(
                description="CommandResult",
                schema={"type": "object"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "command", "action": "execute"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="command_execution",
                    classification="compute",
                    description="Runs a shell command",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="unknown",
                params_schema={},
                idempotent=False,
            ),
        ))

        # check_command
        specs.append(AffordanceSpec(
            spec_id="cmd-check",
            name="Check command",
            kind="command_check",
            input_spec=AffordanceInput(
                description="Command argv",
                schema={
                    "type": "object",
                    "properties": {
                        "argv": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["argv"],
                },
            ),
            output_spec=AffordanceOutput(
                description="CommandResult (blocked/allowed)",
                schema={"type": "object"},
            ),
            authority=AffordanceAuthority(
                required_capabilities=[
                    {"kind": "command", "action": "read"},
                ],
                grant_ref_required=True,
            ),
            side_effects=[
                AffordanceSideEffect(
                    kind="command_validation",
                    classification="read",
                    description="Checks if command would be allowed",
                ),
            ],
            proofs=[],
            rollback=AffordanceRollback(
                action_kind="noop",
                params_schema={},
                idempotent=True,
            ),
        ))

        return specs

    def extract(self, adapter: Any) -> list[AffordanceSpec]:
        """
        Extract affordances from any supported adapter.

        Dispatches based on the adapter type.
        """
        # Defer imports to avoid hard dependencies at module level
        from agent_environment_lab.ai_native.oldworld_filesystem import (
            OldworldFilesystem,
        )
        from agent_environment_lab.ai_native.oldworld_git import (
            OldworldGit,
        )
        from agent_environment_lab.ai_native.command_sandbox import (
            CommandSandbox,
        )

        if isinstance(adapter, OldworldFilesystem):
            return self.extract_filesystem(adapter)
        elif isinstance(adapter, OldworldGit):
            return self.extract_git(adapter)
        elif isinstance(adapter, CommandSandbox):
            return self.extract_command(adapter)
        else:
            raise AffordanceExtractionError(
                f"Unsupported adapter type: {type(adapter)}"
            )


__all__ = [
    "AffordanceExtractionError",
    "InvalidAffordanceSpecError",
    "AffordanceRunError",
    "InvalidStateTransitionError",
    "AffordanceRunNotFoundError",
    "AffordanceRunState",
    "AffordanceInput",
    "AffordanceOutput",
    "AffordanceAuthority",
    "AffordanceSideEffect",
    "AffordanceProof",
    "AffordanceRollback",
    "AffordanceSpec",
    "AffordanceRun",
    "AffordanceExtractionModel",
]
