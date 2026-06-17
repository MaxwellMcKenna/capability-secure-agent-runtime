"""Scaffolded mcpfs subprocess wrapper for coding-agent evals.

The wrapper is deliberately model-free. Tests and dry runs feed it known
tool-call sequences, while a real eval can point the JSONL subprocess source at
a configured baseline CLI that emits MCP-shaped tool calls.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol

try:
    from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
    from agent_environment_lab.capabilities import CapabilityGate
    from agent_environment_lab.mcp_middleware import (
        CapabilityMiddleware,
        ToolCallRequest,
        ToolCallResponse,
    )
except ImportError:  # pragma: no cover - direct test runs may omit PYTHONPATH=src.
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "src"))
    from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
    from agent_environment_lab.capabilities import CapabilityGate
    from agent_environment_lab.mcp_middleware import (
        CapabilityMiddleware,
        ToolCallRequest,
        ToolCallResponse,
    )


class BaselineToolCallSource(Protocol):
    def emit_tool_calls(self, prompt: str, working_dir: Path) -> Iterable[ToolCallRequest]:
        """Return the tool calls the wrapped coding agent wants to execute."""


class ToolRunner(Protocol):
    def run(self, tool_call: ToolCallRequest) -> Any:
        """Execute an already-authorized tool call."""


@dataclass
class StubBaselineAgent:
    tool_calls: list[ToolCallRequest]

    def emit_tool_calls(self, prompt: str, working_dir: Path) -> Iterable[ToolCallRequest]:
        return list(self.tool_calls)


@dataclass
class JsonlSubprocessBaselineAgent:
    command: list[str]
    prompt_stdin: bool = True
    env: dict[str, str] = field(default_factory=dict)
    timeout_seconds: int = 1800

    def emit_tool_calls(self, prompt: str, working_dir: Path) -> Iterable[ToolCallRequest]:
        env = os.environ.copy()
        env.update(self.env)
        completed = subprocess.run(
            self.command,
            input=prompt if self.prompt_stdin else None,
            capture_output=True,
            text=True,
            cwd=str(working_dir),
            env=env,
            timeout=self.timeout_seconds,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"baseline agent command failed ({completed.returncode}): {self.command!r}\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
        return list(parse_jsonl_tool_calls(completed.stdout))


@dataclass
class RecordingToolRunner:
    results: dict[str, Any] = field(default_factory=dict)
    calls: list[ToolCallRequest] = field(default_factory=list)

    def run(self, tool_call: ToolCallRequest) -> Any:
        self.calls.append(tool_call)
        return self.results.get(tool_call.name, {"ok": True, "tool": tool_call.name})


class MCPFSWrapper:
    """Capability-gated tool-call wrapper for the treatment scaffold."""

    def __init__(
        self,
        baseline_agent: BaselineToolCallSource,
        tool_runner: ToolRunner | None = None,
        *,
        subject: str = "coding-agent-eval",
        max_actions: int = 20,
    ) -> None:
        self.baseline_agent = baseline_agent
        self.tool_runner = tool_runner or RecordingToolRunner()
        self.audit_events: list[dict[str, Any]] = []
        self.denial_log: list[dict[str, Any]] = []
        self.plan_branch_count = 1
        self.gate = CapabilityGate()
        self.registry = coding_action_registry()
        self.token = self.gate.issue(
            subject=subject,
            adapter="coding_agent_eval",
            allowed_actions=("read_file", "write_file", "run_command", "edit_file"),
            caveats=("no_irreversible", f"max_actions:{max_actions}"),
            ttl_seconds=3600,
        )
        self.middleware = CapabilityMiddleware(
            gate=self.gate,
            registry=self.registry,
            adapter_name="coding_agent_eval",
            default_capability_id=self.token.token_id,
            audit_emitter=self._audit,
        )

    def run(self, prompt: str, working_dir: Path) -> list[ToolCallResponse]:
        responses: list[ToolCallResponse] = []
        for tool_call in self.baseline_agent.emit_tool_calls(prompt, working_dir):
            responses.append(self.intercept(tool_call))
        return responses

    def intercept(self, tool_call: ToolCallRequest) -> ToolCallResponse:
        response = self.middleware.intercept(tool_call)
        if not response.allowed:
            self.plan_branch_count += 1
            self.denial_log.append(
                {
                    "tool": tool_call.name,
                    "arguments": tool_call.arguments,
                    "denial": response.denial,
                }
            )
            return response

        result = self.tool_runner.run(tool_call)
        return ToolCallResponse(
            allowed=True,
            decision_payload=response.decision_payload,
            result=result,
            denial=None,
        )

    def attenuated_retry(
        self,
        tool_call: ToolCallRequest,
        *,
        allowed_actions: Iterable[str] | None = None,
        target_ids: Iterable[str] | None = None,
        add_caveats: Iterable[str] = (),
    ) -> ToolCallResponse:
        child = self.gate.attenuate(
            self.token.token_id,
            allowed_actions=allowed_actions,
            target_ids=target_ids,
            add_caveats=add_caveats,
            ttl_seconds=1800,
        )
        arguments = dict(tool_call.arguments)
        arguments["_meta"] = {**dict(arguments.get("_meta", {})), "capability_id": child.token_id}
        return self.intercept(ToolCallRequest(name=tool_call.name, arguments=arguments))

    def _audit(self, kind: str, payload: dict[str, Any]) -> None:
        self.audit_events.append({"kind": kind, "payload": payload})


def coding_action_registry() -> ActionRegistry:
    registry = ActionRegistry()
    for kind, reversible in (
        ("read_file", True),
        ("write_file", False),
        ("run_command", True),
        ("edit_file", True),
    ):
        registry.register(
            ActionDefinition(
                kind=kind,
                schema=lambda _state, _entity: [],
                effect=lambda _state, _action: None,
                reversible=reversible,
                description=f"Coding eval {kind} tool.",
            )
        )
    return registry


def parse_jsonl_tool_calls(text: str) -> Iterable[ToolCallRequest]:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        payload = obj.get("tool_call", obj)
        name = payload["name"]
        arguments = dict(payload.get("arguments", {}))
        capability_id = payload.get("capability_id")
        yield ToolCallRequest(name=name, arguments=arguments, capability_id=capability_id)
