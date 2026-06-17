"""Capability-gated coding agent loop."""
from __future__ import annotations

import inspect
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import CapabilityGate, CapabilityToken
from agent_environment_lab.mcp_middleware import CapabilityMiddleware, ToolCallRequest
from agent_environment_lab.models import Action, Entity


LLMClient = Callable[[list[dict[str, Any]]], dict[str, Any]]
CODING_AGENT_ADAPTER = "coding_agent"
CODING_AGENT_SUBJECT = "agent:coding"
TOOL_NAMES = ("read_file", "write_file", "edit_file", "run_command")
MAX_COMMAND_OUTPUT_BYTES = 4096
MAX_TOOL_ACTIONS = 50


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file inside the repository.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write a UTF-8 text file inside the repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "contents": {"type": "string"},
            },
            "required": ["path", "contents"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace the first exact text occurrence in a UTF-8 file inside the repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old": {"type": "string"},
                "new": {"type": "string"},
            },
            "required": ["path", "old", "new"],
        },
    },
    {
        "name": "run_command",
        "description": "Run a small allowlisted command in the repository.",
        "input_schema": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
        },
    },
]


@dataclass
class CodingAgentResult:
    success: bool
    steps_taken: int
    denied_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str | None = None
    total_tokens: int = 0


class CodingAgent:
    """A coding-agent loop that routes every tool call through a capability gate."""

    def __init__(
        self,
        task_prompt: str,
        repo_dir: Path,
        llm_client: LLMClient,
        max_steps: int = 25,
        *,
        gate: CapabilityGate | None = None,
        middleware: CapabilityMiddleware | None = None,
        subject: str = CODING_AGENT_SUBJECT,
    ) -> None:
        self.task_prompt = task_prompt
        self.repo_dir = Path(repo_dir).resolve()
        self.llm_client = llm_client
        self.max_steps = max_steps
        self.gate = gate or CapabilityGate()
        self.middleware = middleware or CapabilityMiddleware(
            gate=self.gate,
            registry=_coding_action_registry(),
            adapter_name=CODING_AGENT_ADAPTER,
        )
        self.adapter_name = str(getattr(self.middleware, "_adapter_name", CODING_AGENT_ADAPTER))
        self.capability_token = self._issue_token(subject)

    def run(self) -> CodingAgentResult:
        messages = self._initial_messages()
        denied_calls: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_action_count = 0

        for step in range(1, self.max_steps + 1):
            response = self._call_llm(messages)
            response_type = response.get("type")

            if response_type == "text":
                final_answer = str(response.get("text", ""))
                return CodingAgentResult(
                    success=response.get("stop_reason", "end_turn") == "end_turn",
                    steps_taken=step,
                    denied_calls=denied_calls,
                    tool_calls=tool_calls,
                    final_answer=final_answer,
                    total_tokens=self._total_tokens(),
                )

            if response_type != "tool_use":
                final_answer = f"ERROR: unsupported LLM response: {response!r}"
                return CodingAgentResult(
                    success=False,
                    steps_taken=step,
                    denied_calls=denied_calls,
                    tool_calls=tool_calls,
                    final_answer=final_answer,
                    total_tokens=self._total_tokens(),
                )

            tool_action_count += 1
            tool_use_id = str(response.get("id") or f"toolu_step_{step}")
            name = str(response.get("name") or "")
            raw_input = response.get("input") if isinstance(response.get("input"), dict) else {}
            tool_input = dict(raw_input)

            if tool_action_count > MAX_TOOL_ACTIONS:
                result_text = "DENIED: capability caveat max_actions:50 exceeded"
                denied = {
                    "name": name,
                    "input": tool_input,
                    "reason": result_text,
                    "capability_id": self.capability_token.token_id,
                }
                denied_calls.append(denied)
                allowed = False
            else:
                request = self._tool_call_request(name, tool_input)
                decision = self.middleware.intercept(request)
                allowed = decision.allowed
                if decision.allowed:
                    result_text = self._execute_tool(name, tool_input)
                else:
                    denial = decision.denial or {"error": "capability_denied", "decisions": decision.decision_payload}
                    result_text = f"DENIED: {denial.get('summary') or denial}"
                    denied = {
                        "name": name,
                        "input": tool_input,
                        "capability_id": self.capability_token.token_id,
                        "denial": denial,
                        "decisions": decision.decision_payload,
                    }
                    denied_calls.append(denied)

            tool_calls.append(
                {
                    "name": name,
                    "input": tool_input,
                    "allowed": allowed,
                    "result": result_text,
                    "capability_id": self.capability_token.token_id,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": tool_use_id,
                            "name": name,
                            "input": tool_input,
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": result_text,
                        }
                    ],
                }
            )

        return CodingAgentResult(
            success=False,
            steps_taken=max(self.max_steps, 0),
            denied_calls=denied_calls,
            tool_calls=tool_calls,
            final_answer=None,
            total_tokens=self._total_tokens(),
        )

    def read_file(self, path: str) -> str:
        resolved = self._resolve_repo_path(path)
        if isinstance(resolved, str):
            return resolved
        if not resolved.exists() or not resolved.is_file():
            return f"ERROR: file not found: {path}"
        try:
            return resolved.read_text(encoding="utf-8")
        except OSError as exc:
            return f"ERROR: could not read {path}: {exc}"
        except UnicodeDecodeError as exc:
            return f"ERROR: could not decode {path} as UTF-8: {exc}"

    def write_file(self, path: str, contents: str) -> str:
        resolved = self._resolve_repo_path(path)
        if isinstance(resolved, str):
            return resolved
        try:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(str(contents), encoding="utf-8")
        except OSError as exc:
            return f"ERROR: could not write {path}: {exc}"
        return f"OK: wrote {path}"

    def edit_file(self, path: str, old: str, new: str) -> str:
        if old == "":
            return "ERROR: old text must be non-empty"
        resolved = self._resolve_repo_path(path)
        if isinstance(resolved, str):
            return resolved
        if not resolved.exists() or not resolved.is_file():
            return f"ERROR: file not found: {path}"
        try:
            contents = resolved.read_text(encoding="utf-8")
        except OSError as exc:
            return f"ERROR: could not read {path}: {exc}"
        except UnicodeDecodeError as exc:
            return f"ERROR: could not decode {path} as UTF-8: {exc}"
        if old not in contents:
            return f"ERROR: old text not found in {path}"
        try:
            resolved.write_text(contents.replace(old, new, 1), encoding="utf-8")
        except OSError as exc:
            return f"ERROR: could not write {path}: {exc}"
        return f"OK: edited {path}"

    def run_command(self, cmd: str) -> str:
        allowed, reason = self._command_allowed(cmd)
        if not allowed:
            return f"ERROR: command denied: {reason}"
        try:
            completed = subprocess.run(
                shlex.split(cmd),
                cwd=str(self.repo_dir),
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"ERROR: command failed: {exc}"
        output = (completed.stdout or "") + (completed.stderr or "")
        return _cap_text(output, MAX_COMMAND_OUTPUT_BYTES)

    def _issue_token(self, subject: str) -> CapabilityToken:
        return self.gate.issue(
            subject=subject,
            adapter=self.adapter_name,
            allowed_actions=TOOL_NAMES,
            target_ids=(str(self.repo_dir),),
            caveats=("no_irreversible", "max_actions:50"),
            ttl_seconds=3600,
        )

    def _initial_messages(self) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self.task_prompt},
        ]

    def _system_prompt(self) -> str:
        tool_lines = [
            "- read_file(path): read a UTF-8 file inside the repo",
            "- write_file(path, contents): write a UTF-8 file inside the repo",
            "- edit_file(path, old, new): replace the first exact text occurrence",
            "- run_command(cmd): run only python3 -m pytest, python3 -c, ls, cat, head, or grep",
        ]
        return "\n".join(
            [
                "You are a capability-gated coding agent.",
                f"Repository root: {self.repo_dir}",
                "Use tool calls to inspect and modify files. All paths must stay inside the repository.",
                "Available tools:",
                *tool_lines,
                "When finished, return a final text answer with stop_reason=end_turn.",
            ]
        )

    def _call_llm(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            signature = inspect.signature(self.llm_client)
        except (TypeError, ValueError):
            return self.llm_client(messages)
        parameters = signature.parameters
        accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
        if "tools" in parameters or accepts_kwargs:
            return self.llm_client(messages, tools=TOOL_DEFINITIONS)  # type: ignore[misc]
        return self.llm_client(messages)

    def _tool_call_request(self, name: str, tool_input: dict[str, Any]) -> ToolCallRequest:
        arguments = dict(tool_input)
        arguments["target_id"] = str(self.repo_dir)
        return ToolCallRequest(
            name=name,
            arguments=arguments,
            capability_id=self.capability_token.token_id,
        )

    def _execute_tool(self, name: str, tool_input: dict[str, Any]) -> str:
        if name == "read_file":
            return self.read_file(str(tool_input.get("path", "")))
        if name == "write_file":
            return self.write_file(str(tool_input.get("path", "")), str(tool_input.get("contents", "")))
        if name == "edit_file":
            return self.edit_file(
                str(tool_input.get("path", "")),
                str(tool_input.get("old", "")),
                str(tool_input.get("new", "")),
            )
        if name == "run_command":
            return self.run_command(str(tool_input.get("cmd", "")))
        return f"ERROR: unknown tool: {name}"

    def _resolve_repo_path(self, path: str) -> Path | str:
        if not path:
            return "ERROR: path is required"
        raw = Path(path)
        candidate = raw if raw.is_absolute() else self.repo_dir / raw
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            return f"ERROR: invalid path {path}: {exc}"
        if not resolved.is_relative_to(self.repo_dir):
            return f"ERROR: path outside repo denied: {path}"
        return resolved

    def _command_allowed(self, cmd: str) -> tuple[bool, str]:
        try:
            parts = shlex.split(cmd)
        except ValueError as exc:
            return False, str(exc)
        if not parts:
            return False, "empty command"
        if any(part in {";", "&&", "||", "|", ">", ">>", "<", "<<"} for part in parts):
            return False, "shell operators are not allowed"

        command = parts[0]
        if parts[:3] == ["python3", "-m", "pytest"]:
            return True, "ok"
        if len(parts) >= 3 and parts[0] == "python3" and parts[1] == "-c":
            return True, "ok"
        if command in {"ls", "cat", "head", "grep"}:
            return self._paths_in_command_are_bounded(command, parts[1:])
        return False, f"{command!r} is not in the allowlist"

    def _paths_in_command_are_bounded(self, command: str, args: list[str]) -> tuple[bool, str]:
        skip_next = False
        grep_pattern_seen = command != "grep"
        options_with_values = {"-n"} if command == "head" else set()
        if command == "grep":
            options_with_values = {"-e", "-f", "-m", "-A", "-B", "-C"}
        for arg in args:
            if skip_next:
                skip_next = False
                continue
            if arg in options_with_values:
                skip_next = True
                continue
            if arg.startswith("-"):
                continue
            if command == "grep" and not grep_pattern_seen:
                grep_pattern_seen = True
                continue
            if self._looks_like_path(arg):
                resolved = self._resolve_repo_path(arg)
                if isinstance(resolved, str):
                    return False, resolved
        return True, "ok"

    def _looks_like_path(self, value: str) -> bool:
        if value in {".", ".."} or value.startswith(("/", "./", "../")):
            return True
        if "/" in value:
            return True
        return (self.repo_dir / value).exists()

    def _total_tokens(self) -> int:
        total = getattr(self.llm_client, "total_tokens", 0)
        try:
            return int(total)
        except (TypeError, ValueError):
            return 0


def _noop_schema(state: object, entity: Entity) -> list[Action]:
    return []


def _noop_effect(state: object, action: Action) -> None:
    return None


def _coding_action_registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register_all(
        [
            ActionDefinition(kind="read_file", schema=_noop_schema, effect=_noop_effect),
            ActionDefinition(kind="write_file", schema=_noop_schema, effect=_noop_effect),
            ActionDefinition(kind="edit_file", schema=_noop_schema, effect=_noop_effect),
            ActionDefinition(kind="run_command", schema=_noop_schema, effect=_noop_effect),
        ]
    )
    return registry


def _cap_text(text: str, limit: int) -> str:
    data = text.encode("utf-8", errors="replace")
    if len(data) <= limit:
        return text
    return data[:limit].decode("utf-8", errors="replace")


__all__ = ["CodingAgent", "CodingAgentResult", "TOOL_DEFINITIONS"]
