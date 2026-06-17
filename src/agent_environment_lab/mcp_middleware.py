"""
MCP-shaped capability middleware.

This module is the protocol-edge companion to capabilities.py. It keeps the
core authorization path SDK-agnostic, translates MCP tool calls into the
reference Action model, and exposes a small optional FastMCP adapter for hosts
that use the official Python SDK.
"""
from __future__ import annotations

import importlib
import inspect
import json
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from agent_environment_lab.action_def import ActionRegistry
from agent_environment_lab.capabilities import CapabilityGate, Decision
from agent_environment_lab.models import Action


OCAP_EXTENSION_ID = "org.agent-environment-lab/ocap"


@dataclass(frozen=True)
class ToolCallRequest:
    """
    Minimal MCP-shape tool call used by the capability middleware.

    The SEP names capability_id as a top-level invocation field. MCP wire
    binding is still in flux, so __post_init__ also accepts the identifier from
    arguments["_meta"]["capability_id"] or arguments["ocap"]["capability_id"].
    """

    name: str
    arguments: dict[str, Any]
    capability_id: str | None = None

    def __post_init__(self) -> None:
        if self.capability_id is None:
            object.__setattr__(
                self,
                "capability_id",
                extract_capability_id(self.arguments),
            )


@dataclass(frozen=True)
class ToolCallResponse:
    """Authorization result returned before the host executes a tool."""

    allowed: bool
    decision_payload: list[dict[str, Any]]
    result: Any | None = None
    denial: dict[str, Any] | None = None


def extract_capability_id(arguments: dict[str, Any]) -> str | None:
    """
    Extract an OCAP capability identifier from accepted MCP binding shapes.

    Accepts either an arguments object or a full tool-call-like object:
    {"capability_id": "..."}
    {"arguments": {"_meta": {"capability_id": "..."}}}
    {"_meta": {"capability_id": "..."}}
    {"ocap": {"capability_id": "..."}}
    """
    if not isinstance(arguments, dict):
        return None

    direct = arguments.get("capability_id")
    if isinstance(direct, str) and direct:
        return direct

    nested_arguments = arguments.get("arguments")
    if isinstance(nested_arguments, dict):
        nested = extract_capability_id(nested_arguments)
        if nested is not None:
            return nested

    meta = arguments.get("_meta")
    if isinstance(meta, dict):
        meta_capability_id = meta.get("capability_id")
        if isinstance(meta_capability_id, str) and meta_capability_id:
            return meta_capability_id

    ocap = arguments.get("ocap")
    if isinstance(ocap, dict):
        ocap_capability_id = ocap.get("capability_id")
        if isinstance(ocap_capability_id, str) and ocap_capability_id:
            return ocap_capability_id

    return None


class CapabilityMiddleware:
    """
    Authorizes MCP tool calls using the reference CapabilityGate.

    This class deliberately does not execute tools. It only proves whether the
    presented capability authorizes the action that the host is about to run.
    """

    def __init__(
        self,
        gate: CapabilityGate,
        registry: ActionRegistry,
        adapter_name: str,
        default_capability_id: str | None = None,
        audit_emitter: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._gate = gate
        self._registry = registry
        self._adapter_name = adapter_name
        self._default_capability_id = default_capability_id
        self._audit_emitter = audit_emitter

    def intercept(self, tool_call: ToolCallRequest) -> ToolCallResponse:
        """Authorize one tool call and return a structured decision payload."""
        action = self._to_action(tool_call)
        action_def = self._registry.get(action.kind)
        capability_id = action.capability_id
        decision = self._gate.authorize_action(
            action,
            self._adapter_name,
            action_def,
            capability_id,
        )
        decision_payload = [decision.to_dict()]

        if decision.allowed:
            response = ToolCallResponse(
                allowed=True,
                decision_payload=decision_payload,
                result=None,
                denial=None,
            )
            self._emit_audit(
                "capability_granted",
                cycle_id=self._cycle_id(),
                plan_name=f"mcp_tool:{tool_call.name}",
                decisions=decision_payload,
            )
            return response

        denial = self._denial([decision.to_dict()])
        response = ToolCallResponse(
            allowed=False,
            decision_payload=decision_payload,
            result=None,
            denial=denial,
        )
        self._emit_audit(
            "capability_denied",
            cycle_id=self._cycle_id(),
            plan_name=f"mcp_tool:{tool_call.name}",
            decisions=decision_payload,
            denial_summary=denial["summary"],
        )
        return response

    def intercept_batch(self, tool_calls: list[ToolCallRequest]) -> list[ToolCallResponse]:
        """
        Authorize a plan-shaped submission with all-or-nothing semantics.

        CapabilityGate.authorize_plan reports each raw per-action decision. If
        the plan fails, this middleware returns denied responses for every call
        so no individual tool can proceed after a batch-level denial.
        """
        actions = [self._to_action(tool_call) for tool_call in tool_calls]
        allowed, decisions = self._gate.authorize_plan(
            actions,
            self._adapter_name,
            self._registry if len(self._registry) > 0 else None,
        )
        cycle_id = self._cycle_id()

        if allowed:
            responses = [
                ToolCallResponse(
                    allowed=True,
                    decision_payload=[decision.to_dict()],
                    result=None,
                    denial=None,
                )
                for decision in decisions
            ]
            self._emit_audit(
                "capability_granted",
                cycle_id=cycle_id,
                plan_name="mcp_batch",
                decisions=[decision.to_dict() for decision in decisions],
            )
            return responses

        response_decisions = self._batch_denied_decisions(decisions)
        denial = self._denial(response_decisions)
        responses = [
            ToolCallResponse(
                allowed=False,
                decision_payload=[decision_payload],
                result=None,
                denial=denial,
            )
            for decision_payload in response_decisions
        ]
        self._emit_audit(
            "capability_denied",
            cycle_id=cycle_id,
            plan_name="mcp_batch",
            decisions=response_decisions,
            denial_summary=denial["summary"],
        )
        return responses

    @staticmethod
    def extension_descriptor() -> dict[str, dict[str, str]]:
        """Return the canonical SEP extension descriptor."""
        return {
            OCAP_EXTENSION_ID: {
                "version": "0.1",
                "caveat_profile": "base",
                "binding": "tool-call-capability-id",
            }
        }

    def _to_action(self, tool_call: ToolCallRequest) -> Action:
        capability_id = tool_call.capability_id or self._default_capability_id
        arguments = _tool_arguments(tool_call.arguments)
        target = arguments.get("target_id")
        target_id = str(target) if target is not None else None
        return Action(
            kind=tool_call.name,
            target_id=target_id,
            params=_action_params(arguments),
            capability_id=capability_id,
        )

    def _emit_audit(
        self,
        kind: str,
        *,
        cycle_id: str,
        plan_name: str,
        decisions: list[dict[str, Any]],
        denial_summary: str | None = None,
    ) -> None:
        if self._audit_emitter is None:
            return
        payload: dict[str, Any] = {
            "cycle_id": cycle_id,
            "plan_name": plan_name,
            "adapter": self._adapter_name,
            "decisions": decisions,
        }
        if denial_summary is not None:
            payload["denial_summary"] = denial_summary
        self._audit_emitter(kind, payload)

    @staticmethod
    def _cycle_id() -> str:
        return f"mcp_{uuid.uuid4().hex[:16]}"

    @staticmethod
    def _denial(decisions: list[dict[str, Any]]) -> dict[str, Any]:
        denied = [decision for decision in decisions if not decision.get("allowed")]
        summary = "; ".join(
            f"{decision.get('action_kind')}({decision.get('action_target')}): "
            f"{decision.get('reason')}"
            for decision in denied
        )
        return {
            "error": "capability_denied",
            "summary": summary,
            "decisions": decisions,
        }

    @staticmethod
    def _batch_denied_decisions(decisions: list[Decision]) -> list[dict[str, Any]]:
        denied_reasons = [
            f"{decision.action_kind}({decision.action_target}): {decision.reason}"
            for decision in decisions
            if not decision.allowed
        ]
        batch_reason = "batch denied because another action failed"
        if denied_reasons:
            batch_reason = f"{batch_reason}: {'; '.join(denied_reasons)}"

        payload: list[dict[str, Any]] = []
        for decision in decisions:
            if decision.allowed:
                payload.append(
                    {
                        "allowed": False,
                        "reason": batch_reason,
                        "action_kind": decision.action_kind,
                        "action_target": decision.action_target,
                        "token_id": decision.token_id,
                        "caveat": None,
                    }
                )
            else:
                payload.append(decision.to_dict())
        return payload


def attach_to_fastmcp(server: Any, middleware: CapabilityMiddleware) -> Any:
    """
    Attach this middleware to a FastMCP-style server.

    The official SDK is optional for this package. This function imports it
    only when called, then wraps the FastMCP tool manager or call_tool method
    so every tool call is authorized before the underlying handler runs. On
    denial it returns an MCP tool-call error result rather than raising.
    """
    _require_mcp_sdk()

    tool_manager = getattr(server, "_tool_manager", None)
    if tool_manager is not None and hasattr(tool_manager, "call_tool"):
        original_call_tool = tool_manager.call_tool

        async def guarded_tool_manager_call(
            name: str,
            arguments: dict[str, Any] | None = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            response = middleware.intercept(
                ToolCallRequest(name=name, arguments=arguments or {}, capability_id=None)
            )
            if not response.allowed:
                return _mcp_error_result(response)
            result = original_call_tool(name, arguments or {}, *args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        tool_manager.call_tool = guarded_tool_manager_call
        return server

    if hasattr(server, "call_tool"):
        original_server_call_tool = server.call_tool

        async def guarded_server_call_tool(
            name: str,
            arguments: dict[str, Any] | None = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            response = middleware.intercept(
                ToolCallRequest(name=name, arguments=arguments or {}, capability_id=None)
            )
            if not response.allowed:
                return _mcp_error_result(response)
            result = original_server_call_tool(name, arguments or {}, *args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

        server.call_tool = guarded_server_call_tool
        mcp_server = getattr(server, "_mcp_server", None)
        if mcp_server is not None and hasattr(mcp_server, "call_tool"):
            try:
                mcp_server.call_tool(validate_input=False)(guarded_server_call_tool)
            except TypeError:
                mcp_server.call_tool()(guarded_server_call_tool)
        return server

    raise TypeError(
        "attach_to_fastmcp expected a FastMCP-style server with "
        "_tool_manager.call_tool or call_tool"
    )


def _require_mcp_sdk() -> Any:
    try:
        return importlib.import_module("mcp")
    except ImportError as exc:
        raise ImportError(
            "attach_to_fastmcp requires the optional 'mcp' package. "
            "Install the official MCP Python SDK to use this adapter."
        ) from exc


def _mcp_error_result(response: ToolCallResponse) -> Any:
    denial = response.denial or {"error": "capability_denied"}
    text = json.dumps(denial, sort_keys=True)

    try:
        types = importlib.import_module("mcp.types")
        call_tool_result = getattr(types, "CallToolResult")
        text_content = getattr(types, "TextContent")
        return call_tool_result(
            content=[text_content(type="text", text=text)],
            isError=True,
            structuredContent=denial,
            _meta={OCAP_EXTENSION_ID: denial},
        )
    except Exception:
        return {
            "content": [{"type": "text", "text": text}],
            "isError": True,
            "structuredContent": denial,
            "_meta": {OCAP_EXTENSION_ID: denial},
        }


def _tool_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    nested_arguments = arguments.get("arguments")
    if isinstance(nested_arguments, dict):
        return dict(nested_arguments)
    return dict(arguments)


def _action_params(arguments: dict[str, Any]) -> dict[str, Any]:
    params = dict(arguments)
    params.pop("capability_id", None)
    params.pop("_meta", None)
    params.pop("ocap", None)
    return params
