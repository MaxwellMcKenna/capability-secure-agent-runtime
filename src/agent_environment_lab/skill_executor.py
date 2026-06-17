"""Capability-gated skill invocation."""
from __future__ import annotations

from typing import Any

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import CapabilityGate, CapabilityToken
from agent_environment_lab.event_store import Event, EventStore, now_iso
from agent_environment_lab.models import Action
from agent_environment_lab.skill_manifest import SkillManifest, SkillManifestRegistry


class SkillExecutionError(Exception):
    """Raised when a skill cannot be executed because the request is invalid."""


class SkillExecutor:
    """Execute registered skills through the capability gate."""

    def __init__(
        self,
        registry: SkillManifestRegistry,
        gate: CapabilityGate,
        event_store: EventStore,
    ) -> None:
        self._registry = registry
        self._gate = gate
        self._store = event_store

    def execute(
        self,
        skill_id: str,
        agent_token: str | CapabilityToken | None,
        args: dict[str, Any],
        auth_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise SkillExecutionError("skill args must be a dictionary")

        manifest = self._registry.get(skill_id)
        token_id = _token_id(agent_token)
        if manifest is None:
            raise SkillExecutionError(f"unknown skill_id: {skill_id}")
        if manifest.deprecated:
            return self._deny(manifest, token_id, args, "skill deprecated", [])

        denied_action = _disallowed_requested_action(args, manifest.allowed_actions)
        if denied_action is not None:
            return self._deny(
                manifest,
                token_id,
                args,
                f"action '{denied_action}' not in skill allowed_actions",
                [],
            )

        registry = _invocation_registry(manifest)
        action = Action(
            kind="skill:invoke",
            target_id=skill_id,
            params={**dict(args), **(auth_params or {})},
            capability_id=token_id,
        )
        allowed, decisions = self._gate.authorize_plan([action], "skills", registry)
        decision_payload = [decision.to_dict() for decision in decisions]
        if not allowed:
            denied = [decision for decision in decisions if not decision.allowed]
            reason = "; ".join(decision.reason for decision in denied) or "skill invocation denied"
            return self._deny(manifest, token_id, args, reason, decision_payload)

        result = {"status": "ok", "skill_id": skill_id, "result": dict(args)}
        self._store.append(Event(
            kind="skill_invoked",
            ts=now_iso(),
            data={
                "skill_id": skill_id,
                "agent_token": token_id,
                "manifest": manifest.to_dict(),
                "args": dict(args),
                "decisions": decision_payload,
            },
        ))
        return result

    def _deny(
        self,
        manifest: SkillManifest,
        token_id: str | None,
        args: dict[str, Any],
        reason: str,
        decisions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        self._store.append(Event(
            kind="skill_denied",
            ts=now_iso(),
            data={
                "skill_id": manifest.skill_id,
                "agent_token": token_id,
                "reason": reason,
                "manifest": manifest.to_dict(),
                "args": dict(args),
                "decisions": decisions,
            },
        ))
        return {
            "status": "denied",
            "skill_id": manifest.skill_id,
            "reason": reason,
            "decisions": decisions,
        }


def _token_id(agent_token: str | CapabilityToken | None) -> str | None:
    if agent_token is None:
        return None
    if isinstance(agent_token, CapabilityToken):
        return agent_token.token_id
    return str(agent_token)


def _invocation_registry(manifest: SkillManifest) -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(ActionDefinition(
        kind="skill:invoke",
        schema=lambda state, entity: [],
        effect=lambda state, action: None,
        reversible=True,
        description=f"Invoke marketplace skill {manifest.skill_id}",
        metadata={"domain": "skills", "allowed_actions": list(manifest.allowed_actions)},
        required_capabilities=list(manifest.required_capabilities),
    ))
    return registry


def _disallowed_requested_action(args: dict[str, Any], allowed_actions: list[str]) -> str | None:
    allowed = set(allowed_actions)
    for action in _requested_actions(args):
        if action not in allowed:
            return action
    return None


def _requested_actions(args: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in ("action", "requested_action"):
        value = args.get(key)
        if isinstance(value, str):
            out.append(value)
    for key in ("actions", "requested_actions"):
        value = args.get(key)
        if isinstance(value, (list, tuple)):
            out.extend(str(item) for item in value)
        elif isinstance(value, str):
            out.append(value)
    return out


__all__ = ["SkillExecutionError", "SkillExecutor"]
