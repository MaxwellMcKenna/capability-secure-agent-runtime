"""Adapters that project runtime primitives into the mcpfs namespace."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.event_store import Event, EventStore, now_iso
from agent_environment_lab.models import Action
from agent_environment_lab.runtime import PersistentRuntime, StagedDecision
from agent_environment_lab.mcpfs import (
    CommitFileNode,
    DirNode,
    DynamicDirNode,
    InvokeFileNode,
    Mcpfs,
    McpfsAuthRequirement,
    McpfsAuthorizer,
    VirtualFileNode,
    WritableFileNode,
    _json,
    _jsonl,
)


@dataclass
class McpfsMountConfig:
    recent_events: int = 25
    agent_id: str = "agent:local"
    owner: str = "runtime"


@dataclass
class MemoryAdapter:
    """Round-11 placeholder: a writable notes directory."""

    notes: dict[str, str] = field(default_factory=dict)

    def note_names(self) -> list[str]:
        return sorted(self.notes)

    def read_note(self, name: str) -> str:
        return self.notes.get(name, "")

    def write_note(self, name: str, content: str) -> None:
        self.notes[name] = content


class CapabilitiesAdapter:
    def __init__(self, gate: CapabilityGate, authorizer: McpfsAuthorizer) -> None:
        self._gate = gate
        self._authorizer = authorizer

    def mount(self) -> DynamicDirNode:
        return DynamicDirNode("capabilities", self._children, authorizer=self._authorizer)

    def _children(self) -> dict[str, VirtualFileNode]:
        children: dict[str, VirtualFileNode] = {
            "revoked": VirtualFileNode("revoked", self._revoked, authorizer=self._authorizer)
        }
        for token_id in sorted(getattr(self._gate, "_tokens", {}).keys()):
            children[token_id] = VirtualFileNode(
                token_id,
                lambda token_id=token_id: _json(self._gate.get(token_id).to_dict()),
                authorizer=self._authorizer,
            )
        return children

    def _revoked(self) -> str:
        store = getattr(self._gate, "_revocation_store", None)
        if store is not None:
            return _jsonl(record.to_dict() for record in store.list_revoked(None))
        rows = [
            {"token_id": token_id, "reason": None, "ts": None}
            for token_id in sorted(getattr(self._gate, "_revoked", set()))
        ]
        return _jsonl(rows)


class ToolsAdapter:
    def __init__(
        self,
        registry: ActionRegistry,
        gate: CapabilityGate,
        event_store: EventStore | None,
        authorizer: McpfsAuthorizer,
        *,
        adapter_name: str = "fixture",
    ) -> None:
        self._registry = registry
        self._gate = gate
        self._store = event_store
        self._authorizer = authorizer
        self._adapter_name = adapter_name
        self._last_results: dict[str, Any] = {}

    def mount(self) -> DynamicDirNode:
        return DynamicDirNode("tools", self._children, authorizer=self._authorizer)

    def _children(self) -> dict[str, DirNode]:
        return {
            self._tool_name(defn): self._tool_dir(self._tool_name(defn), defn)
            for defn in self._registry.definitions.values()
        }

    def _tool_dir(self, tool_name: str, defn: ActionDefinition) -> DirNode:
        directory = DirNode(tool_name, authorizer=self._authorizer)
        directory.add(VirtualFileNode("manifest.json", lambda defn=defn, tool_name=tool_name: _json(
            self._manifest(tool_name, defn)
        ), authorizer=self._authorizer))
        directory.add(VirtualFileNode("tags", lambda defn=defn: ",".join(self._tags(defn)) + "\n"))
        invoke = InvokeFileNode("invoke", lambda args, cap, path, defn=defn, tool_name=tool_name: self.invoke(
            tool_name,
            defn,
            args,
            cap,
            path,
        ), authorizer=self._authorizer)
        invoke.last_result = self._last_results.get(tool_name)
        directory.add(invoke)
        return directory

    def invoke(
        self,
        tool_name: str,
        defn: ActionDefinition,
        args: dict[str, Any],
        capability_token: str | None,
        path: str,
    ) -> dict[str, Any]:
        target = args.get("target_id")
        action = Action(
            kind=defn.kind,
            target_id=str(target) if target is not None else None,
            params={k: v for k, v in args.items() if k != "target_id"},
            capability_id=capability_token,
        )
        decision = self._gate.authorize_action(action, self._adapter_name, defn, capability_token)
        self._audit("mcpfs_tool_invoke_granted" if decision.allowed else "mcpfs_tool_invoke_denied", {
            "tool": tool_name,
            "path": path,
            "arguments": args,
            "decision": decision.to_dict(),
        })
        if not decision.allowed:
            from agent_environment_lab.mcpfs import McpfsPermissionDenied
            raise McpfsPermissionDenied(decision.reason)
        result = {
            "ok": True,
            "tool": tool_name,
            "action_kind": defn.kind,
            "target_id": action.target_id,
            "decision": decision.to_dict(),
        }
        self._last_results[tool_name] = result
        return result

    @staticmethod
    def _tool_name(defn: ActionDefinition) -> str:
        domain = str((defn.metadata or {}).get("domain", "triage"))
        return f"{domain}.{defn.kind}"

    @staticmethod
    def _tags(defn: ActionDefinition) -> list[str]:
        raw = (defn.metadata or {}).get("tags", [])
        return [str(tag) for tag in raw] if isinstance(raw, list) else []

    def _manifest(self, tool_name: str, defn: ActionDefinition) -> dict[str, Any]:
        return {
            "name": tool_name,
            "action_kind": defn.kind,
            "description": defn.description,
            "reversible": defn.reversible,
            "capability_required": {
                "adapter": self._adapter_name,
                "action_kind": defn.kind,
                "required_capabilities": list(defn.required_capabilities),
            },
            "schema": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "capability_id": {"type": "string"},
                },
                "additionalProperties": True,
            },
            "tags": self._tags(defn),
        }

    def _audit(self, kind: str, data: dict[str, Any]) -> None:
        if self._store is not None:
            self._store.append(Event(kind=kind, ts=now_iso(), data=data))


class ActionsAdapter:
    def __init__(
        self,
        runtime: PersistentRuntime,
        authorizer: McpfsAuthorizer,
        *,
        write_requirement: McpfsAuthRequirement | None = None,
    ) -> None:
        self._runtime = runtime
        self._authorizer = authorizer
        self._write_requirement = write_requirement

    def mount(self) -> DirNode:
        directory = DirNode("actions", authorizer=self._authorizer)
        directory.add(DynamicDirNode("pending", self._pending, authorizer=self._authorizer))
        directory.add(DynamicDirNode("committed", self._committed, authorizer=self._authorizer))
        return directory

    def _pending(self) -> dict[str, CommitFileNode]:
        return {
            decision.cycle_id: CommitFileNode(
                decision.cycle_id,
                lambda decision=decision: _json(_decision_payload(decision)),
                lambda cap, decision=decision: self._runtime.commit_decision(decision),
                lambda cap, decision=decision: self._runtime.reject_staged(decision.cycle_id),
                authorizer=self._authorizer,
                write_requirement=self._write_requirement,
            )
            for decision in self._runtime.review_staged()
        }

    def _committed(self) -> dict[str, VirtualFileNode]:
        decisions = getattr(self._runtime, "_all_decisions", {})
        return {
            cycle_id: VirtualFileNode(
                cycle_id,
                lambda decision=decision: _json(_decision_payload(decision)),
                authorizer=self._authorizer,
            )
            for cycle_id, decision in sorted(decisions.items())
            if decision.committed
        }


class EventsAdapter:
    def __init__(
        self,
        event_store: EventStore,
        authorizer: McpfsAuthorizer,
        *,
        recent_events: int,
    ) -> None:
        self._store = event_store
        self._authorizer = authorizer
        self._recent_events = recent_events

    def mount(self) -> DirNode:
        directory = DirNode("events", authorizer=self._authorizer)
        directory.add(VirtualFileNode("recent", self._recent, authorizer=self._authorizer))
        directory.add(DynamicDirNode("kinds", self._kinds, authorizer=self._authorizer))
        directory.add(DynamicDirNode("byCycle", self._by_cycle, authorizer=self._authorizer))
        return directory

    def _recent(self) -> str:
        return _jsonl(self._store.replay()[-self._recent_events:])

    def _kinds(self) -> dict[str, VirtualFileNode]:
        kinds = sorted({event.kind for event in self._store.replay()})
        return {
            kind: VirtualFileNode(
                kind,
                lambda kind=kind: _jsonl(event for event in self._store.replay() if event.kind == kind),
                authorizer=self._authorizer,
            )
            for kind in kinds
        }

    def _by_cycle(self) -> dict[str, VirtualFileNode]:
        cycles = sorted({
            str(event.data.get("cycle_id"))
            for event in self._store.replay()
            if event.data.get("cycle_id")
        })
        return {
            cycle: VirtualFileNode(
                cycle,
                lambda cycle=cycle: _jsonl(
                    event for event in self._store.replay()
                    if str(event.data.get("cycle_id")) == cycle
                ),
                authorizer=self._authorizer,
            )
            for cycle in cycles
        }


class PoliciesAdapter:
    def __init__(self, policy_registry: Any, authorizer: McpfsAuthorizer) -> None:
        self._registry = policy_registry
        self._authorizer = authorizer

    def mount(self) -> DynamicDirNode:
        return DynamicDirNode("policies", self._children, authorizer=self._authorizer)

    def _children(self) -> dict[str, VirtualFileNode]:
        rules = [rule for rule, _ in getattr(self._registry, "_rules", [])]
        return {
            f"{rule.name}.md": VirtualFileNode(
                f"{rule.name}.md",
                lambda rule=rule: self._doc(rule),
                authorizer=self._authorizer,
            )
            for rule in rules
        }

    @staticmethod
    def _doc(rule: Any) -> str:
        return (
            f"# {rule.name}\n\n"
            f"{rule.description}\n\n"
            f"- evaluator: `{rule.evaluator}`\n"
            f"- reward: `{rule.reward}`\n"
            f"- penalty: `{rule.penalty}`\n"
        )


class AdaptersAdapter:
    def __init__(self, runtime: PersistentRuntime, authorizer: McpfsAuthorizer) -> None:
        self._runtime = runtime
        self._authorizer = authorizer

    def mount(self) -> DynamicDirNode:
        return DynamicDirNode("adapters", self._children, authorizer=self._authorizer)

    def _children(self) -> dict[str, DirNode]:
        out: dict[str, DirNode] = {}
        for config in getattr(self._runtime, "_adapters", []):
            adapter = config.adapter
            directory = DirNode(adapter.name, authorizer=self._authorizer)
            directory.add(VirtualFileNode("status", lambda adapter=adapter, config=config: _json({
                "name": adapter.name,
                "poll_interval": config.poll_interval,
                "entity_count": self._entity_count(adapter.name),
                "last_poll": None,
            }), authorizer=self._authorizer))
            directory.add(DynamicDirNode("entities", lambda adapter=adapter: self._entities(adapter.name), authorizer=self._authorizer))
            out[adapter.name] = directory
        return out

    def _entity_count(self, adapter_name: str) -> int:
        return sum(1 for source in getattr(self._runtime, "_entity_sources", {}).values() if source == adapter_name)

    def _entities(self, adapter_name: str) -> dict[str, VirtualFileNode]:
        entities = getattr(self._runtime, "entities", {})
        sources = getattr(self._runtime, "_entity_sources", {})
        return {
            entity_id: VirtualFileNode(
                entity_id,
                lambda entity=entity: _json(asdict(entity)),
                authorizer=self._authorizer,
            )
            for entity_id, entity in sorted(entities.items())
            if sources.get(entity_id) == adapter_name
        }


def mount_mcpfs(
    runtime: PersistentRuntime,
    gate: CapabilityGate,
    *,
    event_store: EventStore | None = None,
    memory: MemoryAdapter | None = None,
    config: McpfsMountConfig | None = None,
) -> Mcpfs:
    """Build the canonical mcpfs namespace over an existing runtime."""
    config = config or McpfsMountConfig()
    event_store = event_store or getattr(runtime, "_store", None)
    memory = memory or MemoryAdapter()
    authorizer = McpfsAuthorizer(gate=gate, event_store=event_store)
    root = DirNode("", authorizer=authorizer)
    action_registry = getattr(runtime, "_action_registry")
    policy_registry = getattr(runtime, "_policy_registry")

    root.add(_agents_dir(runtime, gate, authorizer, config))
    root.add(CapabilitiesAdapter(gate, authorizer).mount())
    root.add(ToolsAdapter(
        action_registry,
        gate,
        event_store,
        authorizer,
        adapter_name=_default_adapter_name(runtime),
    ).mount())
    root.add(AdaptersAdapter(runtime, authorizer).mount())
    root.add(ActionsAdapter(
        runtime,
        authorizer,
        write_requirement=McpfsAuthRequirement("actions:commit"),
    ).mount())
    if event_store is not None:
        root.add(EventsAdapter(event_store, authorizer, recent_events=config.recent_events).mount())
    else:
        root.add(DirNode("events", authorizer=authorizer))
    root.add(PoliciesAdapter(policy_registry, authorizer).mount())
    root.add(_verifiers_dir(runtime, authorizer))
    root.add(_memory_dir(memory, authorizer))
    root.add(_meta_dir(runtime, gate, authorizer))
    return Mcpfs(root, authorizer=authorizer)


def _agents_dir(
    runtime: PersistentRuntime,
    gate: CapabilityGate,
    authorizer: McpfsAuthorizer,
    config: McpfsMountConfig,
) -> DirNode:
    agents = DirNode("agents", authorizer=authorizer)
    agent = DirNode(config.agent_id.replace("/", "_"), authorizer=authorizer)
    agent.add(DynamicDirNode("capabilities", lambda: {
        token_id: VirtualFileNode(token_id, lambda token_id=token_id: _json(gate.get(token_id).to_dict()), authorizer=authorizer)
        for token_id, token in sorted(getattr(gate, "_tokens", {}).items())
        if token.subject == config.agent_id
    }, authorizer=authorizer))
    agent.add(VirtualFileNode("identity", lambda: _json({
        "subject": config.agent_id,
        "public_key": None,
        "audit_chain": "events",
    }), authorizer=authorizer))
    agent.add(DynamicDirNode("audit", lambda: _agent_audit(runtime, config.agent_id, authorizer), authorizer=authorizer))
    agents.add(agent)
    return agents


def _agent_audit(
    runtime: PersistentRuntime,
    agent_id: str,
    authorizer: McpfsAuthorizer,
) -> dict[str, VirtualFileNode]:
    store = getattr(runtime, "_store", None)
    if store is None:
        return {}
    events = [
        event for event in store.replay()
        if json.dumps(event.data, sort_keys=True).find(agent_id) != -1
    ]
    return {
        f"{i:04d}_{event.kind}": VirtualFileNode(
            f"{i:04d}_{event.kind}",
            lambda event=event: _json(event),
            authorizer=authorizer,
        )
        for i, event in enumerate(events, start=1)
    }


def _memory_dir(memory: MemoryAdapter, authorizer: McpfsAuthorizer) -> DirNode:
    directory = DirNode("memory", authorizer=authorizer)
    directory.add(DynamicDirNode("notes", lambda: {
        name: WritableFileNode(
            name,
            reader=lambda name=name: memory.read_note(name),
            writer=lambda content, cap, name=name: memory.write_note(name, content.decode("utf-8") if isinstance(content, bytes) else content),
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement("memory:write"),
        )
        for name in memory.note_names()
    } | {
        "today.md": WritableFileNode(
            "today.md",
            reader=lambda: memory.read_note("today.md"),
            writer=lambda content, cap: memory.write_note("today.md", content.decode("utf-8") if isinstance(content, bytes) else content),
            authorizer=authorizer,
            write_requirement=McpfsAuthRequirement("memory:write"),
        )
    }, authorizer=authorizer))
    return directory


def _verifiers_dir(runtime: PersistentRuntime, authorizer: McpfsAuthorizer) -> DynamicDirNode:
    def children() -> dict[str, VirtualFileNode]:
        out: dict[str, VirtualFileNode] = {}
        for cycle_id, decision in sorted(getattr(runtime, "_all_decisions", {}).items()):
            out[cycle_id] = VirtualFileNode(
                cycle_id,
                lambda decision=decision: _json([asdict(v) for v in decision.result.verifier_results]),
                authorizer=authorizer,
            )
        return out

    return DynamicDirNode("verifiers", children, authorizer=authorizer)


def _meta_dir(runtime: PersistentRuntime, gate: CapabilityGate, authorizer: McpfsAuthorizer) -> DirNode:
    meta = DirNode("meta", authorizer=authorizer)
    meta.add(VirtualFileNode("gate.json", lambda: _json({
        "type": "CapabilityGate",
        "token_count": len(getattr(gate, "_tokens", {})),
        "revocation_store": type(getattr(gate, "_revocation_store", None)).__name__
        if getattr(gate, "_revocation_store", None) is not None
        else None,
        "audiences": sorted(getattr(gate, "_audiences", set())),
    }), authorizer=authorizer))
    meta.add(VirtualFileNode("runtime.json", lambda: _json({
        "stats": asdict(runtime.stats),
        "pending_count": len(runtime.pending),
        "staged_count": len(runtime.review_staged()),
        "adapter_count": len(getattr(runtime, "_adapters", [])),
    }), authorizer=authorizer))
    return meta


def _default_adapter_name(runtime: PersistentRuntime) -> str:
    configs = getattr(runtime, "_adapters", [])
    return configs[0].adapter.name if configs else "mcpfs"


def _decision_payload(decision: StagedDecision) -> dict[str, Any]:
    return {
        "cycle_id": decision.cycle_id,
        "trigger_ids": list(decision.trigger_ids),
        "adapter_name": decision.adapter_name,
        "ts": decision.ts,
        "committed": decision.committed,
        "winner": {
            "name": decision.winner.name,
            "actions": [asdict(action) for action in decision.winner.actions],
        },
        "result": asdict(decision.result),
    }


__all__ = [
    "ActionsAdapter",
    "AdaptersAdapter",
    "CapabilitiesAdapter",
    "EventsAdapter",
    "McpfsMountConfig",
    "MemoryAdapter",
    "PoliciesAdapter",
    "ToolsAdapter",
    "mount_mcpfs",
]
