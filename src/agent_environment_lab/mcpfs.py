"""Filesystem-shaped namespace for the agent substrate.

``mcpfs`` is not a FUSE mount. It is a small in-memory tree that exposes the
lab primitives as paths and routes sensitive operations through the
CapabilityGate. Agents can list, read, write, and stat paths without learning
the concrete Python object graph behind the runtime.
"""
from __future__ import annotations

import json
import posixpath
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Literal

from agent_environment_lab.action_def import ActionDefinition
from agent_environment_lab.capabilities import CapabilityGate, Decision
from agent_environment_lab.event_store import Event, EventStore, now_iso
from agent_environment_lab.models import Action

NodeKind = Literal["dir", "file"]
Content = bytes | str
Reader = Callable[[], Content]
Writer = Callable[[Content, str | None], None]
ChildrenProvider = Callable[[], dict[str, "McpfsNode"]]


class McpfsError(Exception):
    """Base mcpfs exception."""


class McpfsNotFound(McpfsError):
    """A path component was not present in the namespace."""


class McpfsPermissionDenied(McpfsError):
    """The presented capability did not authorize the operation."""


class McpfsIsDirectory(McpfsError):
    """The operation expected a file but found a directory."""


class McpfsNotDirectory(McpfsError):
    """The operation expected a directory but found a file."""


class McpfsReadOnly(McpfsError):
    """The node does not accept writes."""


@dataclass(frozen=True)
class McpfsAuthRequirement:
    """Authorization metadata for a read or write operation."""

    action_kind: str
    adapter_name: str = "mcpfs"
    action_def: ActionDefinition | None = None

    def to_stat(self) -> dict[str, Any]:
        return {
            "action_kind": self.action_kind,
            "adapter": self.adapter_name,
            "required_capabilities": list(self.action_def.required_capabilities)
            if self.action_def is not None
            else [],
        }


class McpfsAuthorizer:
    """Small adapter from namespace operations to CapabilityGate checks."""

    def __init__(
        self,
        gate: CapabilityGate | None = None,
        event_store: EventStore | None = None,
    ) -> None:
        self._gate = gate
        self._store = event_store

    def require(
        self,
        *,
        operation: str,
        path: str,
        requirement: McpfsAuthRequirement | None,
        capability_token: str | None,
        params: dict[str, Any] | None = None,
    ) -> Decision | None:
        if requirement is None:
            return None
        if self._gate is None:
            decision = Decision(
                False,
                "capability gate unavailable",
                requirement.action_kind,
                path,
                capability_token,
            )
        else:
            action = Action(
                kind=requirement.action_kind,
                target_id=path,
                params={"mcpfs_operation": operation, **(params or {})},
                capability_id=capability_token,
            )
            decision = self._gate.authorize_action(
                action,
                requirement.adapter_name,
                requirement.action_def,
                capability_token,
            )
        self._emit(operation, path, requirement, decision)
        if not decision.allowed:
            raise McpfsPermissionDenied(decision.reason)
        return decision

    def audit(
        self,
        *,
        operation: str,
        path: str,
        requirement: McpfsAuthRequirement | None,
        decision: Decision | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self._emit(operation, path, requirement, decision, extra=extra)

    def _emit(
        self,
        operation: str,
        path: str,
        requirement: McpfsAuthRequirement | None,
        decision: Decision | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self._store is None:
            return
        allowed = decision.allowed if decision is not None else True
        payload: dict[str, Any] = {
            "operation": operation,
            "path": path,
            "capability_required": requirement.to_stat() if requirement else None,
            "decision": decision.to_dict() if decision is not None else None,
        }
        if extra:
            payload.update(extra)
        self._store.append(
            Event(
                kind=f"mcpfs_{operation}_{'granted' if allowed else 'denied'}",
                ts=now_iso(),
                data=payload,
            )
        )


class McpfsNode(ABC):
    """Abstract node in the mcpfs tree."""

    def __init__(
        self,
        name: str,
        kind: NodeKind,
        parent: "DirNode | DynamicDirNode | None" = None,
        *,
        owner: str = "runtime",
        read_requirement: McpfsAuthRequirement | None = None,
        write_requirement: McpfsAuthRequirement | None = None,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        self.name = name
        self.kind = kind
        self.parent = parent
        self.owner = owner
        self._read_requirement = read_requirement
        self._write_requirement = write_requirement
        self._authorizer = authorizer or McpfsAuthorizer()
        self._mtime = time.time()

    @abstractmethod
    def list_children(self) -> list[str]:
        """Return child names for a directory."""

    @abstractmethod
    def read(self, capability_token: str | None = None) -> bytes | str:
        """Read file contents."""

    @abstractmethod
    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        """Write file contents or trigger a virtual action."""

    def stat(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "size": self._stat_size(),
            "mtime": self._mtime,
            "type": self.kind,
            "owner": self.owner,
            "capability_required": {
                "read": self._read_requirement.to_stat() if self._read_requirement else None,
                "write": self._write_requirement.to_stat() if self._write_requirement else None,
            },
        }

    @property
    def path(self) -> str:
        if self.parent is None:
            return "/"
        parent_path = self.parent.path.rstrip("/")
        return f"{parent_path}/{self.name}" if parent_path else f"/{self.name}"

    def touch(self) -> None:
        self._mtime = time.time()

    def _authorize_read(self, capability_token: str | None) -> None:
        self._authorizer.require(
            operation="read",
            path=self.path,
            requirement=self._read_requirement,
            capability_token=capability_token,
        )

    def _authorize_write(
        self,
        capability_token: str | None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self._authorizer.require(
            operation="write",
            path=self.path,
            requirement=self._write_requirement,
            capability_token=capability_token,
            params=params,
        )

    def _stat_size(self) -> int:
        if self.kind == "dir":
            return len(self.list_children())
        try:
            content = self.read(None)
        except Exception:
            return 0
        return len(content if isinstance(content, bytes) else content.encode("utf-8"))


class DirNode(McpfsNode):
    """In-memory directory with child nodes keyed by name."""

    def __init__(
        self,
        name: str,
        parent: "DirNode | DynamicDirNode | None" = None,
        *,
        owner: str = "runtime",
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        super().__init__(name, "dir", parent, owner=owner, authorizer=authorizer)
        self._children: dict[str, McpfsNode] = {}

    def add(self, child: McpfsNode) -> McpfsNode:
        child.parent = self
        self._children[child.name] = child
        self.touch()
        return child

    def remove(self, name: str) -> None:
        if name not in self._children:
            raise McpfsNotFound(name)
        del self._children[name]
        self.touch()

    def child(self, name: str) -> McpfsNode:
        try:
            return self._children[name]
        except KeyError as exc:
            raise McpfsNotFound(name) from exc

    def list_children(self) -> list[str]:
        return sorted(self._children)

    def read(self, capability_token: str | None = None) -> bytes | str:
        raise McpfsIsDirectory(self.path)

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        raise McpfsIsDirectory(self.path)


class DynamicDirNode(McpfsNode):
    """Directory whose children are generated from a backing source."""

    def __init__(
        self,
        name: str,
        provider: ChildrenProvider,
        parent: DirNode | "DynamicDirNode" | None = None,
        *,
        owner: str = "runtime",
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        super().__init__(name, "dir", parent, owner=owner, authorizer=authorizer)
        self._provider = provider

    def children(self) -> dict[str, McpfsNode]:
        children = self._provider()
        for child in children.values():
            child.parent = self
        return children

    def child(self, name: str) -> McpfsNode:
        children = self.children()
        try:
            return children[name]
        except KeyError as exc:
            raise McpfsNotFound(name) from exc

    def list_children(self) -> list[str]:
        return sorted(self.children())

    def read(self, capability_token: str | None = None) -> bytes | str:
        raise McpfsIsDirectory(self.path)

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        raise McpfsIsDirectory(self.path)


class VirtualFileNode(McpfsNode):
    """Read-only file whose contents are computed on every read."""

    def __init__(
        self,
        name: str,
        reader: Reader,
        parent: DirNode | DynamicDirNode | None = None,
        *,
        owner: str = "runtime",
        read_requirement: McpfsAuthRequirement | None = None,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        super().__init__(
            name,
            "file",
            parent,
            owner=owner,
            read_requirement=read_requirement,
            authorizer=authorizer,
        )
        self._reader = reader

    def list_children(self) -> list[str]:
        raise McpfsNotDirectory(self.path)

    def read(self, capability_token: str | None = None) -> bytes | str:
        self._authorize_read(capability_token)
        return self._reader()

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        raise McpfsReadOnly(self.path)


class WritableFileNode(McpfsNode):
    """File whose writes are authorized and routed to a backing handler."""

    def __init__(
        self,
        name: str,
        *,
        reader: Reader | None = None,
        writer: Writer | None = None,
        parent: DirNode | DynamicDirNode | None = None,
        owner: str = "runtime",
        read_requirement: McpfsAuthRequirement | None = None,
        write_requirement: McpfsAuthRequirement | None = None,
        authorizer: McpfsAuthorizer | None = None,
        initial: bytes | str = "",
    ) -> None:
        super().__init__(
            name,
            "file",
            parent,
            owner=owner,
            read_requirement=read_requirement,
            write_requirement=write_requirement,
            authorizer=authorizer,
        )
        self._reader = reader
        self._writer = writer
        self._content = initial

    def list_children(self) -> list[str]:
        raise McpfsNotDirectory(self.path)

    def read(self, capability_token: str | None = None) -> bytes | str:
        self._authorize_read(capability_token)
        if self._reader is not None:
            return self._reader()
        return self._content

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        self._authorize_write(capability_token, {"size": _content_size(content)})
        if self._writer is not None:
            self._writer(content, capability_token)
        else:
            self._content = content
        self.touch()


class CommitFileNode(VirtualFileNode):
    """File whose write commits or rejects a staged runtime decision."""

    def __init__(
        self,
        name: str,
        reader: Reader,
        commit: Callable[[str | None], Any],
        reject: Callable[[str | None], Any],
        parent: DirNode | DynamicDirNode | None = None,
        *,
        owner: str = "runtime",
        write_requirement: McpfsAuthRequirement | None = None,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        super().__init__(name, reader, parent, owner=owner, authorizer=authorizer)
        self._write_requirement = write_requirement
        self._commit = commit
        self._reject = reject
        self.last_result: Any | None = None

    def write(self, content: bytes | str, capability_token: str | None = None) -> None:
        command = _to_text(content).strip().lower()
        if command not in {"commit", "reject"}:
            raise ValueError("commit file accepts only 'commit' or 'reject'")
        self._authorize_write(capability_token, {"command": command})
        if command == "commit":
            self.last_result = self._commit(capability_token)
        else:
            self.last_result = self._reject(capability_token)
        self.touch()


class InvokeFileNode(WritableFileNode):
    """Writable endpoint for tool invocation."""

    def __init__(
        self,
        name: str,
        invoker: Callable[[dict[str, Any], str | None, str], Any],
        parent: DirNode | DynamicDirNode | None = None,
        *,
        owner: str = "runtime",
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        self.last_result: Any | None = None
        self._invoker = invoker
        super().__init__(
            name,
            reader=self._read_last,
            writer=self._write_args,
            parent=parent,
            owner=owner,
            authorizer=authorizer,
        )

    def _read_last(self) -> str:
        return _json({"last_result": self.last_result})

    def _write_args(self, content: bytes | str, capability_token: str | None) -> None:
        text = _to_text(content).strip()
        args = json.loads(text) if text else {}
        if not isinstance(args, dict):
            raise ValueError("tool invocation arguments must be a JSON object")
        self.last_result = self._invoker(args, capability_token, self.path)


class Mcpfs:
    """Path resolver and operation facade for an mcpfs tree."""

    def __init__(self, root: DirNode, *, authorizer: McpfsAuthorizer | None = None) -> None:
        if root.name not in {"", "/"}:
            raise ValueError("root node name must be '' or '/'")
        self.root = root
        self.authorizer = authorizer or McpfsAuthorizer()

    def resolve(self, path: str) -> McpfsNode:
        normalized = normalize_path(path)
        if normalized == "/":
            return self.root
        node: McpfsNode = self.root
        for part in normalized.strip("/").split("/"):
            if isinstance(node, DirNode):
                node = node.child(part)
            elif isinstance(node, DynamicDirNode):
                node = node.child(part)
            else:
                raise McpfsNotDirectory(node.path)
        return node

    def ls(self, path: str = "/") -> list[str]:
        node = self.resolve(path)
        if node.kind != "dir":
            raise McpfsNotDirectory(path)
        return node.list_children()

    def cat(self, path: str, capability_token: str | None = None) -> bytes | str:
        node = self.resolve(path)
        return node.read(capability_token)

    def write(
        self,
        path: str,
        content: bytes | str,
        capability_token: str | None = None,
    ) -> None:
        node = self.resolve(path)
        node.write(content, capability_token)

    def stat(self, path: str) -> dict[str, Any]:
        return self.resolve(path).stat()

    def walk(self, path: str = "/", *, max_depth: int | None = None) -> list[dict[str, Any]]:
        start = self.resolve(path)
        out: list[dict[str, Any]] = []

        def visit(node: McpfsNode, depth: int) -> None:
            out.append(node.stat())
            if node.kind != "dir":
                return
            if max_depth is not None and depth >= max_depth:
                return
            for name in node.list_children():
                child = node.child(name) if isinstance(node, (DirNode, DynamicDirNode)) else None
                if child is not None:
                    visit(child, depth + 1)

        visit(start, 0)
        return out

    def manifest(self, path: str = "/", *, max_depth: int | None = None) -> str:
        return _json(self.walk(path, max_depth=max_depth))


def normalize_path(path: str) -> str:
    if not path:
        return "/"
    normalized = posixpath.normpath("/" + path.strip())
    if normalized == "//":
        return "/"
    return normalized


def attach(parent: DirNode, child: McpfsNode) -> McpfsNode:
    return parent.add(child)


def text_file(
    name: str,
    content: str,
    parent: DirNode | DynamicDirNode | None = None,
    *,
    authorizer: McpfsAuthorizer | None = None,
) -> VirtualFileNode:
    return VirtualFileNode(name, lambda: content, parent, authorizer=authorizer)


def json_file(
    name: str,
    value: Callable[[], Any] | Any,
    parent: DirNode | DynamicDirNode | None = None,
    *,
    authorizer: McpfsAuthorizer | None = None,
    read_requirement: McpfsAuthRequirement | None = None,
) -> VirtualFileNode:
    def reader() -> str:
        raw = value() if callable(value) else value
        return _json(raw)

    return VirtualFileNode(
        name,
        reader,
        parent,
        authorizer=authorizer,
        read_requirement=read_requirement,
    )


def _json(value: Any) -> str:
    return json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n"


def _jsonl(rows: Iterable[Any]) -> str:
    return "".join(json.dumps(_jsonable(row), sort_keys=True) + "\n" for row in rows)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return value


def _to_text(content: bytes | str) -> str:
    return content.decode("utf-8") if isinstance(content, bytes) else content


def _content_size(content: bytes | str) -> int:
    return len(content if isinstance(content, bytes) else content.encode("utf-8"))


__all__ = [
    "CommitFileNode",
    "DirNode",
    "DynamicDirNode",
    "InvokeFileNode",
    "Mcpfs",
    "McpfsAuthRequirement",
    "McpfsAuthorizer",
    "McpfsError",
    "McpfsIsDirectory",
    "McpfsNode",
    "McpfsNotDirectory",
    "McpfsNotFound",
    "McpfsPermissionDenied",
    "McpfsReadOnly",
    "VirtualFileNode",
    "WritableFileNode",
    "_json",
    "_jsonl",
    "attach",
    "json_file",
    "normalize_path",
    "text_file",
]
