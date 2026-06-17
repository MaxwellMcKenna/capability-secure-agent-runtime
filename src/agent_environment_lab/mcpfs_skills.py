"""mcpfs projection for the skill marketplace."""
from __future__ import annotations

from typing import Any, Callable

from agent_environment_lab.mcpfs import (
    DirNode,
    DynamicDirNode,
    InvokeFileNode,
    Mcpfs,
    McpfsAuthorizer,
    McpfsPermissionDenied,
    VirtualFileNode,
    _json,
)
from agent_environment_lab.skill_executor import SkillExecutionError, SkillExecutor
from agent_environment_lab.skill_manifest import SkillManifestRegistry


class ReadableDynamicDirNode(DynamicDirNode):
    """Dynamic directory that also has a JSON representation for GET-style reads."""

    def __init__(
        self,
        name: str,
        reader: Callable[[], bytes | str],
        provider: Callable[[], dict[str, Any]],
        *,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        super().__init__(name, provider, authorizer=authorizer)
        self._reader = reader

    def read(self, capability_token: str | None = None) -> bytes | str:
        return self._reader()


class SkillsAdapter:
    """Expose skill discovery and invocation under /skills."""

    def __init__(
        self,
        registry: SkillManifestRegistry,
        executor: SkillExecutor,
        authorizer: McpfsAuthorizer | None = None,
    ) -> None:
        self._registry = registry
        self._executor = executor
        self._authorizer = authorizer or McpfsAuthorizer()
        self._last_results: dict[str, Any] = {}

    def mount(self) -> DynamicDirNode:
        return ReadableDynamicDirNode("skills", self._skill_ids_json, self._children, authorizer=self._authorizer)

    def _children(self) -> dict[str, DynamicDirNode]:
        return {
            manifest.skill_id: self._skill_dir(manifest.skill_id)
            for manifest in self._registry.list_all()
        }

    def _skill_dir(self, skill_id: str) -> DynamicDirNode:
        return ReadableDynamicDirNode(
            skill_id,
            lambda skill_id=skill_id: _json(self._manifest_payload(skill_id)),
            lambda skill_id=skill_id: self._skill_children(skill_id),
            authorizer=self._authorizer,
        )

    def _skill_children(self, skill_id: str) -> dict[str, Any]:
        invoke = InvokeFileNode(
            "invoke",
            lambda args, cap, path, skill_id=skill_id: self.invoke(skill_id, args, cap),
            authorizer=self._authorizer,
        )
        invoke.last_result = self._last_results.get(skill_id)
        return {
            "manifest.json": VirtualFileNode(
                "manifest.json",
                lambda skill_id=skill_id: _json(self._manifest_payload(skill_id)),
                authorizer=self._authorizer,
            ),
            "invoke": invoke,
            "reviews": VirtualFileNode("reviews", lambda: _json([]), authorizer=self._authorizer),
        }

    def invoke(self, skill_id: str, args: dict[str, Any], capability_token: str | None) -> dict[str, Any]:
        try:
            result = self._executor.execute(skill_id, capability_token, args)
        except SkillExecutionError:
            raise
        if result.get("status") != "ok":
            raise McpfsPermissionDenied(str(result.get("reason") or "skill invocation denied"))
        self._last_results[skill_id] = result
        return result

    def _skill_ids_json(self) -> str:
        return _json([manifest.skill_id for manifest in self._registry.list_all()])

    def _manifest_payload(self, skill_id: str) -> dict[str, Any]:
        manifest = self._registry.get(skill_id)
        if manifest is None:
            raise SkillExecutionError(f"unknown skill_id: {skill_id}")
        return manifest.to_dict()


def skills_dir(
    registry: SkillManifestRegistry,
    executor: SkillExecutor,
    authorizer: McpfsAuthorizer | None = None,
) -> DynamicDirNode:
    return SkillsAdapter(registry, executor, authorizer).mount()


def mount_skills(
    target: Mcpfs | DirNode,
    registry: SkillManifestRegistry,
    executor: SkillExecutor,
    authorizer: McpfsAuthorizer | None = None,
) -> Mcpfs | DirNode:
    root = target.root if isinstance(target, Mcpfs) else target
    try:
        root.remove("skills")
    except Exception:
        pass
    root.add(skills_dir(registry, executor, authorizer))
    return target


__all__ = ["SkillsAdapter", "mount_skills", "skills_dir"]
