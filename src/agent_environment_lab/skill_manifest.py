"""Skill manifests and registry for the least-authority marketplace."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


_SEMVER = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass
class SkillManifest:
    """Declarative authority boundary for a marketplace skill."""

    skill_id: str
    name: str
    description: str
    version: str
    author_agent_id: str
    required_capabilities: list[str]
    allowed_actions: list[str]
    tags: list[str]
    deprecated: bool = False
    created_at: datetime = field(default_factory=_now)

    def __post_init__(self) -> None:
        if not self.skill_id:
            raise ValueError("skill_id is required")
        if not _SEMVER.fullmatch(self.version):
            raise ValueError(f"version must be semver-like: {self.version!r}")
        self.required_capabilities = [str(value) for value in self.required_capabilities]
        self.allowed_actions = [str(value) for value in self.allowed_actions]
        self.tags = [str(value) for value in self.tags]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "author_agent_id": self.author_agent_id,
            "required_capabilities": list(self.required_capabilities),
            "allowed_actions": list(self.allowed_actions),
            "tags": list(self.tags),
            "deprecated": self.deprecated,
            "created_at": _iso(self.created_at),
        }


class SkillManifestRegistry:
    """In-memory skill catalog."""

    def __init__(self) -> None:
        self._manifests: dict[str, SkillManifest] = {}

    def register(self, manifest: SkillManifest) -> SkillManifest:
        self._manifests[manifest.skill_id] = manifest
        return manifest

    def get(self, skill_id: str) -> SkillManifest | None:
        return self._manifests.get(skill_id)

    def list_all(self) -> list[SkillManifest]:
        return [self._manifests[skill_id] for skill_id in sorted(self._manifests)]

    def list_by_tag(self, tag: str) -> list[SkillManifest]:
        return [
            manifest
            for manifest in self.list_all()
            if tag in manifest.tags
        ]

    def deprecate(self, skill_id: str) -> SkillManifest:
        manifest = self._manifests.get(skill_id)
        if manifest is None:
            raise KeyError(skill_id)
        manifest.deprecated = True
        return manifest

    def search(self, query: str) -> list[SkillManifest]:
        needle = query.casefold()
        if not needle:
            return self.list_all()
        return [
            manifest
            for manifest in self.list_all()
            if needle in " ".join([
                manifest.name,
                manifest.description,
                " ".join(manifest.tags),
            ]).casefold()
        ]


__all__ = ["SkillManifest", "SkillManifestRegistry"]
