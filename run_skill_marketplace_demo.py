from __future__ import annotations

import tempfile
from pathlib import Path

from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.skill_executor import SkillExecutor
from agent_environment_lab.skill_manifest import SkillManifest, SkillManifestRegistry


KEY = b"skill-marketplace-demo-key-32!!"


def manifest(skill_id: str, name: str, capability: str, action: str, tags: list[str]) -> SkillManifest:
    return SkillManifest(
        skill_id=skill_id,
        name=name,
        description=f"{name} demo skill",
        version="1.0.0",
        author_agent_id="agent:demo-author",
        required_capabilities=[capability],
        allowed_actions=[action],
        tags=tags,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        gate = CapabilityGate(signing_key=KEY)
        events = EventStore(Path(tmp) / "events.jsonl")
        registry = SkillManifestRegistry()
        executor = SkillExecutor(registry, gate, events)

        registry.register(manifest("skill.summarize", "Summarize", "text:summarize", "summarize", ["text"]))
        registry.register(manifest("skill.translate", "Translate", "text:translate", "translate", ["text"]))
        registry.register(manifest("skill.crm_lookup", "CRM Lookup", "crm:read", "crm:read", ["crm"]))
        assert [skill.skill_id for skill in registry.list_all()] == [
            "skill.crm_lookup",
            "skill.summarize",
            "skill.translate",
        ]
        print("PASS: registered 3 skills and listed them")

        valid = gate.issue(
            subject="agent:demo",
            adapter="skills",
            allowed_actions=("skill:invoke",),
            granted_capabilities=("text:summarize",),
        ).token_id
        success = executor.execute("skill.summarize", valid, {"action": "summarize", "text": "demo"})
        assert success["status"] == "ok"
        print("PASS: invoked skill with valid token")

        insufficient = gate.issue(
            subject="agent:demo",
            adapter="skills",
            allowed_actions=("skill:invoke",),
            granted_capabilities=(),
        ).token_id
        denied = executor.execute("skill.summarize", insufficient, {"action": "summarize"})
        assert denied["status"] == "denied"
        print("PASS: insufficient token was denied")

        registry.deprecate("skill.summarize")
        deprecated = executor.execute("skill.summarize", valid, {"action": "summarize"})
        assert deprecated["status"] == "denied"
        print("PASS: deprecated skill invocation was denied")


if __name__ == "__main__":
    main()
