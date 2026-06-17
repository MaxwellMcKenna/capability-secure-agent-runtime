from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.mcpfs import DirNode, Mcpfs, McpfsAuthorizer, McpfsPermissionDenied
from agent_environment_lab.mcpfs_skills import skills_dir
from agent_environment_lab.skill_executor import SkillExecutionError, SkillExecutor
from agent_environment_lab.skill_manifest import SkillManifest, SkillManifestRegistry
from agent_environment_lab.v0_runtime import V0Runtime


KEY = b"skill-marketplace-test-key-32!!"


class SkillMarketplaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.gate = CapabilityGate(signing_key=KEY)
        self.events = EventStore(self.tmp_path / "events.jsonl")
        self.registry = SkillManifestRegistry()
        self.executor = SkillExecutor(self.registry, self.gate, self.events)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def manifest(
        self,
        skill_id: str = "skill.summarize",
        *,
        name: str = "Summarize",
        description: str = "Summarize long notes",
        required: list[str] | None = None,
        actions: list[str] | None = None,
        tags: list[str] | None = None,
    ) -> SkillManifest:
        return SkillManifest(
            skill_id=skill_id,
            name=name,
            description=description,
            version="1.0.0",
            author_agent_id="agent:author",
            required_capabilities=required if required is not None else ["text:summarize"],
            allowed_actions=actions if actions is not None else ["summarize"],
            tags=tags if tags is not None else ["text", "productivity"],
        )

    def token(
        self,
        *,
        grants: tuple[str, ...] = ("text:summarize",),
        allowed: tuple[str, ...] = ("skill:invoke",),
        adapter: str = "skills",
    ) -> str:
        return self.gate.issue(
            subject="agent:test",
            adapter=adapter,
            allowed_actions=allowed,
            granted_capabilities=grants,
        ).token_id

    def fs(self) -> Mcpfs:
        authorizer = McpfsAuthorizer(gate=self.gate, event_store=self.events)
        root = DirNode("", authorizer=authorizer)
        root.add(skills_dir(self.registry, self.executor, authorizer))
        return Mcpfs(root, authorizer=authorizer)

    def event_kinds(self) -> list[str]:
        return [event.kind for event in self.events.replay()]

    def test_register_and_retrieve_manifest(self) -> None:
        manifest = self.manifest()
        self.registry.register(manifest)
        self.assertIs(self.registry.get("skill.summarize"), manifest)

    def test_search_by_tag_and_substring(self) -> None:
        self.registry.register(self.manifest())
        self.registry.register(self.manifest(
            "skill.translate",
            name="Translate",
            description="Translate support messages",
            required=["text:translate"],
            actions=["translate"],
            tags=["text", "language"],
        ))
        self.assertEqual(["skill.translate"], [m.skill_id for m in self.registry.list_by_tag("language")])
        self.assertEqual(["skill.summarize"], [m.skill_id for m in self.registry.search("long notes")])

    def test_deprecate_blocks_invocation(self) -> None:
        self.registry.register(self.manifest())
        self.registry.deprecate("skill.summarize")
        result = self.executor.execute("skill.summarize", self.token(), {"action": "summarize"})
        self.assertEqual("denied", result["status"])
        self.assertIn("deprecated", result["reason"])

    def test_missing_required_capability_is_denied(self) -> None:
        self.registry.register(self.manifest())
        result = self.executor.execute("skill.summarize", self.token(grants=()), {"action": "summarize"})
        self.assertEqual("denied", result["status"])
        self.assertIn("missing required_capabilities", result["reason"])

    def test_valid_token_records_skill_invoked_event(self) -> None:
        self.registry.register(self.manifest())
        result = self.executor.execute("skill.summarize", self.token(), {"action": "summarize", "text": "hello"})
        self.assertEqual({"action": "summarize", "text": "hello"}, result["result"])
        self.assertIn("skill_invoked", self.event_kinds())

    def test_unknown_skill_id_raises_skill_execution_error(self) -> None:
        with self.assertRaises(SkillExecutionError):
            self.executor.execute("skill.missing", self.token(), {})

    def test_list_by_tag_returns_correct_subset(self) -> None:
        self.registry.register(self.manifest())
        self.registry.register(self.manifest(
            "skill.crm.lookup",
            name="CRM Lookup",
            description="Find CRM records",
            required=["crm:read"],
            actions=["crm:read"],
            tags=["crm"],
        ))
        self.assertEqual(["skill.crm.lookup"], [m.skill_id for m in self.registry.list_by_tag("crm")])

    def test_mcpfs_skills_get_returns_registered_skill_ids(self) -> None:
        self.registry.register(self.manifest())
        self.registry.register(self.manifest("skill.translate", actions=["translate"], tags=["text"]))
        self.assertEqual(["skill.summarize", "skill.translate"], json.loads(str(self.fs().cat("/skills"))))

    def test_mcpfs_skill_get_returns_manifest_json(self) -> None:
        self.registry.register(self.manifest())
        payload = json.loads(str(self.fs().cat("/skills/skill.summarize")))
        self.assertEqual("skill.summarize", payload["skill_id"])
        self.assertEqual(["text:summarize"], payload["required_capabilities"])

    def test_mcpfs_skill_invoke_with_valid_token_succeeds(self) -> None:
        self.registry.register(self.manifest())
        fs = self.fs()
        fs.write("/skills/skill.summarize/invoke", json.dumps({"action": "summarize"}), self.token())
        result = json.loads(str(fs.cat("/skills/skill.summarize/invoke")))["last_result"]
        self.assertEqual("ok", result["status"])
        self.assertEqual("skill.summarize", result["skill_id"])

    def test_mcpfs_skill_invoke_with_invalid_token_denied(self) -> None:
        self.registry.register(self.manifest())
        with self.assertRaises(McpfsPermissionDenied):
            self.fs().write("/skills/skill.summarize/invoke", json.dumps({"action": "summarize"}), "missing")

    def test_skill_with_no_required_capabilities_works_with_any_invoke_token(self) -> None:
        self.registry.register(self.manifest(required=[], actions=["inspect"]))
        result = self.executor.execute("skill.summarize", self.token(grants=()), {"action": "inspect"})
        self.assertEqual("ok", result["status"])

    def test_revoked_token_denied_at_invocation(self) -> None:
        self.registry.register(self.manifest())
        token = self.token()
        self.gate.revoke(token, "test")
        result = self.executor.execute("skill.summarize", token, {"action": "summarize"})
        self.assertEqual("denied", result["status"])
        self.assertIn("revoked", result["reason"])

    def test_audit_log_contains_skill_invoked_after_success(self) -> None:
        self.registry.register(self.manifest())
        self.executor.execute("skill.summarize", self.token(), {"action": "summarize"})
        events = self.events.replay()
        self.assertEqual("skill_invoked", events[-1].kind)
        self.assertEqual("skill.summarize", events[-1].data["skill_id"])

    def test_audit_log_contains_skill_denied_after_denial(self) -> None:
        self.registry.register(self.manifest())
        self.executor.execute("skill.summarize", self.token(grants=()), {"action": "summarize"})
        events = self.events.replay()
        self.assertEqual("skill_denied", events[-1].kind)
        self.assertEqual("skill.summarize", events[-1].data["skill_id"])

    def test_requested_action_outside_manifest_allowlist_is_denied(self) -> None:
        self.registry.register(self.manifest(actions=["summarize"]))
        result = self.executor.execute("skill.summarize", self.token(), {"action": "send_email"})
        self.assertEqual("denied", result["status"])
        self.assertIn("allowed_actions", result["reason"])

    def test_v0_runtime_exposes_registry_executor_and_skills_mount(self) -> None:
        runtime = V0Runtime.boot({
            "__base_dir__": str(self.tmp_path),
            "audit": {"event_log_path": "v0_events.jsonl"},
            "memory": {"db_path": "v0_memory.sqlite", "vector_index_path": "v0_vectors.json"},
        })
        try:
            runtime.skill_registry.register(self.manifest())
            token = runtime.issue_capability(
                adapter="skills",
                allowed_actions=("skill:invoke",),
                granted_capabilities=("text:summarize",),
            ).token_id
            self.assertIn("skills", runtime.ls("/"))
            self.assertEqual(["skill.summarize"], json.loads(str(runtime.read("/skills"))))
            runtime.write("/skills/skill.summarize/invoke", json.dumps({"action": "summarize"}), token)
            result = json.loads(str(runtime.read("/skills/skill.summarize/invoke")))["last_result"]
            self.assertEqual("ok", result["status"])
        finally:
            runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
