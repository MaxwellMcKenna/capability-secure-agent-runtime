from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.federation import FederationError, PeerRecord
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.skill_manifest import SkillManifest
from agent_environment_lab.v0_runtime import V0Runtime


SEED_A = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
SEED_B = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
SEED_C = bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")


class FederationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.runtimes: list[V0Runtime] = []
        self.runtime_a = self._runtime("node_a", SEED_A)
        self.runtime_b = self._runtime("node_b", SEED_B)
        self.node_a = self.runtime_a.federation
        self.node_b = self.runtime_b.federation
        assert self.node_a is not None
        assert self.node_b is not None

    def tearDown(self) -> None:
        for runtime in reversed(self.runtimes):
            runtime.shutdown()
        self.tmp.cleanup()

    def _runtime(self, node_id: str, seed: bytes) -> V0Runtime:
        path = self.tmp_path / node_id
        runtime = V0Runtime.boot({
            "__base_dir__": str(path),
            "identity": {"agent_id": f"agent:{node_id}", "default_subject": f"agent:{node_id}"},
            "federation": {"node_id": node_id, "signing_key": "hex:" + seed.hex()},
            "audit": {"event_log_path": "events.jsonl"},
            "memory": {"db_path": "memory.sqlite", "vector_index_path": "vectors.json"},
            "runtime": {"issue_default_capability": False},
        })
        self.runtimes.append(runtime)
        return runtime

    def _announce(self, *, a_to_b: str = "trusted", b_to_a: str = "trusted") -> None:
        self.node_a.announce(PeerRecord("node_b", self.node_b.public_key, "local://node_b", a_to_b))
        self.node_b.announce(PeerRecord("node_a", self.node_a.public_key, "local://node_a", b_to_a))

    def _register_skill(
        self,
        runtime: V0Runtime,
        *,
        skill_id: str = "skill.summarize",
        capability: str = "text:summarize",
        action: str = "summarize",
        tags: list[str] | None = None,
    ) -> None:
        runtime.skill_registry.register(SkillManifest(
            skill_id=skill_id,
            name=skill_id,
            description=f"{skill_id} test skill",
            version="1.0.0",
            author_agent_id="agent:author",
            required_capabilities=[capability],
            allowed_actions=[action],
            tags=tags or ["test"],
        ))

    def _token(self, target: str = "node_b", *, ttl_seconds: int = 300):
        return self.node_a.issue_cross_node_token(
            target,
            ("cross_node:delegate", "skill:invoke"),
            ("federation:delegate", "text:summarize"),
            ttl_seconds=ttl_seconds,
        )

    def _delegate_ok(self, token=None) -> dict:
        self._register_skill(self.runtime_b)
        return self.node_a.delegate(
            "node_b",
            "skill.summarize",
            {"action": "summarize", "text": "hello"},
            token or self._token(),
        )

    def test_announce_peer_and_get_peers(self) -> None:
        self._announce()
        peers = self.node_a.get_peers()
        self.assertEqual(["node_b"], [peer.node_id for peer in peers])
        self.assertEqual("trusted", peers[0].trust_level)

    def test_issue_cross_node_token_has_target_node_caveat(self) -> None:
        self._announce()
        token = self._token()
        self.assertEqual("EdDSA", token.alg)
        self.assertIn("target_node:node_b", token.caveats)

    def test_delegate_succeeds_with_valid_token_and_known_peer(self) -> None:
        self._announce()
        result = self._delegate_ok()
        self.assertEqual("ok", result["status"])
        self.assertEqual("skill.summarize", result["skill_id"])

    def test_delegate_denied_without_cross_node_delegate_action(self) -> None:
        self._announce()
        self._register_skill(self.runtime_b)
        token = self.node_a.issue_cross_node_token(
            "node_b",
            ("skill:invoke",),
            ("federation:delegate", "text:summarize"),
        )
        with self.assertRaises(FederationError):
            self.node_a.delegate("node_b", "skill.summarize", {"action": "summarize"}, token)

    def test_delegate_denied_when_target_peer_unknown(self) -> None:
        self._register_skill(self.runtime_b)
        token = self.runtime_a.gate.issue(
            subject="agent:node_a",
            adapter="*",
            allowed_actions=("cross_node:delegate", "skill:invoke"),
            granted_capabilities=("federation:delegate", "text:summarize"),
        )
        with self.assertRaises(FederationError):
            self.node_a.delegate("node_b", "skill.summarize", {"action": "summarize"}, token)

    def test_revoke_peer_removes_peer_and_revokes_tokens_issued_to_it(self) -> None:
        self._announce()
        token = self._token()
        self.node_a.revoke_peer("node_b")
        self.assertEqual([], self.node_a.get_peers())
        self.assertTrue(self.runtime_a.revocation_store.is_revoked(token.token_id))

    def test_revoked_peer_delegation_attempt_is_denied(self) -> None:
        self._announce()
        token = self._token()
        self._register_skill(self.runtime_b)
        self.node_b.revoke_peer("node_a")
        with self.assertRaises(FederationError):
            self.node_a.delegate("node_b", "skill.summarize", {"action": "summarize"}, token)

    def test_handle_revocation_feed_revokes_matching_tokens_locally(self) -> None:
        self._announce()
        token = self._token()
        self._delegate_ok(token)
        self.runtime_a.gate.revoke(token.token_id, "source revoked")
        self.node_b.handle_revocation_feed(self.node_a.revocation_events())
        self.assertTrue(self.runtime_b.revocation_store.is_revoked(token.token_id))

    def test_wrong_target_node_caveat_is_denied(self) -> None:
        self._announce()
        runtime_c = self._runtime("node_c", SEED_C)
        node_c = runtime_c.federation
        assert node_c is not None
        self.node_a.announce(PeerRecord("node_c", node_c.public_key, "local://node_c", "trusted"))
        node_c.announce(PeerRecord("node_a", self.node_a.public_key, "local://node_a", "trusted"))
        self._register_skill(runtime_c)
        token = self._token("node_b")
        with self.assertRaises(FederationError):
            self.node_a.delegate("node_c", "skill.summarize", {"action": "summarize"}, token)

    def test_expired_cross_node_token_is_denied(self) -> None:
        self._announce()
        token = self._token(ttl_seconds=-1)
        self._register_skill(self.runtime_b)
        with self.assertRaises(FederationError):
            self.node_a.delegate("node_b", "skill.summarize", {"action": "summarize"}, token)

    def test_mcpfs_federation_lists_known_peers(self) -> None:
        self._announce()
        self.assertEqual(["node_b"], json.loads(str(self.runtime_a.read("/federation"))))

    def test_mcpfs_federation_peer_record(self) -> None:
        self._announce()
        payload = json.loads(str(self.runtime_a.read("/federation/node_b")))
        self.assertEqual("node_b", payload["node_id"])
        self.assertEqual("trusted", payload["trust_level"])
        self.assertIn("last_seen", payload)

    def test_mcpfs_delegate_with_valid_token_succeeds(self) -> None:
        self._announce()
        self._register_skill(self.runtime_b)
        token = self._token()
        self.runtime_a.write(
            "/federation/node_b/delegate",
            json.dumps({"skill_id": "skill.summarize", "args": {"action": "summarize"}}),
            token.token_id,
        )
        result = json.loads(str(self.runtime_a.read("/federation/node_b/delegate")))["last_result"]
        self.assertEqual("ok", result["status"])

    def test_mcpfs_delegate_with_invalid_token_denied(self) -> None:
        self._announce()
        self._register_skill(self.runtime_b)
        with self.assertRaises(McpfsPermissionDenied):
            self.runtime_a.write(
                "/federation/node_b/delegate",
                json.dumps({"skill_id": "skill.summarize", "args": {"action": "summarize"}}),
                "missing",
            )

    def test_mcpfs_revocation_feed_returns_events(self) -> None:
        self._announce()
        token = self._token()
        self.runtime_a.gate.revoke(token.token_id, "test feed")
        events = json.loads(str(self.runtime_a.read("/federation/revocation-feed")))
        self.assertEqual(token.token_id, events[-1]["token_id"])
        self.assertEqual("node_a", events[-1]["issuer"])

    def test_two_nodes_complete_round_trip_delegation(self) -> None:
        self._announce()
        self._register_skill(self.runtime_a)
        self._register_skill(self.runtime_b)
        token_ab = self._token()
        token_ba = self.node_b.issue_cross_node_token(
            "node_a",
            ("cross_node:delegate", "skill:invoke"),
            ("federation:delegate", "text:summarize"),
        )
        result_ab = self.node_a.delegate("node_b", "skill.summarize", {"action": "summarize"}, token_ab)
        result_ba = self.node_b.delegate("node_a", "skill.summarize", {"action": "summarize"}, token_ba)
        self.assertEqual("ok", result_ab["status"])
        self.assertEqual("ok", result_ba["status"])

    def test_revocation_propagates_across_nodes(self) -> None:
        self._announce()
        token = self._token()
        self._delegate_ok(token)
        self.runtime_a.gate.revoke(token.token_id, "propagate")
        self.node_b.handle_revocation_feed(json.loads(str(self.runtime_a.read("/federation/revocation-feed"))))
        self.assertTrue(self.runtime_b.revocation_store.is_revoked(token.token_id))

    def test_untrusted_peer_cannot_invoke_trusted_authority_skill(self) -> None:
        self._announce(b_to_a="untrusted")
        self._register_skill(
            self.runtime_b,
            skill_id="skill.admin",
            capability="trusted:authority",
            action="admin",
            tags=["admin"],
        )
        token = self.node_a.issue_cross_node_token(
            "node_b",
            ("cross_node:delegate", "skill:invoke"),
            ("federation:delegate", "trusted:authority"),
        )
        with self.assertRaises(FederationError):
            self.node_a.delegate("node_b", "skill.admin", {"action": "admin"}, token)


if __name__ == "__main__":
    unittest.main()
