from __future__ import annotations

import tempfile
from pathlib import Path

from agent_environment_lab.federation import FederationError, PeerRecord
from agent_environment_lab.skill_manifest import SkillManifest
from agent_environment_lab.v0_runtime import V0Runtime


SEED_A = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
SEED_B = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")


def runtime(base: Path, node_id: str, seed: bytes) -> V0Runtime:
    return V0Runtime.boot({
        "__base_dir__": str(base / node_id),
        "identity": {"agent_id": f"agent:{node_id}", "default_subject": f"agent:{node_id}"},
        "federation": {"node_id": node_id, "signing_key": "hex:" + seed.hex()},
        "audit": {"event_log_path": "events.jsonl"},
        "memory": {"db_path": "memory.sqlite", "vector_index_path": "vectors.json"},
        "runtime": {"issue_default_capability": False},
    })


def register_demo_skill(v0: V0Runtime) -> None:
    v0.skill_registry.register(SkillManifest(
        skill_id="skill.summarize",
        name="Summarize",
        description="Federation demo summarize skill",
        version="1.0.0",
        author_agent_id="agent:demo-author",
        required_capabilities=["text:summarize"],
        allowed_actions=["summarize"],
        tags=["demo"],
    ))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        v0_a = runtime(base, "node_a", SEED_A)
        v0_b = runtime(base, "node_b", SEED_B)
        try:
            node_a = v0_a.federation
            node_b = v0_b.federation
            assert node_a is not None
            assert node_b is not None
            register_demo_skill(v0_b)

            node_a.announce(PeerRecord("node_b", node_b.public_key, "local://node_b", "trusted"))
            node_b.announce(PeerRecord("node_a", node_a.public_key, "local://node_a", "trusted"))
            assert [peer.node_id for peer in node_a.get_peers()] == ["node_b"]
            assert [peer.node_id for peer in node_b.get_peers()] == ["node_a"]
            print("PASS: node_a and node_b announced each other")

            token = node_a.issue_cross_node_token(
                "node_b",
                ("cross_node:delegate", "skill:invoke"),
                ("federation:delegate", "text:summarize"),
            )
            result = node_a.delegate(
                "node_b",
                "skill.summarize",
                {"action": "summarize", "text": "demo"},
                token,
            )
            assert result["status"] == "ok"
            print("PASS: node_a delegated a skill to node_b")

            v0_a.gate.revoke(token.token_id, "demo revoke")
            try:
                node_a.delegate(
                    "node_b",
                    "skill.summarize",
                    {"action": "summarize", "text": "retry"},
                    token,
                )
            except FederationError:
                print("PASS: revoked cross-node token was denied on retry")
            else:
                raise AssertionError("revoked token retry should be denied")

            node_b.handle_revocation_feed(node_a.revocation_events())
            assert v0_b.revocation_store.is_revoked(token.token_id)
            print("PASS: node_a revocation feed propagated to node_b")
        finally:
            v0_b.shutdown()
            v0_a.shutdown()


if __name__ == "__main__":
    main()
