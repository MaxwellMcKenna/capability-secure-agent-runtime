"""mcpfs reference surface demo."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from agent_environment_lab.adapters import FixtureAdapter
from agent_environment_lab.capabilities import CapabilityGate, FileBackedRevocationStore
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.domains.triage.policies import triage_policies
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.mcpfs_adapters import MemoryAdapter, mount_mcpfs
from agent_environment_lab.models import Entity
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime

DEMO_DIR = Path("data/mcpfs_demo")


def main() -> int:
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    store = EventStore(DEMO_DIR / "events.jsonl")
    gate = CapabilityGate(revocation_store=FileBackedRevocationStore(DEMO_DIR / "revocations.jsonl"))
    fixture = _fixture_adapter()
    runtime = PersistentRuntime(
        event_store=store,
        adapters=[AdapterConfig(fixture)],
        auto_commit_threshold=999.0,
        weight_profile_path=DEMO_DIR / "weights.json",
        capability_gate=gate,
    )
    runtime.run_once()

    token = gate.issue(
        subject="agent:local",
        adapter="mcpfs",
        allowed_actions=("memory:write",),
        granted_capabilities=("memory:write",),
        ttl_seconds=900,
    )
    fs = mount_mcpfs(runtime, gate, event_store=store, memory=MemoryAdapter())

    print("=== mcpfs demo ===")
    tools = fs.ls("/tools")
    print("tools:", ", ".join(tools[:5]))
    assert "triage.draft_reply" in tools
    print("PASS: /tools includes triage.draft_reply")

    token_json = json.loads(str(fs.cat(f"/capabilities/{token.token_id}")))
    assert token_json["token_id"] == token.token_id
    assert token_json["granted_capabilities"] == ["memory:write"]
    print("PASS: capability token JSON round-trips")

    try:
        fs.write("/memory/notes/today.md", "unauthorized\n")
    except McpfsPermissionDenied:
        print("PASS: unauthenticated memory write denied")
    else:
        raise AssertionError("memory write without token should be denied")

    fs.write("/memory/notes/today.md", "authorized note\n", token.token_id)
    assert str(fs.cat("/memory/notes/today.md")) == "authorized note\n"
    print("PASS: authenticated memory write succeeds")

    events = str(fs.cat("/events/recent"))
    assert "mcpfs_write_denied" in events
    assert "mcpfs_write_granted" in events
    print("PASS: /events/recent shows denied and granted mcpfs operations")

    manifest = fs.walk("/", max_depth=3)
    print(f"manifest entries: {len(manifest)}")
    for entry in manifest[:16]:
        print(f"  {entry['type']:4} {entry['path']}")
    assert any(entry["path"] == "/meta/gate.json" for entry in manifest)
    print("PASS: namespace manifest includes /meta/gate.json")
    return 0


def _fixture_adapter() -> FixtureAdapter:
    fixture = FixtureAdapter([
        Entity(
            entity_id="msg_mcpfs_001",
            entity_type="message",
            attrs={
                "incoming": True,
                "from": "demo@example.test",
                "subject": "Need help with account export",
                "body": "Please help me review an export request.",
                "priority": "high",
                "requires_identity_verification": True,
                "contains_sensitive_data_request": True,
                "triaged": False,
            },
        )
    ])
    fixture.action_definitions = triage_definitions  # type: ignore[attr-defined]
    fixture.policy_rules = triage_policies  # type: ignore[attr-defined]
    return fixture


if __name__ == "__main__":
    raise SystemExit(main())
