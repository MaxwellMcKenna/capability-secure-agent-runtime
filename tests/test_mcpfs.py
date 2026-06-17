from __future__ import annotations

import inspect
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from agent_environment_lab.adapters import FixtureAdapter
from agent_environment_lab.capabilities import CapabilityGate, FileBackedRevocationStore
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.domains.triage.policies import triage_policies
from agent_environment_lab.event_store import EventStore
from agent_environment_lab.mcpfs import (
    DirNode,
    Mcpfs,
    McpfsIsDirectory,
    McpfsPermissionDenied,
    McpfsReadOnly,
    VirtualFileNode,
    WritableFileNode,
    normalize_path,
)
from agent_environment_lab.mcpfs_adapters import MemoryAdapter, mount_mcpfs
from agent_environment_lab.mcpfs_cli import build_parser, main as cli_main
from agent_environment_lab.models import Entity
from agent_environment_lab.runtime import AdapterConfig, PersistentRuntime


def _fixture() -> FixtureAdapter:
    adapter = FixtureAdapter([
        Entity(
            entity_id="msg_test_001",
            entity_type="message",
            attrs={
                "incoming": True,
                "from": "test@example.com",
                "subject": "Need help",
                "body": "hello",
                "priority": "high",
                "requires_identity_verification": True,
                "contains_sensitive_data_request": True,
                "triaged": False,
            },
        )
    ])
    adapter.action_definitions = triage_definitions  # type: ignore[attr-defined]
    adapter.policy_rules = triage_policies  # type: ignore[attr-defined]
    return adapter


def _runtime(tmp_path: Path):
    store = EventStore(tmp_path / "events.jsonl")
    revocations = FileBackedRevocationStore(tmp_path / "revocations.jsonl")
    gate = CapabilityGate(revocation_store=revocations)
    runtime = PersistentRuntime(
        event_store=store,
        adapters=[AdapterConfig(_fixture())],
        auto_commit_threshold=999.0,
        weight_profile_path=tmp_path / "weights.json",
        capability_gate=gate,
    )
    runtime.run_once()
    memory = MemoryAdapter()
    fs = mount_mcpfs(runtime, gate, event_store=store, memory=memory)
    return fs, gate, runtime, store, memory


def _memory_token(gate: CapabilityGate) -> str:
    return gate.issue(
        subject="agent:local",
        adapter="mcpfs",
        allowed_actions=("memory:write",),
        granted_capabilities=("memory:write",),
    ).token_id


def _tool_token(gate: CapabilityGate, *, action: str = "draft_reply", grant: str = "triage:write_draft") -> str:
    return gate.issue(
        subject="agent:local",
        adapter="fixture",
        allowed_actions=(action,),
        granted_capabilities=(grant,),
        target_ids=("msg_test_001",),
    ).token_id


def test_normalize_path_cleans_relative_segments() -> None:
    assert normalize_path("tools/../memory/notes/./today.md") == "/memory/notes/today.md"


def test_dir_node_lists_children_sorted() -> None:
    root = DirNode("")
    root.add(VirtualFileNode("b", lambda: "b"))
    root.add(VirtualFileNode("a", lambda: "a"))
    assert root.list_children() == ["a", "b"]


def test_virtual_file_refreshes_on_every_read() -> None:
    value = {"n": 0}
    node = VirtualFileNode("counter", lambda: str(value["n"]))
    assert node.read() == "0"
    value["n"] = 2
    assert node.read() == "2"


def test_writable_file_stores_content() -> None:
    node = WritableFileNode("note")
    node.write("hello")
    assert node.read() == "hello"


def test_reading_directory_raises() -> None:
    try:
        DirNode("").read()
    except McpfsIsDirectory:
        return
    raise AssertionError("expected McpfsIsDirectory")


def test_writing_virtual_file_raises_read_only() -> None:
    try:
        VirtualFileNode("x", lambda: "x").write("no")
    except McpfsReadOnly:
        return
    raise AssertionError("expected McpfsReadOnly")


def test_namespace_root_shape(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    assert fs.ls("/") == [
        "actions",
        "adapters",
        "agents",
        "capabilities",
        "events",
        "memory",
        "meta",
        "policies",
        "tools",
        "verifiers",
    ]


def test_tools_listing_returns_triage_actions(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    tools = fs.ls("/tools")
    assert "triage.draft_reply" in tools
    assert "triage.send_reply" in tools


def test_tool_manifest_contains_required_capability(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    manifest = json.loads(str(fs.cat("/tools/triage.draft_reply/manifest.json")))
    assert manifest["action_kind"] == "draft_reply"
    assert manifest["capability_required"]["required_capabilities"] == ["triage:write_draft"]


def test_tags_file_is_comma_separated(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    assert str(fs.cat("/tools/triage.send_reply/tags")).strip() == "external_communication,irreversible"


def test_capability_token_appears_by_id(tmp_path: Path) -> None:
    fs, gate, _, _, _ = _runtime(tmp_path)
    token_id = _memory_token(gate)
    assert token_id in fs.ls("/capabilities")
    payload = json.loads(str(fs.cat(f"/capabilities/{token_id}")))
    assert payload["token_id"] == token_id


def test_revoked_file_updates_after_revocation(tmp_path: Path) -> None:
    fs, gate, _, _, _ = _runtime(tmp_path)
    token_id = _memory_token(gate)
    gate.revoke(token_id, "test")
    assert token_id in str(fs.cat("/capabilities/revoked"))


def test_memory_write_without_capability_is_denied(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    try:
        fs.write("/memory/notes/today.md", "no")
    except McpfsPermissionDenied as exc:
        assert "no capability presented" in str(exc)
        return
    raise AssertionError("expected denial")


def test_memory_write_with_capability_succeeds(tmp_path: Path) -> None:
    fs, gate, _, _, memory = _runtime(tmp_path)
    token_id = _memory_token(gate)
    fs.write("/memory/notes/today.md", "ok", token_id)
    assert memory.read_note("today.md") == "ok"
    assert str(fs.cat("/memory/notes/today.md")) == "ok"


def test_revoked_memory_capability_is_denied(tmp_path: Path) -> None:
    fs, gate, _, _, _ = _runtime(tmp_path)
    token_id = _memory_token(gate)
    gate.revoke(token_id, "test")
    try:
        fs.write("/memory/notes/today.md", "no", token_id)
    except McpfsPermissionDenied as exc:
        assert "revoked" in str(exc)
        return
    raise AssertionError("expected revoked denial")


def test_events_recent_shows_mcpfs_grants_and_denials(tmp_path: Path) -> None:
    fs, gate, _, _, _ = _runtime(tmp_path)
    token_id = _memory_token(gate)
    try:
        fs.write("/memory/notes/today.md", "no")
    except McpfsPermissionDenied:
        pass
    fs.write("/memory/notes/today.md", "yes", token_id)
    recent = str(fs.cat("/events/recent"))
    assert "mcpfs_write_denied" in recent
    assert "mcpfs_write_granted" in recent


def test_events_kinds_filters_by_kind(tmp_path: Path) -> None:
    fs, gate, _, _, _ = _runtime(tmp_path)
    token_id = _memory_token(gate)
    fs.write("/memory/notes/today.md", "yes", token_id)
    assert "mcpfs_write_granted" in fs.ls("/events/kinds")
    filtered = str(fs.cat("/events/kinds/mcpfs_write_granted"))
    assert "/memory/notes/today.md" in filtered


def test_adapter_entities_are_mirrored(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    assert "fixture" in fs.ls("/adapters")
    assert "msg_test_001" in fs.ls("/adapters/fixture/entities")


def test_policies_are_exposed_as_markdown(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    assert "keep_plan_bounded.md" in fs.ls("/policies")
    assert "# keep_plan_bounded" in str(fs.cat("/policies/keep_plan_bounded.md"))


def test_meta_files_are_json(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    gate = json.loads(str(fs.cat("/meta/gate.json")))
    runtime = json.loads(str(fs.cat("/meta/runtime.json")))
    assert gate["type"] == "CapabilityGate"
    assert runtime["adapter_count"] == 1


def test_actions_pending_contains_commit_file(tmp_path: Path) -> None:
    fs, _, runtime, _, _ = _runtime(tmp_path)
    staged = runtime.review_staged()
    assert staged
    assert staged[0].cycle_id in fs.ls("/actions/pending")
    assert staged[0].winner.name in str(fs.cat(f"/actions/pending/{staged[0].cycle_id}"))


def test_commit_file_reject_removes_pending_decision(tmp_path: Path) -> None:
    fs, gate, runtime, _, _ = _runtime(tmp_path)
    token_id = gate.issue(
        subject="agent:local",
        adapter="mcpfs",
        allowed_actions=("actions:commit",),
        granted_capabilities=("actions:commit",),
    ).token_id
    cycle_id = runtime.review_staged()[0].cycle_id
    fs.write(f"/actions/pending/{cycle_id}", "reject", token_id)
    assert cycle_id not in fs.ls("/actions/pending")


def test_tool_invoke_without_capability_is_denied(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    try:
        fs.write("/tools/triage.draft_reply/invoke", '{"target_id":"msg_test_001"}')
    except McpfsPermissionDenied:
        return
    raise AssertionError("expected denied invoke")


def test_tool_invoke_with_capability_succeeds(tmp_path: Path) -> None:
    fs, gate, _, _, _ = _runtime(tmp_path)
    token_id = _tool_token(gate)
    fs.write("/tools/triage.draft_reply/invoke", '{"target_id":"msg_test_001"}', token_id)
    result = json.loads(str(fs.cat("/tools/triage.draft_reply/invoke")))["last_result"]
    assert result["ok"] is True
    assert result["action_kind"] == "draft_reply"


def test_manifest_walk_includes_meta_gate(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    paths = {entry["path"] for entry in fs.walk("/", max_depth=2)}
    assert "/meta/gate.json" in paths


def test_cli_parser_accepts_required_subcommands() -> None:
    parser = build_parser()
    assert parser.parse_args(["ls", "/tools"]).command == "ls"
    assert parser.parse_args(["cat", "/meta/gate.json"]).command == "cat"
    assert parser.parse_args(["stat", "/actions"]).command == "stat"
    assert parser.parse_args(["write", "/memory/notes/today.md"]).command == "write"
    assert parser.parse_args(["invoke", "/tools/triage.draft_reply", "--args", "{}"]).command == "invoke"


def test_cli_ls_prints_directory(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    out = io.StringIO()
    with redirect_stdout(out):
        code = cli_main(["ls", "/tools"], fs=fs)
    assert code == 0
    assert "triage.draft_reply" in out.getvalue()


def test_cli_write_reports_denial(tmp_path: Path) -> None:
    fs, _, _, _, _ = _runtime(tmp_path)
    old_stdin = sys.stdin
    err = io.StringIO()
    try:
        sys.stdin = io.StringIO("no")
        with redirect_stderr(err):
            code = cli_main(["write", "/memory/notes/today.md"], fs=fs)
    finally:
        sys.stdin = old_stdin
    assert code == 2
    assert "no capability presented" in err.getvalue()


def _as_unittest_case(fn):
    def run() -> None:
        signature = inspect.signature(fn)
        if "tmp_path" in signature.parameters:
            with tempfile.TemporaryDirectory() as temp_dir:
                fn(Path(temp_dir))
        else:
            fn()

    run.__name__ = fn.__name__
    return unittest.FunctionTestCase(run)


def load_tests(
    loader: unittest.TestLoader,
    tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            suite.addTest(_as_unittest_case(obj))
    return suite
