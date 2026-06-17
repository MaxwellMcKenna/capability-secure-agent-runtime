from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.bitemporal import MemoryPermissionDenied
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.v0_runtime import V0Runtime, V0RuntimeConfigError, load_config


def _config(tmp_path: Path, **overrides):
    base = {
        "__base_dir__": str(tmp_path),
        "identity": {"agent_id": "agent:test", "default_subject": "agent:test"},
        "gate": {
            "alg": "HS256",
            "signing_key": "v0-runtime-demo-signing-key-32!!",
            "revocation_store": {"kind": "file", "path": "revocations.jsonl"},
            "issuer_registry": [
                {"iss": "issuer:test", "kid": "kid1", "alg": "HS256", "verifying_key": "v0-runtime-demo-signing-key-32!!"}
            ],
        },
        "memory": {"db_path": "memory.sqlite", "vector_index_path": "vectors.json", "vector_dim": 16},
        "mcpfs": {"mount_paths": ["/agents", "/capabilities", "/tools", "/adapters", "/actions", "/events", "/policies", "/verifiers", "/memory", "/meta"]},
        "adapters": [{"kind": "Fixture"}],
        "audit": {"event_log_path": "events.jsonl"},
        "runtime": {"auto_commit_threshold": 999, "issue_default_capability": True},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key].update(value)
        else:
            base[key] = value
    return base


def _boot(tmp_path: Path) -> V0Runtime:
    return V0Runtime.boot(_config(tmp_path))


def _memory_cap(runtime: V0Runtime, *actions: str) -> str:
    return runtime.issue_capability(
        adapter="memory",
        allowed_actions=actions,
        granted_capabilities=actions,
    ).token_id


def _tool_cap(runtime: V0Runtime, action: str = "draft_reply") -> str:
    return runtime.issue_capability(
        adapter="fixture",
        allowed_actions=(action,),
        granted_capabilities=("triage:write_draft",),
        target_ids=("msg_v0_001",),
    ).token_id


def test_boots_from_minimal_config(tmp_path: Path) -> None:
    runtime = V0Runtime.boot({"__base_dir__": str(tmp_path)})
    try:
        assert runtime.status()["ready"] is True
        assert "memory" in runtime.ls("/")
    finally:
        runtime.shutdown()


def test_boots_from_rich_config(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        status = runtime.status()
        assert status["gate"]["revocation_store"] == "file"
        assert status["issuer_registry"]["issuer_count"] == 1
        assert runtime.adapter_names == ["fixture"]
    finally:
        runtime.shutdown()


def test_loads_example_yaml(tmp_path: Path) -> None:
    source = Path("v0_runtime_config.example.yaml")
    text = source.read_text(encoding="utf-8").replace("data/v0_runtime", str(tmp_path / "data"))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")
    runtime = V0Runtime.boot(load_config(config_path))
    try:
        assert runtime.status()["identity"]["agent_id"] == "agent:local"
        assert runtime.revocation_store_kind == "file"
    finally:
        runtime.shutdown()


def test_status_returns_required_keys(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        assert {"ready", "gate", "mcpfs", "memory", "runtime", "issuer_registry", "identity"} <= set(runtime.status())
    finally:
        runtime.shutdown()


def test_shutdown_is_clean_and_idempotent(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    runtime.shutdown()
    runtime.shutdown()
    assert "v0_runtime_shutdown" in (tmp_path / "events.jsonl").read_text(encoding="utf-8")


def test_mcpfs_mount_filter_is_applied(tmp_path: Path) -> None:
    runtime = V0Runtime.boot(_config(tmp_path, mcpfs={"mount_paths": ["/memory", "/meta"]}))
    try:
        assert runtime.ls("/") == ["memory", "meta"]
    finally:
        runtime.shutdown()


def test_memory_write_requires_capability(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        try:
            runtime.insert_memory_fact(subject="a", predicate="b", object_value="c", capability_id="missing")
        except (MemoryPermissionDenied, McpfsPermissionDenied) as exc:
            assert "unknown capability" in str(exc)
            return
        raise AssertionError("expected denial")
    finally:
        runtime.shutdown()


def test_memory_insert_and_read_through_mcpfs(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        write = _memory_cap(runtime, "memory:write")
        read = _memory_cap(runtime, "memory:read")
        result = runtime.insert_memory_fact(subject="alice", predicate="works_at", object_value="Acme", capability_id=write)
        fact = result["fact"]
        rows = runtime.query_memory_as_of_valid(fact["valid_from"], read)
        assert rows[0]["subject"] == "alice"
    finally:
        runtime.shutdown()


def test_memory_read_requires_read_capability(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        write = _memory_cap(runtime, "memory:write")
        fact = runtime.insert_memory_fact(subject="alice", predicate="works_at", object_value="Acme", capability_id=write)["fact"]
        try:
            runtime.query_memory_as_of_valid(fact["valid_from"], write)
        except (MemoryPermissionDenied, McpfsPermissionDenied):
            return
        raise AssertionError("expected read denial")
    finally:
        runtime.shutdown()


def test_tool_invocation_requires_capability(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        try:
            runtime.invoke_tool("triage.draft_reply", {"target_id": "msg_v0_001"})
        except McpfsPermissionDenied:
            return
        raise AssertionError("expected denial")
    finally:
        runtime.shutdown()


def test_tool_invocation_with_capability_succeeds(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        result = runtime.invoke_tool("triage.draft_reply", {"target_id": "msg_v0_001"}, _tool_cap(runtime))
        assert result["ok"] is True
        assert result["action_kind"] == "draft_reply"
    finally:
        runtime.shutdown()


def test_middleware_uses_same_gate(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        response = runtime.intercept_tool("draft_reply", {"target_id": "msg_v0_001"}, _tool_cap(runtime))
        assert response.allowed is True
        denied = runtime.intercept_tool("send_reply", {"target_id": "msg_v0_001"}, _tool_cap(runtime))
        assert denied.allowed is False
    finally:
        runtime.shutdown()


def test_coding_agent_factory_uses_runtime_gate_and_middleware(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        agent = runtime.coding_agent(
            "finish",
            tmp_path,
            lambda messages: {"type": "text", "text": "done", "stop_reason": "end_turn"},
        )
        assert agent.gate is runtime.gate
        assert agent.middleware is runtime.middleware
        assert agent.run().success is True
    finally:
        runtime.shutdown()


def test_revoked_capability_crosses_memory_and_tool(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        cap = _memory_cap(runtime, "memory:write")
        runtime.gate.revoke(cap, "test")
        try:
            runtime.insert_memory_fact(subject="a", predicate="b", object_value="c", capability_id=cap)
        except (MemoryPermissionDenied, McpfsPermissionDenied) as exc:
            assert "revoked" in str(exc)
            return
        raise AssertionError("expected revoked denial")
    finally:
        runtime.shutdown()


def test_event_log_records_tool_audit(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        runtime.invoke_tool("triage.draft_reply", {"target_id": "msg_v0_001"}, _tool_cap(runtime))
        assert "mcpfs_tool_invoke_granted" in (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    finally:
        runtime.shutdown()


def test_restart_preserves_event_log(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    runtime.invoke_tool("triage.draft_reply", {"target_id": "msg_v0_001"}, _tool_cap(runtime))
    runtime.shutdown()
    restarted = _boot(tmp_path)
    try:
        assert restarted.status()["runtime"]["events"] >= 1
    finally:
        restarted.shutdown()


def test_restart_preserves_revocations(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    cap = _memory_cap(runtime, "memory:write")
    runtime.gate.revoke(cap, "restart")
    runtime.shutdown()
    restarted = _boot(tmp_path)
    try:
        assert restarted.revocation_store.is_revoked(cap)
    finally:
        restarted.shutdown()


def test_run_once_returns_runtime_shape(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        result = runtime.run_once()
        assert "changed_ids" in result
        assert "stats" in result
    finally:
        runtime.shutdown()


def test_status_counts_memory_facts_and_vectors(tmp_path: Path) -> None:
    runtime = _boot(tmp_path)
    try:
        runtime.insert_memory_fact(subject="alice", predicate="likes", object_value="tea", capability_id=_memory_cap(runtime, "memory:write"))
        status = runtime.status()
        assert status["memory"]["fact_count"] == 1
        assert status["memory"]["vector_count"] == 1
    finally:
        runtime.shutdown()


def test_misconfig_bad_algorithm_fails_fast(tmp_path: Path) -> None:
    try:
        V0Runtime.boot(_config(tmp_path, gate={"alg": "BAD"}))
    except V0RuntimeConfigError as exc:
        assert "unsupported gate.alg" in str(exc)
        return
    raise AssertionError("expected config error")


def test_misconfig_bad_adapter_fails_fast(tmp_path: Path) -> None:
    try:
        V0Runtime.boot(_config(tmp_path, adapters=[{"kind": "Nope"}]))
    except V0RuntimeConfigError as exc:
        assert "unsupported adapter kind" in str(exc)
        return
    raise AssertionError("expected config error")


def test_misconfig_bad_revocation_store_fails_fast(tmp_path: Path) -> None:
    try:
        V0Runtime.boot(_config(tmp_path, gate={"revocation_store": {"kind": "wat"}}))
    except V0RuntimeConfigError as exc:
        assert "unsupported gate.revocation_store.kind" in str(exc)
        return
    raise AssertionError("expected config error")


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


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            suite.addTest(_as_unittest_case(obj))
    return suite
