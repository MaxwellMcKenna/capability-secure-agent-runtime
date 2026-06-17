"""Runnable v0 runtime integration demo."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.v0_runtime import V0Runtime, load_config


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "v0_runtime_config.example.yaml"
DATA_DIR = ROOT / "data" / "v0_runtime"


def main() -> int:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

    runtime = V0Runtime.boot(load_config(CONFIG))
    try:
        print("=== v0 runtime demo ===")
        _stage_a(runtime)
        _stage_b(runtime)
        fact = _stage_c(runtime)
        _stage_d(runtime)
        _stage_e(runtime, fact)
        print("=== status ===")
        print(json.dumps(runtime.status(), indent=2, sort_keys=True))
    finally:
        runtime.shutdown()
    return 0


def _stage_a(runtime: V0Runtime) -> None:
    status = runtime.status()
    ok = (
        status["gate"]["algorithm"] == "HS256"
        and status["gate"]["revocation_store"] == "file"
        and status["issuer_registry"]["issuer_count"] >= 1
    )
    print("Stage A: Capability and issuer setup")
    print(json.dumps({
        "gate": status["gate"],
        "issuer_registry": status["issuer_registry"],
        "revocation_store_kind": runtime.revocation_store_kind,
    }, indent=2, sort_keys=True))
    _result(ok, "gate, issuer registry, and revocation store are wired")


def _stage_b(runtime: V0Runtime) -> None:
    print("Stage B: mcpfs walk")
    entries = runtime.mcpfs.walk("/", max_depth=2)
    for entry in entries[:32]:
        print(f"  {entry['type']:4} {entry['path']}")
    paths = {entry["path"] for entry in entries}
    _result({"/tools", "/memory", "/capabilities", "/events"}.issubset(paths), "namespace exposes core subtrees")


def _stage_c(runtime: V0Runtime) -> dict:
    print("Stage C: Memory write through /memory/insert")
    write_cap = runtime.issue_capability(
        adapter="memory",
        allowed_actions=("memory:write",),
        granted_capabilities=("memory:write",),
    )
    try:
        runtime.insert_memory_fact(
            subject="customer:acme",
            predicate="needs",
            object_value={"request": "account export review", "priority": "high"},
            capability_id=write_cap.token_id,
            fact_id="fact_v0_customer_need",
            tags=["demo", "triage"],
        )
        result = json.loads(str(runtime.read("/memory/insert")))["last_result"]
        fact = result["fact"]
        _result(result["ok"] and fact["fact_id"] == "fact_v0_customer_need", "capability-bounded memory write succeeded")
        return fact
    except Exception as exc:
        _result(False, f"memory write failed: {exc}")
        raise


def _stage_d(runtime: V0Runtime) -> None:
    print("Stage D: Tool invocation through runtime gate")
    denied = False
    try:
        runtime.invoke_tool("triage.draft_reply", {"target_id": "msg_v0_001"})
    except McpfsPermissionDenied:
        denied = True
    tool_cap = runtime.issue_capability(
        adapter="fixture",
        allowed_actions=("draft_reply",),
        granted_capabilities=("triage:write_draft",),
        target_ids=("msg_v0_001",),
    )
    result = runtime.invoke_tool("triage.draft_reply", {"target_id": "msg_v0_001", "tone": "careful"}, tool_cap.token_id)
    events = str(runtime.read("/events/recent"))
    print(json.dumps(result, indent=2, sort_keys=True))
    print("audit tail:")
    for line in events.splitlines()[-6:]:
        print(f"  {line}")
    _result(denied and result["ok"] and "mcpfs_tool_invoke_granted" in events, "gate enforced denial and grant with audit trail")


def _stage_e(runtime: V0Runtime, fact: dict) -> None:
    print("Stage E: Bitemporal query through mcpfs")
    read_cap = runtime.issue_capability(
        adapter="memory",
        allowed_actions=("memory:read",),
        granted_capabilities=("memory:read",),
    )
    rows = runtime.query_memory_as_of_valid(fact["valid_from"], read_cap.token_id)
    print(json.dumps(rows, indent=2, sort_keys=True))
    _result(any(row["fact_id"] == fact["fact_id"] for row in rows), f"/memory/as-of/valid/{fact['valid_from']}/ returns the inserted fact")


def _result(ok: bool, detail: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}: {detail}")
    if not ok:
        raise AssertionError(detail)


if __name__ == "__main__":
    raise SystemExit(main())
