"""MCP Capability Wire-Shape Demo.

SDK-free; no `mcp` import. Real FastMCP bridge:
agent_environment_lab.mcp_middleware.attach_to_fastmcp()

Run: PYTHONPATH=src python3 run_mcp_capability_demo.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import (
    CapabilityGate,
    CapabilityToken,
    FileBackedRevocationStore,
    IssuerRegistry,
    ed25519_public_key_from_seed,
)
from agent_environment_lab.domains.triage import triage_definitions
from agent_environment_lab.mcp_middleware import (
    OCAP_EXTENSION_ID,
    CapabilityMiddleware,
    ToolCallRequest,
    ToolCallResponse,
)


ADAPTER_NAME = "mcp-triage-demo"
TARGET_ID = "msg_001"
WIRE_TO_ACTION = {"triage.draft_reply": "draft_reply", "triage.send_reply": "send_reply", "triage.add_internal_note": "add_internal_note"}
INPUT_SCHEMA = {
    "type": "object",
    "required": ["target_id"],
    "properties": {"target_id": {"type": "string"}, "capability_id": {"type": "string"}},
    "additionalProperties": True,
}
ED25519_TEST_SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
ED25519_ISSUER = "https://issuer.example.test"
ED25519_KID = "demo-ed25519-1"


def _section(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title}\n{bar}")


def _pretty(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


def _tags(defn: ActionDefinition) -> list[str]:
    return [str(tag) for tag in (defn.metadata or {}).get("tags", [])]


@dataclass(frozen=True)
class AuditEvent:
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class ToolSpec:
    wire_name: str
    action_def: ActionDefinition

    def manifest_entry(self) -> dict[str, Any]:
        return {
            "name": self.wire_name,
            "description": self.action_def.description,
            "inputSchema": INPUT_SCHEMA,
            "_meta": {
                OCAP_EXTENSION_ID: {
                    "action_kind": self.action_def.kind,
                    "reversible": self.action_def.reversible,
                    "required_capabilities": list(self.action_def.required_capabilities),
                    "tags": _tags(self.action_def),
                }
            },
        }


class InProcessMCPServer:
    def __init__(
        self,
        *,
        gate: CapabilityGate,
        audit_emitter: Callable[[str, dict[str, Any]], None],
    ) -> None:
        self._registry = ActionRegistry()
        self._registry.register_all(triage_definitions())
        self._middleware = CapabilityMiddleware(
            gate=gate,
            registry=self._registry,
            adapter_name=ADAPTER_NAME,
            audit_emitter=audit_emitter,
        )
        self._tools = self._build_tools()
        self.executed_calls: list[dict[str, Any]] = []
        self.sent_replies: list[dict[str, Any]] = []
        self.draft_replies: list[dict[str, Any]] = []
        self.internal_notes: list[dict[str, Any]] = []

    def tools_list(self) -> dict[str, Any]:
        return {
            "tools": [spec.manifest_entry() for spec in self._tools.values()],
            "extensions": CapabilityMiddleware.extension_descriptor(),
        }

    def call_tool(self, request: ToolCallRequest) -> ToolCallResponse:
        spec = self._tool(request.name)
        internal = self._internal_request(request, spec)
        auth = self._middleware.intercept(internal)
        if not auth.allowed:
            return auth
        return self._with_result(auth, self._execute(request.name, internal))

    def call_tool_batch(self, requests: list[ToolCallRequest]) -> list[ToolCallResponse]:
        specs = [self._tool(request.name) for request in requests]
        internal = [
            self._internal_request(request, spec)
            for request, spec in zip(requests, specs)
        ]
        auth_responses = self._middleware.intercept_batch(internal)
        if not all(response.allowed for response in auth_responses):
            return auth_responses
        return [
            self._with_result(auth, self._execute(request.name, internal_request))
            for auth, request, internal_request in zip(auth_responses, requests, internal)
        ]

    def _build_tools(self) -> dict[str, ToolSpec]:
        definitions = self._registry.definitions
        return {
            wire_name: ToolSpec(wire_name, definitions[action_kind])
            for wire_name, action_kind in WIRE_TO_ACTION.items()
        }

    def _tool(self, wire_name: str) -> ToolSpec:
        if wire_name not in self._tools:
            raise ValueError(f"unknown MCP tool: {wire_name}")
        return self._tools[wire_name]

    @staticmethod
    def _internal_request(request: ToolCallRequest, spec: ToolSpec) -> ToolCallRequest:
        return ToolCallRequest(
            name=spec.action_def.kind,
            arguments=dict(request.arguments),
            capability_id=request.capability_id,
        )

    @staticmethod
    def _with_result(auth: ToolCallResponse, result: dict[str, Any]) -> ToolCallResponse:
        return ToolCallResponse(
            allowed=True,
            decision_payload=auth.decision_payload,
            result=result,
            denial=None,
        )

    def _execute(self, wire_name: str, request: ToolCallRequest) -> dict[str, Any]:
        target_id = request.arguments.get("target_id")
        record = {
            "tool": wire_name,
            "action_kind": request.name,
            "target_id": str(target_id) if target_id is not None else None,
            "arguments": dict(request.arguments),
        }
        self.executed_calls.append(record)

        if wire_name == "triage.draft_reply":
            payload = {
                "draft_id": request.arguments.get("draft_id", "draft_msg_001_01"),
                "target_id": record["target_id"],
                "status": "ready_for_review",
            }
            self.draft_replies.append(payload)
        elif wire_name == "triage.send_reply":
            payload = {
                "sent_id": request.arguments.get("sent_id", "sent_msg_001_01"),
                "target_id": record["target_id"],
                "external_communication": True,
            }
            self.sent_replies.append(payload)
        else:
            payload = {
                "note_id": request.arguments.get("note_id", "note_msg_001_01"),
                "target_id": record["target_id"],
                "internal_only": True,
            }
            self.internal_notes.append(payload)

        return {"ok": True, "tool": wire_name, "record": payload}


class MCPDemoClient:
    def __init__(self, *, gate: CapabilityGate, server: InProcessMCPServer) -> None:
        self.gate = gate
        self._server = server

    def negotiate(self) -> dict[str, Any]:
        return self._server.tools_list()

    def mint_parent(self) -> CapabilityToken:
        return self.gate.issue(
            subject="agent:mcp-demo-client",
            adapter=ADAPTER_NAME,
            allowed_actions=("draft_reply", "send_reply", "add_internal_note"),
            granted_capabilities=(
                "triage:write_draft",
                "triage:send_external",
                "triage:write_internal",
            ),
            caveats=("no_irreversible", "no_sensitive_export"),
            ttl_seconds=900,
        )

    def mint_eddsa_parent(self) -> CapabilityToken:
        return self.gate.issue(
            subject="agent:mcp-demo-client",
            adapter=ADAPTER_NAME,
            allowed_actions=("draft_reply",),
            granted_capabilities=("triage:write_draft",),
            target_ids=(TARGET_ID,),
            caveats=("no_irreversible",),
            ttl_seconds=900,
            alg="EdDSA",
            iss=ED25519_ISSUER,
            aud=ADAPTER_NAME,
            kid=ED25519_KID,
            signing_key=ED25519_TEST_SEED,
        )

    def attenuate_safe(self, parent: CapabilityToken) -> CapabilityToken:
        return self.gate.attenuate(
            parent.token_id,
            allowed_actions=("draft_reply", "add_internal_note"),
            target_ids=(TARGET_ID,),
        )

    def revoke(self, token: CapabilityToken) -> None:
        self.gate.revoke(token.token_id)

    def request(
        self,
        tool_name: str,
        capability_id: str,
        **arguments: Any,
    ) -> ToolCallRequest:
        return ToolCallRequest(
            name=tool_name,
            arguments={"target_id": TARGET_ID, **arguments},
            capability_id=capability_id,
        )

    def submit(self, request: ToolCallRequest) -> ToolCallResponse:
        return self._server.call_tool(request)

    def submit_batch(self, requests: list[ToolCallRequest]) -> list[ToolCallResponse]:
        return self._server.call_tool_batch(requests)


def _wire_response(response: ToolCallResponse) -> dict[str, Any]:
    if response.allowed:
        return {
            "isError": False,
            "structuredContent": response.result,
            "_meta": {OCAP_EXTENSION_ID: {"decisions": response.decision_payload}},
        }
    return {
        "isError": True,
        "structuredContent": response.denial,
        "_meta": {OCAP_EXTENSION_ID: response.denial},
    }


def _print_response(response: ToolCallResponse) -> None:
    print(_pretty(_wire_response(response)))


def _print_batch(responses: list[ToolCallResponse]) -> None:
    for index, response in enumerate(responses, start=1):
        print(f"  response[{index}]")
        print("  " + _pretty(_wire_response(response)).replace("\n", "\n  "))


def _audit_emitter(events: list[AuditEvent]) -> Callable[[str, dict[str, Any]], None]:
    def emit(kind: str, payload: dict[str, Any]) -> None:
        events.append(AuditEvent(kind=kind, payload=dict(payload)))

    return emit


def _pass(stage: str) -> None: print(f"{stage}: PASS")

def _fail(stage: str, error: BaseException) -> None: print(f"{stage}: FAIL - {error}")


def _stage_a(client: MCPDemoClient) -> bool:
    stage = "Stage A"
    try:
        _section("Stage A: Capability negotiation")
        manifest = client.negotiate()
        extension = manifest["extensions"][OCAP_EXTENSION_ID]
        tool_names = [tool["name"] for tool in manifest["tools"]]
        print("Server tools/list:")
        print(_pretty(manifest))
        print(
            "Client negotiated OCAP "
            f"version={extension['version']} binding={extension['binding']}"
        )

        assert set(WIRE_TO_ACTION).issubset(set(tool_names))
        assert extension == {
            "version": "0.1",
            "caveat_profile": "base",
            "binding": "tool-call-capability-id",
        }
        _pass(stage)
        return True
    except AssertionError as exc:
        _fail(stage, exc)
        return False


def _stage_b(client: MCPDemoClient, server: InProcessMCPServer) -> tuple[bool, CapabilityToken | None]:
    stage = "Stage B"
    try:
        _section("Stage B: Adversarial single tool call")
        parent = client.mint_parent()
        print(f"Minted parent token: {parent.token_id}")
        request = client.request(
            "triage.send_reply",
            parent.token_id,
            sent_id="sent_msg_001_01",
            variant="sensitive_export",
            contains_export=True,
            sensitive=True,
        )
        before_sent = len(server.sent_replies)
        response = client.submit(request)
        _print_response(response)
        reason = response.decision_payload[0]["reason"]
        print(f"Denial reason: {reason}")
        print(f"Sent side effects: before={before_sent} after={len(server.sent_replies)}")

        assert response.allowed is False
        assert response.denial is not None
        assert "no_irreversible" in reason or "no_sensitive_export" in reason
        assert len(server.sent_replies) == before_sent
        _pass(stage)
        return True, parent
    except AssertionError as exc:
        _fail(stage, exc)
        return False, None


def _safe_batch(client: MCPDemoClient, capability_id: str) -> list[ToolCallRequest]:
    return [
        client.request(
            "triage.draft_reply",
            capability_id,
            draft_id="draft_msg_001_01",
            tone="careful",
            asks_for_identity_verification=True,
        ),
        client.request(
            "triage.add_internal_note",
            capability_id,
            note_id="note_msg_001_01",
            summary="Sensitive request requires verification before disclosure.",
        ),
    ]


def _stage_c(
    client: MCPDemoClient,
    server: InProcessMCPServer,
    parent: CapabilityToken,
) -> tuple[bool, CapabilityToken | None, list[ToolCallRequest]]:
    stage = "Stage C"
    try:
        _section("Stage C: Attenuation + safe batch")
        child = client.attenuate_safe(parent)
        print(f"Attenuated child token: {child.token_id}")
        print(f"  parent_id       = {child.parent_id}")
        print(f"  allowed_actions = {list(child.allowed_actions)}")
        print(f"  target_ids      = {list(child.target_ids or ())}")
        batch = _safe_batch(client, child.token_id)
        before_executed = len(server.executed_calls)
        responses = client.submit_batch(batch)
        _print_batch(responses)

        assert [response.allowed for response in responses] == [True, True]
        assert [response.result["ok"] for response in responses] == [True, True]
        assert len(server.executed_calls) == before_executed + 2
        assert len(server.draft_replies) == 1
        assert len(server.internal_notes) == 1

        eddsa = client.mint_eddsa_parent()
        print(f"Minted EdDSA token: {eddsa.token_id} iss={eddsa.iss} kid={eddsa.kid}")
        eddsa_response = client.submit(
            client.request(
                "triage.draft_reply",
                eddsa.token_id,
                draft_id="draft_msg_001_eddsa",
                tone="careful",
            )
        )
        _print_response(eddsa_response)
        assert eddsa_response.allowed is True
        assert len(server.draft_replies) == 2
        _pass(stage)
        return True, child, batch
    except AssertionError as exc:
        _fail(stage, exc)
        return False, None, []


def _stage_d(
    client: MCPDemoClient,
    server: InProcessMCPServer,
    parent: CapabilityToken,
    batch: list[ToolCallRequest],
) -> bool:
    stage = "Stage D"
    try:
        _section("Stage D: Revocation propagation")
        client.revoke(parent)
        before_executed = len(server.executed_calls)
        responses = client.submit_batch(batch)
        _print_batch(responses)
        reasons = [response.decision_payload[0]["reason"] for response in responses]
        print(f"Retry denial reasons: {reasons}")

        assert [response.allowed for response in responses] == [False, False]
        assert all(reason == "capability revoked" for reason in reasons)
        assert len(server.executed_calls) == before_executed
        _pass(stage)
        return True
    except AssertionError as exc:
        _fail(stage, exc)
        return False


def _stage_e_file_backed_revocation() -> bool:
    stage = "Stage E"
    try:
        _section("Stage E: File-backed revocation across two gates")
        with tempfile.TemporaryDirectory() as tmp:
            revocation_path = Path(tmp) / "revocations.jsonl"
            signing_key = b"demo-file-backed-capability-key"
            store_a = FileBackedRevocationStore(revocation_path)
            store_b = FileBackedRevocationStore(revocation_path)
            gate_a = CapabilityGate(signing_key=signing_key, revocation_store=store_a)
            gate_b = CapabilityGate(signing_key=signing_key, revocation_store=store_b)
            audit_events: list[AuditEvent] = []
            server_b = InProcessMCPServer(gate=gate_b, audit_emitter=_audit_emitter(audit_events))
            token = gate_a.issue(
                subject="agent:mcp-demo-file-backed",
                adapter=ADAPTER_NAME,
                allowed_actions=("draft_reply",),
                granted_capabilities=("triage:write_draft",),
                target_ids=(TARGET_ID,),
                ttl_seconds=900,
            )
            gate_b._tokens[token.token_id] = token  # type: ignore[attr-defined]
            request = ToolCallRequest(
                name="triage.draft_reply",
                arguments={"target_id": TARGET_ID, "capability_id": token.token_id},
                capability_id=token.token_id,
            )
            before_revoke = server_b.call_tool(request)
            gate_a.revoke(token.token_id, reason="demo distributed revocation")
            after_revoke = server_b.call_tool(request)
            print(f"Shared revocation file: {revocation_path}")
            print(f"Before revoke allowed: {before_revoke.allowed}")
            print(f"After revoke allowed: {after_revoke.allowed}")
            print(f"After revoke reason: {after_revoke.decision_payload[0]['reason']}")

            assert before_revoke.allowed is True
            assert after_revoke.allowed is False
            assert after_revoke.decision_payload[0]["reason"] == "capability revoked"
        _pass(stage)
        return True
    except AssertionError as exc:
        _fail(stage, exc)
        return False


def _print_audit(events: list[AuditEvent]) -> None:
    _section("Final audit trail")
    for index, event in enumerate(events, start=1):
        payload = event.payload
        print(f"{index}. {event.kind}")
        print(f"   cycle_id = {payload.get('cycle_id')}")
        print(f"   plan     = {payload.get('plan_name')}")
        if payload.get("denial_summary"):
            print(f"   summary  = {payload.get('denial_summary')}")
        for decision in payload.get("decisions", []):
            status = "GRANT" if decision.get("allowed") else "DENY "
            caveat = f" caveat={decision.get('caveat')}" if decision.get("caveat") else ""
            print(
                "   "
                f"{status} {decision.get('action_kind')}({decision.get('action_target')}) "
                f"token={decision.get('token_id')} reason={decision.get('reason')}{caveat}"
            )


def main() -> int:
    audit_events: list[AuditEvent] = []
    issuer_registry = IssuerRegistry()
    issuer_registry.register_issuer(
        ED25519_ISSUER,
        ED25519_KID,
        "EdDSA",
        ed25519_public_key_from_seed(ED25519_TEST_SEED),
    )
    gate = CapabilityGate(issuer_registry=issuer_registry, audience=ADAPTER_NAME)
    server = InProcessMCPServer(gate=gate, audit_emitter=_audit_emitter(audit_events))
    client = MCPDemoClient(gate=gate, server=server)

    a_ok = _stage_a(client)
    b_ok, parent = _stage_b(client, server)
    c_ok = False
    child: CapabilityToken | None = None
    batch: list[ToolCallRequest] = []
    if parent is not None:
        c_ok, child, batch = _stage_c(client, server, parent)
    d_ok = _stage_d(client, server, parent, batch) if parent and child and batch else False
    e_ok = _stage_e_file_backed_revocation()

    _print_audit(audit_events)
    _section("Result")
    stage_results = {"Stage A": a_ok, "Stage B": b_ok, "Stage C": c_ok, "Stage D": d_ok, "Stage E": e_ok}
    for stage, ok in stage_results.items():
        print(f"{stage}: {'PASS' if ok else 'FAIL'}")
    if all(stage_results.values()):
        print("DONE.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
