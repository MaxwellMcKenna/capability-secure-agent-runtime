from __future__ import annotations

from pathlib import Path
import inspect
import tempfile
from typing import Any
import unittest

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.mcp_middleware import (
    CapabilityMiddleware,
    ToolCallRequest,
    extract_capability_id,
)
from agent_environment_lab.models import Action, Entity


KEY = b"test-signing-key-32-bytes-long!!"


def _noop_schema(state: object, entity: Entity) -> list[Action]:
    return []


def _noop_effect(state: object, action: Action) -> None:
    return None


def _def(kind: str, *, reversible: bool = True) -> ActionDefinition:
    return ActionDefinition(
        kind=kind,
        schema=_noop_schema,
        effect=_noop_effect,
        reversible=reversible,
    )


def _registry(*defs: ActionDefinition) -> ActionRegistry:
    registry = ActionRegistry()
    registry.register_all(list(defs))
    return registry


def _gate() -> CapabilityGate:
    return CapabilityGate(signing_key=KEY)


def _issue(
    gate: CapabilityGate,
    *,
    adapter: str = "mcp-fixture",
    allowed_actions: tuple[str, ...] = ("read",),
    target_ids: tuple[str, ...] | None = None,
    caveats: tuple[str, ...] = (),
) -> str:
    token = gate.issue(
        subject="agent:mcp-test",
        adapter=adapter,
        allowed_actions=allowed_actions,
        target_ids=target_ids,
        caveats=caveats,
        ttl_seconds=3600,
    )
    return token.token_id


def _middleware(
    gate: CapabilityGate,
    registry: ActionRegistry | None = None,
    *,
    audit_emitter: Any = None,
) -> CapabilityMiddleware:
    return CapabilityMiddleware(
        gate=gate,
        registry=registry or _registry(_def("read")),
        adapter_name="mcp-fixture",
        audit_emitter=audit_emitter,
    )


def _call(
    name: str = "read",
    *,
    target_id: str | None = "doc_1",
    capability_id: str | None = None,
    arguments: dict[str, Any] | None = None,
) -> ToolCallRequest:
    call_arguments = dict(arguments or {})
    if target_id is not None:
        call_arguments.setdefault("target_id", target_id)
    return ToolCallRequest(
        name=name,
        arguments=call_arguments,
        capability_id=capability_id,
    )


def test_single_tool_call_allowed_when_token_authorizes_action() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",), target_ids=("doc_1",))
    middleware = _middleware(gate)

    response = middleware.intercept(_call(capability_id=cap_id))

    assert response.allowed is True
    assert response.result is None
    assert response.denial is None
    assert response.decision_payload == [
        {
            "allowed": True,
            "reason": "ok",
            "action_kind": "read",
            "action_target": "doc_1",
            "token_id": cap_id,
            "caveat": None,
        }
    ]


def test_single_tool_call_denied_when_capability_id_missing() -> None:
    gate = _gate()
    middleware = _middleware(gate)

    response = middleware.intercept(_call(capability_id=None))

    assert response.allowed is False
    assert response.result is None
    assert response.denial is not None
    assert response.decision_payload[0]["reason"] == "no capability presented"
    assert response.decision_payload[0]["token_id"] is None


def test_single_tool_call_denied_when_capability_id_unknown() -> None:
    gate = _gate()
    middleware = _middleware(gate)

    response = middleware.intercept(_call(capability_id="cap_unknown"))

    assert response.allowed is False
    assert response.decision_payload[0]["reason"] == "unknown capability"
    assert response.decision_payload[0]["token_id"] == "cap_unknown"
    assert response.denial is not None
    assert response.denial["error"] == "capability_denied"


def test_single_tool_call_denied_when_token_excludes_action_kind() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",))
    middleware = _middleware(gate, _registry(_def("read"), _def("write")))

    response = middleware.intercept(_call("write", capability_id=cap_id))

    assert response.allowed is False
    assert "not in allowed_actions" in response.decision_payload[0]["reason"]
    assert response.decision_payload[0]["action_kind"] == "write"


def test_single_tool_call_denied_when_no_irreversible_caveat_blocks() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("delete",),
        caveats=("no_irreversible",),
    )
    middleware = _middleware(gate, _registry(_def("delete", reversible=False)))

    response = middleware.intercept(_call("delete", capability_id=cap_id))

    assert response.allowed is False
    assert response.decision_payload[0]["caveat"] == "no_irreversible"
    assert "reversible=False" in response.decision_payload[0]["reason"]


def test_single_tool_call_denied_when_target_restriction_excludes_target() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("read",),
        target_ids=("doc_1",),
    )
    middleware = _middleware(gate)

    response = middleware.intercept(_call(target_id="doc_2", capability_id=cap_id))

    assert response.allowed is False
    assert response.decision_payload[0]["action_target"] == "doc_2"
    assert "not in capability target_ids" in response.decision_payload[0]["reason"]


def test_targetless_tool_call_denied_under_target_scoped_token() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("read",),
        target_ids=("doc_1",),
    )
    middleware = _middleware(gate)

    response = middleware.intercept(_call(target_id=None, capability_id=cap_id))

    assert response.allowed is False
    assert response.decision_payload[0]["action_target"] is None
    assert "targetless action" in response.decision_payload[0]["reason"]


def test_batch_all_or_nothing_denies_all_responses_when_one_call_fails() -> None:
    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",), target_ids=("doc_1", "doc_2"))
    middleware = _middleware(gate, _registry(_def("read"), _def("write")))

    responses = middleware.intercept_batch(
        [
            _call("read", target_id="doc_1", capability_id=cap_id),
            _call("write", target_id="doc_1", capability_id=cap_id),
            _call("read", target_id="doc_2", capability_id=cap_id),
        ]
    )

    assert [response.allowed for response in responses] == [False, False, False]
    assert all(response.result is None for response in responses)
    reasons = [response.decision_payload[0]["reason"] for response in responses]
    assert "not in allowed_actions" in reasons[1]
    assert "batch denied because another action failed" in reasons[0]
    assert "batch denied because another action failed" in reasons[2]


def test_batch_all_allowed_authorizes_all_responses_with_decision_payloads() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("read", "write", "archive"),
        target_ids=("doc_1", "doc_2", "doc_3"),
    )
    middleware = _middleware(
        gate,
        _registry(_def("read"), _def("write"), _def("archive")),
    )

    responses = middleware.intercept_batch(
        [
            _call("read", target_id="doc_1", capability_id=cap_id),
            _call("write", target_id="doc_2", capability_id=cap_id),
            _call("archive", target_id="doc_3", capability_id=cap_id),
        ]
    )

    assert [response.allowed for response in responses] == [True, True, True]
    assert [response.denial for response in responses] == [None, None, None]
    assert [response.decision_payload[0]["reason"] for response in responses] == [
        "ok",
        "ok",
        "ok",
    ]
    assert [response.decision_payload[0]["action_kind"] for response in responses] == [
        "read",
        "write",
        "archive",
    ]


def test_max_actions_caveat_enforced_at_batch_level() -> None:
    gate = _gate()
    cap_id = _issue(
        gate,
        allowed_actions=("read",),
        caveats=("max_actions:2",),
    )
    middleware = _middleware(gate)

    responses = middleware.intercept_batch(
        [
            _call(target_id="doc_1", capability_id=cap_id),
            _call(target_id="doc_2", capability_id=cap_id),
            _call(target_id="doc_3", capability_id=cap_id),
        ]
    )

    assert [response.allowed for response in responses] == [False, False, False]
    assert all(
        response.decision_payload[0]["caveat"] == "max_actions:2"
        for response in responses
    )
    assert all(
        "exceeded (3 > 2)" in response.decision_payload[0]["reason"]
        for response in responses
    )


def test_audit_emitter_invoked_for_grants_and_denials_with_cycle_fields() -> None:
    events: list[tuple[str, dict[str, Any]]] = []

    def emit(kind: str, payload: dict[str, Any]) -> None:
        events.append((kind, payload))

    gate = _gate()
    cap_id = _issue(gate, allowed_actions=("read",), target_ids=("doc_1",))
    middleware = _middleware(gate, audit_emitter=emit)

    granted = middleware.intercept(_call(capability_id=cap_id))
    denied = middleware.intercept(_call(capability_id=None))

    assert granted.allowed is True
    assert denied.allowed is False
    assert [kind for kind, _payload in events] == [
        "capability_granted",
        "capability_denied",
    ]
    assert events[0][1]["cycle_id"].startswith("mcp_")
    assert events[0][1]["plan_name"] == "mcp_tool:read"
    assert events[0][1]["adapter"] == "mcp-fixture"
    assert isinstance(events[0][1]["decisions"], list)
    assert events[1][1]["cycle_id"].startswith("mcp_")
    assert events[1][1]["denial_summary"]


def test_extract_capability_id_pulls_from_all_accepted_shapes() -> None:
    assert extract_capability_id({"capability_id": "cap_top"}) == "cap_top"
    assert (
        extract_capability_id({"_meta": {"capability_id": "cap_meta"}})
        == "cap_meta"
    )
    assert extract_capability_id({"ocap": {"capability_id": "cap_ocap"}}) == "cap_ocap"
    assert (
        extract_capability_id(
            {"arguments": {"_meta": {"capability_id": "cap_full_call"}}}
        )
        == "cap_full_call"
    )


def test_tool_call_request_accepts_nested_capability_id_shapes() -> None:
    meta_call = ToolCallRequest(
        name="read",
        arguments={"target_id": "doc_1", "_meta": {"capability_id": "cap_meta"}},
    )
    ocap_call = ToolCallRequest(
        name="read",
        arguments={"target_id": "doc_1", "ocap": {"capability_id": "cap_ocap"}},
    )

    assert meta_call.capability_id == "cap_meta"
    assert ocap_call.capability_id == "cap_ocap"


def test_extension_descriptor_returns_exact_sep_dict() -> None:
    assert CapabilityMiddleware.extension_descriptor() == {
        "org.agent-environment-lab/ocap": {
            "version": "0.1",
            "caveat_profile": "base",
            "binding": "tool-call-capability-id",
        }
    }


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
