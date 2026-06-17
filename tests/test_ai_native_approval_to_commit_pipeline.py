"""
Tests for the approval-to-commit pipeline.
Exercises success, denial, serialization, and edge cases.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent_environment_lab.ai_native.approval_to_commit_pipeline import (
    ApprovalPipeline,
    ApprovalRequest,
    STATUS_PENDING_APPROVAL,
    STATUS_APPROVED,
    STATUS_DENIED,
)
from agent_environment_lab.ai_native.commit_graph import CommitGraph
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.constraint_field import ConstraintContext


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def wallet():
    return CapabilityWallet()


@pytest.fixture
def ledger():
    return CausalLedger()


@pytest.fixture
def commit_graph():
    return CommitGraph()


@pytest.fixture
def side_effect_gateway(wallet, ledger):
    # Grant a broad capability for testing
    wallet.grant(
        token_id="test-agent",
        allowed_actions=["filesystem:write", "command:execute", "*"],
        intent_id="test-intent",
    )
    grants = wallet.list(status="active")
    assert grants, "No active grant created"
    grant_id = grants[0].grant_id

    # Create a side-effect request that this grant allows
    gw = SideEffectGateway(wallet=wallet, ledger=ledger)
    return gw, grant_id


@pytest.fixture
def pipeline(commit_graph, side_effect_gateway):
    gw, _ = side_effect_gateway
    return ApprovalPipeline(
        commit_graph=commit_graph,
        side_effect_gateway=gw,
    )


@pytest.fixture
def pipeline_with_policy(commit_graph, side_effect_gateway):
    gw, _ = side_effect_gateway
    policy_engine = PolicyEngine()
    return ApprovalPipeline(
        commit_graph=commit_graph,
        side_effect_gateway=gw,
        policy_engine=policy_engine,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_submit_request(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    assert request_id == req.request_id
    assert pipeline.get_status(request_id) == "proposed"
    assert pipeline.get_pipeline_status(request_id) == STATUS_PENDING_APPROVAL
    assert request_id in pipeline.pending_requests


def test_approve_success(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    success = pipeline.approve(request_id, verifier_results={"v1": True})
    assert success
    assert pipeline.get_status(request_id) == "verified"
    assert pipeline.get_pipeline_status(request_id) == STATUS_APPROVED


def test_approve_denied_due_to_verifier(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    success = pipeline.approve(request_id, verifier_results={"v1": False})
    assert not success
    assert pipeline.get_status(request_id) == "rejected"
    assert pipeline.get_pipeline_status(request_id) == STATUS_DENIED


def test_execute_after_approval(pipeline, side_effect_gateway):
    gw, grant_id = side_effect_gateway
    # Create a request that uses the allowed action
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
            grant_id=grant_id,
        ),
    )
    request_id = pipeline.submit(req)
    pipeline.approve(request_id, verifier_results={"v1": True})
    result = pipeline.execute(request_id)
    assert result.success
    assert "hello" in result.data["stdout"]
    assert pipeline.get_status(request_id) == "committed"


def test_execute_fails_without_approval(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    with pytest.raises(Exception) as exc_info:
        pipeline.execute(request_id)
    assert "must be verified" in str(exc_info.value)


def test_deny_pending_request(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    pipeline.deny(request_id, reason="not needed")
    assert pipeline.get_status(request_id) == "rejected"
    assert pipeline.get_pipeline_status(request_id) == STATUS_DENIED
    assert request_id not in pipeline.pending_requests


def test_double_submit_raises(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    pipeline.submit(req)
    with pytest.raises(Exception) as exc_info:
        pipeline.submit(req)
    assert "already submitted" in str(exc_info.value)


def test_replay_transitions(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    pipeline.approve(request_id, verifier_results={"v1": True})
    pipeline.execute(request_id)
    replay = pipeline.replay(request_id)
    assert len(replay) >= 2  # At least from proposed->verified->committed
    states = [t["to_state"] for t in replay]
    assert "verified" in states
    assert "committed" in states


def test_serialization_roundtrip(pipeline):
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    # Serialize commit graph state to dict and back
    data = pipeline._commit_graph.to_dict(request_id)
    new_graph = CommitGraph()
    new_graph.from_dict(data)
    node = new_graph.get_node(request_id)
    assert node.state == "proposed"
    assert node.metadata.get("pipeline_status") == STATUS_PENDING_APPROVAL


def test_policy_engine_denies_if_rule_set(pipeline_with_policy):
    pipeline = pipeline_with_policy
    # Add a deny-all rule for the domain (we'll use 'side_effect' not standard; but PolicyEngine validates domain.
    # We'll add rule for 'command' domain.
    pipeline._policy_engine.add_rule(
        domain="command",
        rule_name="deny_all",
        effect="deny",
        config={},
    )
    req = ApprovalRequest(
        intent_id="intent-1",
        side_effect_request=SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
        ),
    )
    request_id = pipeline.submit(req)
    # approve should fail because policy denies
    success = pipeline.approve(request_id, verifier_results={"v1": True})
    assert not success
    assert pipeline.get_status(request_id) == "rejected"


def test_pipeline_requires_intent_id():
    with pytest.raises(Exception) as exc_info:
        ApprovalRequest(
            intent_id="",  # empty
            side_effect_request=SideEffectRequest(kind="command", action="execute"),
        )
    assert "intent_id is required" in str(exc_info.value)
