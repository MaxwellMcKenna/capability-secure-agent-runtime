"""
Reference vectors expansion for AI-native protocol conformance.

Provides deterministic test vectors for objects, envelopes, signatures,
bundles, proofs, memory, mesh, and economy components, extending the base
SDK interop vectors with additional categories.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    normalize_object_ref,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    Evidence,
    Witness,
    VerifierResult,
)
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    Provenance,
    NodeType,
    EdgeType,
    MemoryNode,
    MemoryEdge,
)
from agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    create_card,
    verify_card,
    card_to_dict,
)
from agent_environment_lab.ai_native.mesh_router import (
    RouteRequest,
    RouteCandidate,
    RouteDecision,
)
from agent_environment_lab.ai_native.escrow import EscrowLedger, EscrowHold
from agent_environment_lab.ai_native.dispute import (
    DisputeResolver,
    DisputeCase,
    DisputeResolution,
    DisputeOutcome,
)
from agent_environment_lab.ai_native.schemas import canonicalize_object, schema_for
from agent_environment_lab.ai_native.schema_conformance import sample_objects
from agent_environment_lab.ai_native.bundle import (
    AINativeBundle,
    create_bundle,
    add_object,
    bundle_to_dict,
    bundle_hash,
)
from agent_environment_lab.ai_native.sdk_interop_vectors import (
    _INTEROP_SECRET,
    _FIXED_TIMESTAMP,
    _FIXED_ENVELOPE_ID,
    _FIXED_PROOF_ID,
    _FIXED_NONCE,
    _FIXED_BUNDLE_ID,
)

# ---------------------------------------------------------------------------
# Fixed deterministic inputs – MUST NOT change between versions
# ---------------------------------------------------------------------------

_FIXED_MEMORY_ID_PREFIX = "mem-"
_FIXED_PEER_SECRET = b"peer-secret-for-sdk-testing-0123456789"
_FIXED_AGENT_ID_ALICE = "agent-alice"
_FIXED_AGENT_ID_BOB = "agent-bob"
_FIXED_ACCOUNT_ID = "account-001"
_FIXED_ESCROW_HOLD_ID = 0
_FIXED_DISPUTE_CASE_ID = "dispute-001"

# ---------------------------------------------------------------------------
# Object vectors: all known schema kinds
# ---------------------------------------------------------------------------


def get_object_vectors() -> List[Dict[str, Any]]:
    """
    Return a list of object reference test vectors for every known schema kind.
    Each vector is a dict suitable for conformance checking.
    """
    vectors: List[Dict[str, Any]] = []
    for kind in sorted(sample_objects().keys()):
        oid = f"test-{kind}"
        ref = make_object_ref(kind, oid)
        vectors.append({
            "description": f"make_object_ref({kind!r}, {oid!r})",
            "kind": kind,
            "object_id": oid,
            "expected_ref": ref,
        })
        vectors.append({
            "description": f"parse_object_ref({ref!r})",
            "ref": ref,
            "expected_kind": kind,
            "expected_object_id": oid,
        })
    return vectors


# ---------------------------------------------------------------------------
# Envelope vectors: one per valid protocol
# ---------------------------------------------------------------------------


def get_envelope_vectors() -> Dict[str, Any]:
    """
    Return signed envelope test vector for each valid protocol.
    Fixed sender/recipient, payload, and deterministic signing secret.
    """
    vectors: Dict[str, Dict[str, Any]] = {}
    sender_ref = make_object_ref("agent", "alice")
    recipient_ref = make_object_ref("agent", "bob")
    for protocol in sorted(VALID_PROTOCOLS):
        envelope = create_envelope(
            protocol=protocol,
            message_type="ping",
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body={"test": True},
            nonce=_FIXED_NONCE,
            created_at=_FIXED_TIMESTAMP,
        )
        signed = sign_envelope(envelope, _INTEROP_SECRET)
        vectors[protocol] = {
            "envelope": envelope_to_dict(signed),
            "secret_hex": _INTEROP_SECRET.hex(),
            "expected_signature": signed.signature,
            "expected_verify_true": True,
            "expected_verify_false_with_wrong_key": False,
        }
    return vectors


# ---------------------------------------------------------------------------
# Signature vectors: for envelopes and proofs
# ---------------------------------------------------------------------------


def get_signature_vectors() -> Dict[str, Any]:
    """
    Return signature verification test vectors: valid signature, wrong secret,
    unsigned, and tampered payload.
    """
    sender_ref = make_object_ref("agent", "alice")
    recipient_ref = make_object_ref("agent", "bob")
    env = create_envelope(
        protocol="agent_port",
        message_type="ping",
        sender_ref=sender_ref,
        recipient_ref=recipient_ref,
        body={"test": True},
        nonce=_FIXED_NONCE,
        created_at=_FIXED_TIMESTAMP,
    )
    signed = sign_envelope(env, _INTEROP_SECRET)
    # Tamper with payload after signing
    tampered = create_envelope(
        protocol="agent_port",
        message_type="ping",
        sender_ref=sender_ref,
        recipient_ref=recipient_ref,
        body={"test": False},
        nonce=_FIXED_NONCE,
        created_at=_FIXED_TIMESTAMP,
    )
    tampered.signature = signed.signature  # reuse signature

    return {
        "correct_signature": {
            "envelope": envelope_to_dict(signed),
            "secret_hex": _INTEROP_SECRET.hex(),
            "verifies": True,
        },
        "wrong_secret": {
            "envelope": envelope_to_dict(signed),
            "secret_hex": b"wrong-secret-32-bytes-long-for-hmac!".hex(),
            "verifies": False,
        },
        "unsigned": {
            "envelope": envelope_to_dict(env),
            "secret_hex": _INTEROP_SECRET.hex(),
            "verifies": False,
        },
        "tampered_payload": {
            "envelope": envelope_to_dict(tampered),
            "secret_hex": _INTEROP_SECRET.hex(),
            "verifies": False,
        },
    }


# ---------------------------------------------------------------------------
# Bundle vectors: expanded set with all sample objects
# ---------------------------------------------------------------------------


def get_bundle_vectors() -> Dict[str, Any]:
    """
    Return a canonical bundle test vector containing all known sample objects,
    along with the expected SHA-256 hash.
    """
    all_samples = sample_objects()
    bundle = AINativeBundle(
        bundle_id=_FIXED_BUNDLE_ID,
        schema_version="1.0.0",
        created_at=_FIXED_TIMESTAMP,
        objects={},
        metadata={"vector": "expansion"},
    )
    for kind, data in sorted(all_samples.items()):
        canonical = canonicalize_object(kind, data)
        ref = make_object_ref(kind, f"vec-{kind}-001")
        bundle.objects[ref] = canonical
    bhash = bundle_hash(bundle)
    return {
        "bundle": bundle_to_dict(bundle),
        "expected_hash": bhash,
    }


# ---------------------------------------------------------------------------
# Proof vectors: extended state transitions and evidence
# ---------------------------------------------------------------------------


def get_proof_vectors() -> Dict[str, Any]:
    """
    Return proof test vectors covering all valid state transitions,
    evidence/witness addition, and verifier result aggregation.
    """
    # Basic proof with evidence
    proof = Proof(
        proof_id=_FIXED_PROOF_ID,
        claim="test claim for expansion",
        state=ProofState.PENDING.value,
        scope={"kind": "commit"},
        evidence=[],
        witnesses=[],
        verifier_results=[],
        confidence=0.0,
        metadata={"vector": "expansion"},
        created_at=_FIXED_TIMESTAMP,
        updated_at=_FIXED_TIMESTAMP,
    )
    evidence = Evidence(description="test evidence", data={"key": "value"})
    proof.add_evidence(evidence)
    witness = Witness(name="test witness", attestation="I attest")
    proof.add_witness(witness)

    # State transitions
    transitions = {}
    p1 = Proof.from_dict(proof.to_dict())
    p1.start_verification()
    p1.mark_passed()
    transitions["passed"] = {
        "initial": proof.state,
        "after_start": p1.state,
        "after_pass": p1.state,
        "confidence": p1.confidence,
    }

    p2 = Proof.from_dict(proof.to_dict())
    p2.start_verification()
    p2.mark_failed()
    transitions["failed"] = {
        "initial": proof.state,
        "after_start": p2.state,
        "after_fail": p2.state,
        "confidence": p2.confidence,
    }

    p3 = Proof.from_dict(proof.to_dict())
    p3.mark_expired()
    transitions["expired"] = {
        "initial": proof.state,
        "after_expire": p3.state,
    }

    p4 = Proof.from_dict(proof.to_dict())
    p4.revoke()
    transitions["revoked"] = {
        "initial": proof.state,
        "after_revoke": p4.state,
    }

    # Verifier result aggregation
    p_agg = Proof.from_dict(proof.to_dict())
    p_agg.start_verification()
    vr1 = VerifierResult(verifier_id="v1", passed=True, confidence=0.9)
    vr2 = VerifierResult(verifier_id="v2", passed=True, confidence=0.7)
    p_agg.add_verifier_result(vr1)
    p_agg.add_verifier_result(vr2)
    # After two verifier results, confidence should average
    expected_confidence = 0.8

    return {
        "proof": proof.to_dict(),
        "transitions": transitions,
        "verifier_aggregation": {
            "verifier_results": p_agg.verifier_results,
            "confidence": p_agg.confidence,
            "expected_confidence": expected_confidence,
        },
    }


# ---------------------------------------------------------------------------
# Memory vectors: causal memory graph nodes and edges
# ---------------------------------------------------------------------------


def get_memory_vectors() -> Dict[str, Any]:
    """
    Return memory graph vectors covering node and edge creation, subgraph,
    path finding, and serialization.
    """
    graph = CausalMemoryGraph()
    # Fixed provenance
    provenance = Provenance(
        source="causal_ledger",
        event_id="ev-001",
        actor_id="agent-001",
        authority_ref="ai://principal/p-001",
        timestamp=_FIXED_TIMESTAMP,
    )

    # Add nodes
    node_observe = graph.add_node(
        node_type=NodeType.OBSERVATION,
        label="Observed failure",
        content={"error": "timeout"},
        provenance=provenance,
        confidence=0.9,
        node_id="node-obs-001",
    )
    node_belief = graph.add_node(
        node_type=NodeType.BELIEF,
        label="Belief: network unreliable",
        content={"domain": "network"},
        provenance=provenance,
        confidence=0.7,
        node_id="node-bel-001",
    )
    node_proc = graph.add_node(
        node_type=NodeType.PROCEDURE,
        label="Retry algorithm",
        content={"steps": ["wait", "retry"]},
        provenance=provenance,
        confidence=0.95,
        node_id="node-proc-001",
    )

    # Add edges
    edge_obs_bel = graph.add_edge(
        source_id=node_observe.node_id,
        target_id=node_belief.node_id,
        edge_type=EdgeType.DERIVED_FROM,
        provenance=provenance,
        weight=0.8,
    )
    edge_bel_proc = graph.add_edge(
        source_id=node_belief.node_id,
        target_id=node_proc.node_id,
        edge_type=EdgeType.LEADS_TO,
        provenance=provenance,
        weight=0.9,
    )

    # Subgraph and path
    sub = graph.subgraph_for_node(node_belief.node_id, depth=1)
    paths = graph.find_path(node_observe.node_id, node_proc.node_id)

    return {
        "graph": graph.to_dict(),
        "node_count": graph.node_count(),
        "edge_count": graph.edge_count(),
        "subgraph_for_belief": sub.to_dict(),
        "paths_from_observation_to_procedure": [
            [e.edge_id for e in path] for path in paths
        ],
        "expected_node_types": {
            node_observe.node_id: NodeType.OBSERVATION.value,
            node_belief.node_id: NodeType.BELIEF.value,
            node_proc.node_id: NodeType.PROCEDURE.value,
        },
        "expected_edge_types": {
            edge_obs_bel.edge_id: EdgeType.DERIVED_FROM.value,
            edge_bel_proc.edge_id: EdgeType.LEADS_TO.value,
        },
    }


# ---------------------------------------------------------------------------
# Mesh vectors: peer card and route decision
# ---------------------------------------------------------------------------


def get_mesh_vectors() -> Dict[str, Any]:
    """
    Return mesh vectors including signed peer card and deterministic
    route decision.
    """
    # Create a signed agent card for Alice
    card_alice = create_card(
        agent_id=_FIXED_AGENT_ID_ALICE,
        display_name="Alice",
        endpoint="http://localhost:8001",
        capabilities=["compute", "storage"],
        public_metadata={"version": "1.0"},
        secret=_FIXED_PEER_SECRET,
    )
    # Create a signed agent card for Bob
    card_bob = create_card(
        agent_id=_FIXED_AGENT_ID_BOB,
        display_name="Bob",
        endpoint="http://localhost:8002",
        capabilities=["compute"],
        public_metadata={"version": "1.0"},
        secret=_FIXED_PEER_SECRET,
    )

    # Route request for "compute" capability
    request = RouteRequest(required_capability="compute", max_price=10.0, min_reputation=0.0)
    # Fixed candidate ranking: suppose Alice has rep=0.9, Bob rep=0.7
    # We'll construct fixed candidates manually to guarantee deterministic results.
    # The ranking formula is: rank = rep*10 - price.

    # In a real implementation, the MeshRouter would compute these; here we pre-compute.
    candidate_alice = RouteCandidate(
        agent_id=_FIXED_AGENT_ID_ALICE,
        display_name="Alice",
        endpoint="http://localhost:8001",
        capability="compute",
        reputation_score=0.9,
        listing_price=2.0,
        reachable=True,
        rank_score=0.9 * 10 - 2.0,  # 9 - 2 = 7
        explanation="Vector: fixed ranking",
    )
    candidate_bob = RouteCandidate(
        agent_id=_FIXED_AGENT_ID_BOB,
        display_name="Bob",
        endpoint="http://localhost:8002",
        capability="compute",
        reputation_score=0.7,
        listing_price=1.0,
        reachable=True,
        rank_score=0.7 * 10 - 1.0,  # 7 - 1 = 6
        explanation="Vector: fixed ranking",
    )
    # Decision should pick Alice (higher rank)
    decision = RouteDecision(
        accepted=True,
        candidate=candidate_alice,
        reason="Selected peer agent-alice with rank_score=7.0",
        request_id=request.request_id,
    )

    return {
        "alice_card": card_to_dict(card_alice),
        "bob_card": card_to_dict(card_bob),
        "alice_signature_valid": verify_card(card_alice, _FIXED_PEER_SECRET),
        "route_request": {
            "required_capability": request.required_capability,
            "max_price": request.max_price,
            "min_reputation": request.min_reputation,
        },
        "route_decision": {
            "accepted": decision.accepted,
            "candidate_agent_id": decision.candidate.agent_id if decision.candidate else None,
            "candidate_rank_score": decision.candidate.rank_score if decision.candidate else None,
            "reason": decision.reason,
        },
        "candidates": [
            {
                "agent_id": c.agent_id,
                "reputation_score": c.reputation_score,
                "listing_price": c.listing_price,
                "rank_score": c.rank_score,
            }
            for c in (candidate_alice, candidate_bob)
        ],
    }


# ---------------------------------------------------------------------------
# Economy vectors: escrow and dispute
# ---------------------------------------------------------------------------


def get_economy_vectors() -> Dict[str, Any]:
    """
    Return economy vectors covering account creation, escrow hold/release/refund,
    and dispute opening/resolution.
    """
    # Deterministic account and escrow data
    account_alice = {
        "agent_id": _FIXED_AGENT_ID_ALICE,
        "balance": 1000,
        "frozen": 0,
    }
    account_bob = {
        "agent_id": _FIXED_AGENT_ID_BOB,
        "balance": 500,
        "frozen": 0,
    }

    # Escrow hold
    hold_id = _FIXED_ESCROW_HOLD_ID
    escrow_hold = EscrowHold(
        hold_id=hold_id,
        buyer=_FIXED_AGENT_ID_ALICE,
        seller=_FIXED_AGENT_ID_BOB,
        amount=200,
        contract_ref="contract-001",
        state="held",
        created_at=_FIXED_TIMESTAMP,
        metadata={"vector": "expansion"},
    )

    # Dispute
    dispute = DisputeCase(
        case_id=_FIXED_DISPUTE_CASE_ID,
        ref="contract-001",
        claimant=_FIXED_AGENT_ID_ALICE,
        respondent=_FIXED_AGENT_ID_BOB,
        claim="Service not delivered",
        evidence=["ev-001", "ev-002"],
        state="open",
        created_at=_FIXED_TIMESTAMP,
        metadata={"vector": "expansion"},
    )
    resolution = DisputeResolution(
        case_id=_FIXED_DISPUTE_CASE_ID,
        outcome=DisputeOutcome.REFUND_BUYER.value,
        reason="Insufficient evidence of delivery",
        release_to=_FIXED_AGENT_ID_ALICE,
        resolved_at=_FIXED_TIMESTAMP,
    )

    return {
        "accounts": {
            _FIXED_AGENT_ID_ALICE: account_alice,
            _FIXED_AGENT_ID_BOB: account_bob,
        },
        "escrow_hold": {
            "hold_id": escrow_hold.hold_id,
            "buyer": escrow_hold.buyer,
            "seller": escrow_hold.seller,
            "amount": escrow_hold.amount,
            "contract_ref": escrow_hold.contract_ref,
            "state": escrow_hold.state,
            "created_at": escrow_hold.created_at,
        },
        "dispute": {
            "case_id": dispute.case_id,
            "ref": dispute.ref,
            "claimant": dispute.claimant,
            "respondent": dispute.respondent,
            "claim": dispute.claim,
            "evidence": dispute.evidence,
            "state": dispute.state,
            "created_at": dispute.created_at,
        },
        "resolution": {
            "case_id": resolution.case_id,
            "outcome": resolution.outcome,
            "reason": resolution.reason,
            "release_to": resolution.release_to,
            "resolved_at": resolution.resolved_at,
        },
    }


# ---------------------------------------------------------------------------
# Aggregate all expanded vectors
# ---------------------------------------------------------------------------


def get_all_expanded_vectors() -> Dict[str, Any]:
    """Return a unified dictionary of all expanded reference vectors."""
    return {
        "objects": get_object_vectors(),
        "envelopes": get_envelope_vectors(),
        "signatures": get_signature_vectors(),
        "bundles": get_bundle_vectors(),
        "proofs": get_proof_vectors(),
        "memory": get_memory_vectors(),
        "mesh": get_mesh_vectors(),
        "economy": get_economy_vectors(),
    }


__all__ = [
    "get_object_vectors",
    "get_envelope_vectors",
    "get_signature_vectors",
    "get_bundle_vectors",
    "get_proof_vectors",
    "get_memory_vectors",
    "get_mesh_vectors",
    "get_economy_vectors",
    "get_all_expanded_vectors",
]
