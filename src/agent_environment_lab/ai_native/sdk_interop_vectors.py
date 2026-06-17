"""
SDK interop vectors: canonical test vectors for object refs, protocol envelopes,
bundles, and proofs to support cross-SDK conformance testing (Python and TypeScript).

Provides fixed, deterministic vectors that any SDK implementation can use to
verify correctness against the AI-native object model.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    ObjectRef,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    envelope_to_dict,
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.bundle import (
    AINativeBundle,
    create_bundle,
    add_object,
    bundle_to_dict,
    bundle_hash,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
)
from agent_environment_lab.ai_native.schemas import canonicalize_object
from agent_environment_lab.ai_native.schema_conformance import sample_objects

# ---------------------------------------------------------------------------
# Fixed deterministic inputs – MUST NOT change between versions
# ---------------------------------------------------------------------------

# 32-byte secret for protocol envelope signing
_INTEROP_SECRET = b"vector-secret-for-sdk-testing-0123456789"

# Fixed IDs, nonces, timestamps to guarantee reproducible vectors
_FIXED_ENVELOPE_ID = "env-00000000-0000-4000-a000-000000000001"
_FIXED_BUNDLE_ID = "bundle-00000-0000-4000-a000-000000000001"
_FIXED_PROOF_ID = "proof-vec-001"
_FIXED_NONCE = "nonce-00000000-0000-4000-a000-000000000001"
_FIXED_TIMESTAMP = "2025-01-01T00:00:00.000000Z"

# Object ids for bundle objects
_OBJECT_KINDS = ("principal", "capsule", "intent")


# ---------------------------------------------------------------------------
# Object Reference Vectors
# ---------------------------------------------------------------------------

def get_object_ref_vectors() -> List[Dict[str, Any]]:
    """
    Return a list of object reference test vectors.

    Each vector is a dict with one of the following shapes:

    Valid creation/pair:
        kind, object_id -> expected_ref
    Valid parse:
        ref -> expected_kind, expected_object_id
    Invalid:
        expect_make_error (True) or expect_parse_error (True)
    """
    vectors: List[Dict[str, Any]] = []

    # --- valid references --------------------------------------------------
    for kind in sorted(_OBJECT_KINDS):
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

    # --- invalid references -------------------------------------------------
    vectors.append({
        "description": "scheme: http",
        "ref": "http://agent/test",
        "expect_parse_error": True,
    })
    vectors.append({
        "description": "unknown kind",
        "kind": "unknown",
        "object_id": "x",
        "expect_make_error": True,
    })
    vectors.append({
        "description": "empty object_id",
        "kind": "agent",
        "object_id": "",
        "expect_make_error": True,
    })
    vectors.append({
        "description": "path traversal",
        "ref": "ai://agent/../secret",
        "expect_parse_error": True,
    })
    vectors.append({
        "description": "query string",
        "ref": "ai://agent/a?q=1",
        "expect_parse_error": True,
    })
    vectors.append({
        "description": "fragment",
        "ref": "ai://agent/a#s",
        "expect_parse_error": True,
    })

    return vectors


# ---------------------------------------------------------------------------
# Protocol Envelope Vector
# ---------------------------------------------------------------------------

def get_protocol_envelope_vector() -> Dict[str, Any]:
    """
    Return a canonical signed protocol envelope test vector.

    The vector includes everything needed to re-create and verify the envelope:
      - envelope: dict of all fields except signature
      - secret_hex: hex-encoded signing secret (INTEROP_SECRET)
      - expected_signature: the HMAC-SHA256 hex signature
      - expected_verify_true: True  (when verified with correct secret)
      - expected_verify_false_with_wrong_key: False
    """
    sender_ref = make_object_ref("agent", "alice")
    recipient_ref = make_object_ref("agent", "bob")

    # Build envelope explicitly with all deterministic fields
    envelope = ProtocolEnvelope(
        envelope_id=_FIXED_ENVELOPE_ID,
        protocol="agent_port",
        message_type="ping",
        sender_ref=sender_ref,
        recipient_ref=recipient_ref,
        body={"test": True},
        object_refs=[],
        nonce=_FIXED_NONCE,
        created_at=_FIXED_TIMESTAMP,
        signature="",
    )

    # Sign with the interop secret
    signed = sign_envelope(envelope, _INTEROP_SECRET)

    return {
        "envelope": {
            "envelope_id": _FIXED_ENVELOPE_ID,
            "protocol": "agent_port",
            "message_type": "ping",
            "sender_ref": sender_ref,
            "recipient_ref": recipient_ref,
            "body": {"test": True},
            "object_refs": [],
            "nonce": _FIXED_NONCE,
            "created_at": _FIXED_TIMESTAMP,
        },
        "secret_hex": _INTEROP_SECRET.hex(),
        "expected_signature": signed.signature,
        "expected_verify_true": True,
        "expected_verify_false_with_wrong_key": False,
    }


# ---------------------------------------------------------------------------
# Bundle Vector
# ---------------------------------------------------------------------------

def get_bundle_vector() -> Dict[str, Any]:
    """
    Return a canonical bundle test vector.

    Contains a bundle with three well-known objects (principal, capsule, intent)
    and the deterministic SHA-256 hash of the bundle.
    """
    # Start with an empty bundle using fixed metadata
    bundle = AINativeBundle(
        bundle_id=_FIXED_BUNDLE_ID,
        schema_version="1.0.0",
        created_at=_FIXED_TIMESTAMP,
        objects={},
        metadata={"vector": "test"},
    )

    # Add sample objects for each kind
    all_samples = sample_objects()
    for kind in _OBJECT_KINDS:
        if kind in all_samples:
            oid = f"vec-{kind}-001"
            data = all_samples[kind]
            # canonicalize to guarantee correct schema
            canonical = canonicalize_object(kind, data)
            ref = make_object_ref(kind, oid)
            bundle.objects[ref] = canonical

    # Compute the expected hash
    bhash = bundle_hash(bundle)

    return {
        "bundle": bundle_to_dict(bundle),
        "expected_hash": bhash,
    }


# ---------------------------------------------------------------------------
# Proof Vector
# ---------------------------------------------------------------------------

def get_proof_vector() -> Dict[str, Any]:
    """
    Return a canonical proof test vector.

    Includes a fully specified proof and the expected results of valid state
    transitions (pending -> verifying -> passed / failed).
    """
    # Create a proof with all fields explicitly set
    proof = Proof(
        proof_id=_FIXED_PROOF_ID,
        claim="test claim for interop",
        state=ProofState.PENDING.value,
        scope={"kind": "commit"},
        evidence=[],
        witnesses=[],
        verifier_results=[],
        confidence=0.0,
        metadata={"vector": "test"},
        created_at=_FIXED_TIMESTAMP,
        updated_at=_FIXED_TIMESTAMP,
    )

    # Record the expected JSON representation
    expected_json = proof.to_json()

    # Execute valid state transitions
    proof_clone = Proof.from_json(expected_json)
    proof_clone.start_verification()
    verifying_state = proof_clone.state
    proof_clone.mark_passed()
    passed_state = proof_clone.state

    # Failure branch
    proof2 = Proof.from_json(expected_json)
    proof2.start_verification()
    proof2.mark_failed()
    failed_state = proof2.state

    return {
        "proof": proof.to_dict(),
        "expected_json": expected_json,
        "transitions": {
            "pending": ProofState.PENDING.value,
            "verifying": verifying_state,
            "passed": passed_state,
            "failed": failed_state,
        },
    }
