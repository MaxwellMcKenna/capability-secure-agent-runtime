"""
Compatibility adapters for DS-050 objects.

Provides conversion helpers from DS-050 dataclasses/stores into canonical
schema objects and portable bundles.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from agent_environment_lab.ai_native.bundle import (
    AINativeBundle,
    add_object,
    create_bundle,
)
from agent_environment_lab.ai_native.capability_wallet import WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalEvent
from agent_environment_lab.ai_native.contract import Contract
from agent_environment_lab.ai_native.intent_cell import IntentCell
from agent_environment_lab.ai_native.schemas import canonicalize_object
from agent_environment_lab.ai_native.state_capsule import StateCapsule

# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def intent_to_object(intent: Union[IntentCell, Dict[str, Any]]) -> Dict[str, Any]:
    """Convert an IntentCell or mapping to a canonical intent object dict.

    Args:
        intent: An IntentCell instance or a dict with intent fields.

    Returns:
        A canonicalized intent object dict that validates with schemas.py.
    """
    if isinstance(intent, IntentCell):
        data: Dict[str, Any] = {
            "intent_id": intent.intent_id,
            "owner": intent.owner,
            "goal": intent.goal,
            "state": intent.status,
            "priority": 1.0,
            "constraints": [],
            "capsule_refs": [],
        }
        if intent.budget is not None:
            data["priority"] = float(intent.budget)
        if intent.metadata:
            if "constraints" in intent.metadata:
                data["constraints"] = intent.metadata["constraints"]
            if "capsule_refs" in intent.metadata:
                data["capsule_refs"] = intent.metadata["capsule_refs"]
            if "delegated_to" in intent.metadata:
                data["delegated_to"] = intent.metadata["delegated_to"]
    else:
        data = dict(intent)
        # Ensure required fields have defaults if missing
        data.setdefault("state", "active")
        data.setdefault("priority", 1.0)
        data.setdefault("constraints", [])
        data.setdefault("capsule_refs", [])

    return canonicalize_object("intent", data)


def capsule_to_object(capsule: Union[StateCapsule, Dict[str, Any]]) -> Dict[str, Any]:
    """Convert a StateCapsule or mapping to a canonical capsule object dict.

    Args:
        capsule: A StateCapsule instance or a dict with capsule fields.

    Returns:
        A canonicalized capsule object dict that validates with schemas.py.
    """
    if isinstance(capsule, StateCapsule):
        data: Dict[str, Any] = {
            "capsule_id": capsule.capsule_id,
            "owner": capsule.owner,
            "artifacts": capsule.artifacts,
            "provenance": [],
            "constraints": [],
            "export_policy": {},
        }
        # Build provenance list from provenance dict
        if capsule.provenance:
            data["provenance"] = [
                {"key": k, "value": v} for k, v in capsule.provenance.items()
            ]
        if capsule.metadata:
            if "constraints" in capsule.metadata:
                data["constraints"] = capsule.metadata["constraints"]
            if "export_policy" in capsule.metadata:
                data["export_policy"] = capsule.metadata["export_policy"]
    else:
        data = dict(capsule)
        data.setdefault("provenance", [])
        data.setdefault("constraints", [])
        data.setdefault("export_policy", {})

    return canonicalize_object("capsule", data)


def grant_to_object(grant: Union[WalletGrant, Dict[str, Any]]) -> Dict[str, Any]:
    """Convert a WalletGrant or mapping to a canonical capability object dict.

    Args:
        grant: A WalletGrant instance or a dict with grant fields.

    Returns:
        A canonicalized capability object dict that validates with schemas.py.
    """
    if isinstance(grant, WalletGrant):
        data: Dict[str, Any] = {
            "capability_id": grant.token_id,
            "issuer": grant.subject,
            "holder": grant.intent_id,
            "target": grant.adapter,
            "action": grant.allowed_actions[0] if grant.allowed_actions else "*",
            "caveats": list(grant.caveats),
            "revoked": grant.status == "revoked",
        }
        if grant.expires_at:
            data["expires_at"] = grant.expires_at
    else:
        data = dict(grant)
        data.setdefault("caveats", [])
        data.setdefault("revoked", False)

    return canonicalize_object("capability", data)


def event_to_object(event: Union[CausalEvent, Dict[str, Any]]) -> Dict[str, Any]:
    """Convert a CausalEvent or mapping to a canonical event object dict.

    Args:
        event: A CausalEvent instance or a dict with event fields.

    Returns:
        A canonicalized event object dict that validates with schemas.py.
    """
    if isinstance(event, CausalEvent):
        data: Dict[str, Any] = {
            "event_id": event.event_id,
            "kind": event.event_type,
            "source": event.actor_id,
            "timestamp": event.created_at,
            "data": {
                "intent_id": event.intent_id,
                "object_ref": event.object_ref,
                "authority_ref": event.authority_ref,
                "evidence": event.evidence,
                "before_state": event.before_state,
                "after_state": event.after_state,
                "verifier": event.verifier,
                "passed": event.passed,
            },
            "causal_parents": [],
        }
        if event.metadata:
            if "causal_parents" in event.metadata:
                data["causal_parents"] = event.metadata["causal_parents"]
    else:
        data = dict(event)
        data.setdefault("causal_parents", [])
        if "timestamp" not in data:
            data["timestamp"] = data.get("created_at", "")

    return canonicalize_object("event", data)


def contract_to_object(contract: Union[Contract, Dict[str, Any]]) -> Dict[str, Any]:
    """Convert a Contract or mapping to a canonical contract object dict.

    Args:
        contract: A Contract instance or a dict with contract fields.

    Returns:
        A canonicalized contract object dict that validates with schemas.py.
    """
    if isinstance(contract, Contract):
        data: Dict[str, Any] = {
            "contract_id": contract.contract_id,
            "requester": contract.requester_id,
            "provider": contract.provider_id,
            "task": contract.task,
            "price": {"amount": contract.price, "currency": contract.currency},
            "deadline": contract.deadline,
            "state": contract.state,
            "proofs": [],
            "verifier_refs": [],
        }
        if contract.verifier:
            data["verifier_refs"] = [contract.verifier]
        if contract.metadata:
            if "proofs" in contract.metadata:
                data["proofs"] = contract.metadata["proofs"]
            if "verifier_refs" in contract.metadata:
                data["verifier_refs"] = contract.metadata["verifier_refs"]
    else:
        data = dict(contract)
        data.setdefault("proofs", [])
        data.setdefault("verifier_refs", [])
        # Normalize price if it's a number
        if isinstance(data.get("price"), (int, float)):
            data["price"] = {"amount": data["price"], "currency": "USD"}

    return canonicalize_object("contract", data)


def object_from_mapping(kind: str, mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a generic mapping to a canonical object dict for the given kind.

    Args:
        kind: The schema kind (e.g., "intent", "capsule", "capability", "event", "contract").
        mapping: A dict with fields for the given kind.

    Returns:
        A canonicalized object dict that validates with schemas.py.

    Raises:
        ValueError: If kind is not one of the supported kinds.
    """
    kind_to_converter = {
        "intent": intent_to_object,
        "capsule": capsule_to_object,
        "capability": grant_to_object,
        "event": event_to_object,
        "contract": contract_to_object,
    }
    converter = kind_to_converter.get(kind)
    if converter is None:
        # Fallback: try direct canonicalization
        return canonicalize_object(kind, mapping)
    return converter(mapping)


def bundle_from_runtime_objects(
    objects: Iterable[Tuple[str, str, object]],
) -> AINativeBundle:
    """Create an AINativeBundle from runtime objects.

    Args:
        objects: An iterable of (kind, object_id, object) tuples.
                 Supported kinds: "intent", "capsule", "capability", "event", "contract".
                 The object can be a dataclass instance or a dict.

    Returns:
        An AINativeBundle containing the converted objects.

    Raises:
        ValueError: If an unsupported kind is encountered.
    """
    bundle = create_bundle(metadata={"source": "runtime_objects"})

    kind_to_converter = {
        "intent": intent_to_object,
        "capsule": capsule_to_object,
        "capability": grant_to_object,
        "event": event_to_object,
        "contract": contract_to_object,
    }

    for kind, object_id, obj in objects:
        converter = kind_to_converter.get(kind)
        if converter is None:
            raise ValueError(
                f"Unsupported kind: {kind!r}. "
                f"Supported kinds: {sorted(kind_to_converter.keys())}"
            )
        data = converter(obj)
        bundle = add_object(bundle, kind, object_id, data)

    return bundle
