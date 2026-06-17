#!/usr/bin/env python3
"""Demonstrate bitemporal memory with capability-bounded operations."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agent_environment_lab.bitemporal import (
    BitemporalStore,
    MemoryFact,
    MemoryPermissionDenied,
    jsonl,
    memory_fact_json,
)
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.memory_vector import VectorIndex, toy_embed


def main() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        gate = CapabilityGate()
        store = BitemporalStore(root / "memory.sqlite")
        vectors = VectorIndex(root / "memory.vectors.json")

        write_cap = issue(gate, "memory:write")
        read_cap = issue(gate, "memory:read")
        update_cap = issue(gate, "memory:update")
        delete_cap = issue(gate, "memory:delete")
        vector_cap = issue(gate, "memory:vector_search")

        acme = store.insert(
            fact("alice_works_acme", "alice", "works_at", "Acme", "2024-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
            gate,
            write_cap,
        )
        beta = store.insert(
            fact("alice_works_beta", "alice", "works_at", "Beta", "2026-01-01T00:00:00Z", None),
            gate,
            write_cap,
        )

        where_2025 = store.query("alice", "works_at", "2025-06-01T00:00:00Z", gate=gate, capability_id=read_cap)
        where_2026 = store.query("alice", "works_at", "2026-04-01T00:00:00Z", gate=gate, capability_id=read_cap)
        print(f"AS OF valid 2025-06: {where_2025[0].object_value}")
        print(f"AS OF valid 2026-04: {where_2026[0].object_value}")

        updated = store.update(beta.fact_id, "Beta (contract ends 2026-12)", "2026-12-31T00:00:00Z", gate, update_cap)
        print("Beta history after update:")
        print(jsonl(store.history(beta.fact_id, gate, read_cap)).strip())

        deleted = store.delete(acme.fact_id, gate, delete_cap)
        print(f"Deleted Acme fact by closing valid_to={deleted.valid_to}; rows retained={len(store.history(acme.fact_id, gate, read_cap))}")

        try:
            store.insert(fact("denied", "mallory", "claims", "admin", "2026-01-01T00:00:00Z", None), gate, read_cap)
        except MemoryPermissionDenied as exc:
            print(f"PASS: write without memory:write denied ({exc})")

        for item in [
            acme,
            updated,
            fact("alice_city", "alice", "lives_in", "New York", "2024-01-01T00:00:00Z", None),
            fact("bob_city", "bob", "lives_in", "Boston", "2024-01-01T00:00:00Z", None),
            fact("carol_role", "carol", "role", "engineer", "2024-01-01T00:00:00Z", None),
        ]:
            if item.fact_id not in store.list_fact_ids():
                item = store.insert(item, gate, write_cap)
            vectors.add(item.fact_id, toy_embed(f"{item.subject} {item.predicate} {item.object_value}"))

        results = vectors.search(toy_embed("alice employer beta"), k=3, gate=gate, capability_id=vector_cap)
        print("Vector search:")
        for fact_id, score in results:
            print(f"  {fact_id}: {score:.3f}")

        try:
            vectors.search(toy_embed("alice"), gate=gate, capability_id=read_cap)
        except MemoryPermissionDenied as exc:
            print(f"PASS: vector search without memory:vector_search denied ({exc})")

        print("Full audit trail:")
        print(json.dumps(store.audit_rows(), indent=2, sort_keys=True))
        print("PASS: bitemporal demo complete")


def issue(gate: CapabilityGate, action: str) -> str:
    return gate.issue(
        subject="agent:demo",
        adapter="memory",
        allowed_actions=(action,),
        granted_capabilities=(action,),
    ).token_id


def fact(
    fact_id: str,
    subject: str,
    predicate: str,
    object_value: object,
    valid_from: str,
    valid_to: str | None,
) -> MemoryFact:
    return MemoryFact(
        fact_id=fact_id,
        subject=subject,
        predicate=predicate,
        object_value=object_value,
        valid_from=valid_from,
        valid_to=valid_to,
        tx_from="1970-01-01T00:00:00Z",
        tx_to=None,
        source="system",
        confidence=0.9,
        tags=["demo"],
    )


if __name__ == "__main__":
    main()
