"""Tests for the ObjectAddressSpace module."""

import json
import unittest

from agent_environment_lab.ai_native.object_address_space import (
    AddressNotFoundError,
    DuplicateAddressError,
    InvalidLifecycleTransitionError,
    InvalidObjectReferenceError,
    InvalidOwnerReferenceError,
    LifecycleState,
    ObjectAddress,
    ObjectAddressSpace,
    TransitionProof,
    UnauthorizedTransitionError,
    allowed_transition,
)


class TestAllowedTransition(unittest.TestCase):
    def test_valid_transitions(self):
        self.assertTrue(allowed_transition(LifecycleState.DRAFT, LifecycleState.ACTIVE))
        self.assertTrue(allowed_transition(LifecycleState.ACTIVE, LifecycleState.SUSPENDED))
        self.assertTrue(allowed_transition(LifecycleState.ACTIVE, LifecycleState.TERMINATED))
        self.assertTrue(allowed_transition(LifecycleState.ACTIVE, LifecycleState.ARCHIVED))
        self.assertTrue(allowed_transition(LifecycleState.SUSPENDED, LifecycleState.ACTIVE))
        self.assertTrue(allowed_transition(LifecycleState.SUSPENDED, LifecycleState.TERMINATED))
        self.assertTrue(allowed_transition(LifecycleState.SUSPENDED, LifecycleState.ARCHIVED))
        self.assertTrue(allowed_transition(LifecycleState.TERMINATED, LifecycleState.ARCHIVED))

    def test_invalid_transitions(self):
        self.assertFalse(allowed_transition(LifecycleState.ARCHIVED, LifecycleState.ACTIVE))
        self.assertFalse(allowed_transition(LifecycleState.ARCHIVED, LifecycleState.TERMINATED))
        self.assertFalse(allowed_transition(LifecycleState.TERMINATED, LifecycleState.ACTIVE))
        self.assertFalse(allowed_transition(LifecycleState.DRAFT, LifecycleState.SUSPENDED))


class TestObjectAddress(unittest.TestCase):
    def setUp(self):
        self.owner = "ai://principal/owner-1"
        self.obj_ref = "ai://intent/obj-1"

    def test_creation_and_serialization(self):
        addr = ObjectAddress(
            local_id="local-1",
            object_ref=self.obj_ref,
            version="1.0.0",
            owner=self.owner,
            trust_domain="test",
            lifecycle=LifecycleState.DRAFT,
        )
        self.assertEqual(addr.local_id, "local-1")
        self.assertEqual(addr.lifecycle, LifecycleState.DRAFT)
        self.assertIsNotNone(addr.created_at)
        self.assertEqual(addr.created_at, addr.updated_at)

        d = addr.to_dict()
        self.assertEqual(d["local_id"], "local-1")
        self.assertEqual(d["lifecycle"], "draft")

        recreated = ObjectAddress.from_dict(d)
        self.assertEqual(recreated, addr)

    def test_missing_required_fields_raises_error(self):
        with self.assertRaises(ValueError):
            ObjectAddress(
                local_id="",
                object_ref=self.obj_ref,
                version="1",
                owner=self.owner,
                trust_domain="td",
                lifecycle=LifecycleState.DRAFT,
            )


class TestObjectAddressSpace(unittest.TestCase):
    def setUp(self):
        self.owner = "ai://principal/owner-1"
        self.obj_ref = "ai://intent/obj-1"
        self.space = ObjectAddressSpace()

    def test_register_and_resolve(self):
        addr = self.space.register(
            local_id="lid-1",
            object_ref=self.obj_ref,
            version="1.0",
            owner=self.owner,
            trust_domain="domain",
        )
        self.assertEqual(addr.lifecycle, LifecycleState.DRAFT)

        resolved = self.space.resolve("lid-1")
        self.assertEqual(resolved, addr)

    def test_register_duplicate_raises_error(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        with self.assertRaises(DuplicateAddressError):
            self.space.register("lid-1", "ai://capsule/other", "2.0", self.owner, "td")

    def test_resolve_missing_raises_error(self):
        with self.assertRaises(AddressNotFoundError):
            self.space.resolve("nonexistent")

    def test_update_lifecycle_with_owner_authority_succeeds(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        proof: TransitionProof = {}
        updated = self.space.update_lifecycle(
            "lid-1",
            LifecycleState.ACTIVE,
            proof=proof,
            acting_principal=self.owner,
        )
        self.assertEqual(updated.lifecycle, LifecycleState.ACTIVE)

    def test_update_lifecycle_with_non_owner_fails_without_verifier(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        proof: TransitionProof = {}
        with self.assertRaises(UnauthorizedTransitionError):
            self.space.update_lifecycle(
                "lid-1",
                LifecycleState.ACTIVE,
                proof=proof,
                acting_principal="ai://principal/stranger",
            )

    def test_update_lifecycle_with_verifier_allows_delegated_authority(self):
        # Define a simple verifier that accepts any proof containing a token_id
        def verify(proof: TransitionProof, addr: ObjectAddress, action: str) -> bool:
            return "token_id" in proof

        space = ObjectAddressSpace(proof_verifier=verify)
        space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        proof: TransitionProof = {"token_id": "cap-1"}
        updated = space.update_lifecycle(
            "lid-1",
            LifecycleState.ACTIVE,
            proof=proof,
            acting_principal="ai://principal/delegate",
        )
        self.assertEqual(updated.lifecycle, LifecycleState.ACTIVE)

    def test_verifier_rejects_invalid_proof(self):
        def strict_verify(proof: TransitionProof, addr: ObjectAddress, action: str) -> bool:
            return proof.get("authorized", False) is True

        space = ObjectAddressSpace(proof_verifier=strict_verify)
        space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        with self.assertRaises(UnauthorizedTransitionError):
            space.update_lifecycle(
                "lid-1",
                LifecycleState.ACTIVE,
                proof={"authorized": False},
                acting_principal="ai://principal/delegate",
            )

    def test_invalid_lifecycle_transition_raises_error(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        # ARCHIVED is final, cannot go anywhere
        self.space.update_lifecycle("lid-1", LifecycleState.ACTIVE, proof={}, acting_principal=self.owner)
        self.space.update_lifecycle("lid-1", LifecycleState.ARCHIVED, proof={}, acting_principal=self.owner)
        with self.assertRaises(InvalidLifecycleTransitionError):
            self.space.update_lifecycle(
                "lid-1",
                LifecycleState.ACTIVE,
                proof={},
                acting_principal=self.owner,
            )

    def test_set_mesh_id_with_owner_authority(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        self.space.set_mesh_id("lid-1", "mesh-123", proof={}, acting_principal=self.owner)
        addr = self.space.resolve("lid-1")
        self.assertEqual(addr.mesh_id, "mesh-123")

    def test_set_mesh_id_unauthorized(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        with self.assertRaises(UnauthorizedTransitionError):
            self.space.set_mesh_id(
                "lid-1", "mesh-123", proof={}, acting_principal="ai://principal/other"
            )

    def test_clear_mesh_id(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        self.space.set_mesh_id("lid-1", "mesh-123", proof={}, acting_principal=self.owner)
        self.space.clear_mesh_id("lid-1", proof={}, acting_principal=self.owner)
        self.assertIsNone(self.space.resolve("lid-1").mesh_id)

    def test_serialization_roundtrip(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        self.space.update_lifecycle("lid-1", LifecycleState.ACTIVE, proof={}, acting_principal=self.owner)
        data = self.space.to_dict()
        # Use a verifier that always returns True so we can verify roundtrip without re-evaluating
        space2 = ObjectAddressSpace.from_dict(data, proof_verifier=lambda p, a, act: True)
        addr2 = space2.resolve("lid-1")
        self.assertEqual(addr2.lifecycle, LifecycleState.ACTIVE)
        self.assertEqual(addr2.owner, self.owner)

    def test_invalid_object_ref_raises_error(self):
        with self.assertRaises(InvalidObjectReferenceError):
            self.space.register("lid-1", "not-a-valid-ref", "1.0", self.owner, "td")

    def test_invalid_owner_ref_raises_error(self):
        with self.assertRaises(InvalidOwnerReferenceError):
            self.space.register("lid-1", self.obj_ref, "1.0", "not-owner", "td")

    def test_list_addresses(self):
        self.space.register("lid-1", self.obj_ref, "1.0", self.owner, "td")
        self.space.register("lid-2", "ai://capsule/cap-1", "1.0", self.owner, "td")
        addrs = self.space.list_addresses()
        self.assertEqual(len(addrs), 2)
        self.assertIn("lid-1", addrs)
        self.assertIn("lid-2", addrs)


if __name__ == "__main__":
    unittest.main()
