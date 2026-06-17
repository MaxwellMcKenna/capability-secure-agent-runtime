"""
Tests for authority calculus: authority modelling with principals,
objects, actions, scopes, caveats, expiry, delegation, proof, and revocation.
"""

import unittest
from datetime import datetime, timedelta, timezone

from agent_environment_lab.ai_native.authority_calculus import (
    AuthorityCalculus,
    AuthorityGrant,
    Delegation,
    Scope,
    Caveat,
    Revocation,
    Action,
    InvalidDelegationError,
    RevocationError,
    AuthorizationDeniedError,
    grant_to_dict,
    grant_from_dict,
    delegation_to_dict,
    delegation_from_dict,
)


class TestAuthorityCalculus(unittest.TestCase):

    def setUp(self):
        self.calc = AuthorityCalculus()

    # ---------- direct grant ----------

    def test_authorized_direct_grant(self):
        """Direct grant should authorize matching action."""
        scope = Scope(actions=("filesystem:read",), objects=("ai://file/1",))
        self.calc.issue_grant(
            issuer="admin",
            holder="agent-1",
            scope=scope,
        )
        action = Action(kind="filesystem:read", target="ai://file/1")
        self.assertTrue(self.calc.authorize("agent-1", action))

    def test_denied_scope_action_mismatch(self):
        """Action kind not in scope should be denied."""
        scope = Scope(actions=("filesystem:read",))
        self.calc.issue_grant(issuer="admin", holder="agent-1", scope=scope)
        action = Action(kind="filesystem:write", target="ai://file/1")
        self.assertFalse(self.calc.authorize("agent-1", action))

    def test_denied_scope_object_mismatch(self):
        """Object ref not in scope should be denied."""
        scope = Scope(actions=("filesystem:read",), objects=("ai://file/2",))
        self.calc.issue_grant(issuer="admin", holder="agent-1", scope=scope)
        action = Action(kind="filesystem:read", target="ai://file/1")
        self.assertFalse(self.calc.authorize("agent-1", action))

    def test_denied_expiry(self):
        """Expired grant should be denied."""
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        scope = Scope(actions=("filesystem:read",))
        self.calc.issue_grant(
            issuer="admin", holder="agent-1", scope=scope, expiry=past
        )
        action = Action(kind="filesystem:read")
        self.assertFalse(self.calc.authorize("agent-1", action))

    def test_denied_revoked_grant(self):
        """Revoked grant should be denied."""
        grant = self.calc.issue_grant(
            issuer="admin", holder="agent-1", scope=Scope(actions=("filesystem:read",))
        )
        self.calc.revoke_grant(grant.grant_id, reason="test")
        action = Action(kind="filesystem:read")
        self.assertFalse(self.calc.authorize("agent-1", action))

    # ---------- caveats ----------

    def test_caveat_deny_action(self):
        """Caveat blocking a specific action should deny that action."""
        scope = Scope(actions=("filesystem:read", "filesystem:delete"))
        self.calc.issue_grant(
            issuer="admin",
            holder="agent-1",
            scope=scope,
            caveats=[Caveat(predicate="deny_action:filesystem:delete")],
        )
        self.assertTrue(
            self.calc.authorize(
                "agent-1", Action(kind="filesystem:read", target="ai://file/1")
            )
        )
        self.assertFalse(
            self.calc.authorize(
                "agent-1", Action(kind="filesystem:delete", target="ai://file/1")
            )
        )

    def test_caveat_require_param(self):
        """Caveat requiring a parameter should deny if param missing/wrong."""
        scope = Scope(actions=("action:*",))
        self.calc.issue_grant(
            issuer="admin",
            holder="agent-1",
            scope=scope,
            caveats=[Caveat(predicate="require_param:env=production")],
        )
        self.assertTrue(
            self.calc.authorize(
                "agent-1",
                Action(kind="action:deploy", params={"env": "production"}),
            )
        )
        self.assertFalse(
            self.calc.authorize(
                "agent-1",
                Action(kind="action:deploy", params={"env": "staging"}),
            )
        )

    def test_unknown_caveat_fails_closed(self):
        """Unknown caveat predicate should deny (fail-safe)."""
        scope = Scope(actions=("action:*",))
        self.calc.issue_grant(
            issuer="admin",
            holder="agent-1",
            scope=scope,
            caveats=[Caveat(predicate="unknown:test")],
        )
        self.assertFalse(
            self.calc.authorize("agent-1", Action(kind="action:test"))
        )

    # ---------- delegation ----------

    def test_delegation_authorizes_chain(self):
        """Delegation chain should authorize delegatee."""
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("filesystem:read", "filesystem:write")),
            delegable=True,
        )
        # Alice delegates to Bob with narrower scope
        self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("filesystem:read",)),
        )
        self.assertTrue(
            self.calc.authorize("bob", Action(kind="filesystem:read", target="ai://file/1"))
        )
        self.assertFalse(
            self.calc.authorize("bob", Action(kind="filesystem:write", target="ai://file/1"))
        )

    def test_delegation_denied_if_base_grant_revoked(self):
        """If base grant is revoked, delegation chain is denied."""
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("filesystem:read",)),
            delegable=True,
        )
        self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("filesystem:read",)),
        )
        self.calc.revoke_grant(grant.grant_id, reason="test")
        self.assertFalse(
            self.calc.authorize("bob", Action(kind="filesystem:read"))
        )

    def test_delegation_denied_if_intermediate_revoked(self):
        """Revoking an intermediate delegation should deny access."""
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("*",)),
            delegable=True,
        )
        dl = self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("read",)),
        )
        # Bob further delegates to Charlie
        self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="bob",
            delegatee="charlie",
            scope=Scope(actions=("read",)),
            parent_delegation_id=dl.delegation_id,
        )
        self.assertTrue(
            self.calc.authorize("charlie", Action(kind="read"))
        )
        # Revoke Bob's delegation
        self.calc.revoke_delegation(dl.delegation_id, reason="test")
        self.assertFalse(
            self.calc.authorize("charlie", Action(kind="read"))
        )

    def test_delegation_scope_must_be_narrower(self):
        """Delegation must not expand scope."""
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("read",)),
            delegable=True,
        )
        with self.assertRaises(InvalidDelegationError):
            self.calc.delegate(
                base_grant_id=grant.grant_id,
                delegator="alice",
                delegatee="bob",
                scope=Scope(actions=("read", "write")),  # wider
            )

    def test_multi_level_chain_correct_scope_intersection(self):
        """Multi-level delegation correctly computes effective scope."""
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("a", "b", "c")),
            delegable=True,
        )
        d1 = self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("a", "b")),
        )
        self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="bob",
            delegatee="charlie",
            scope=Scope(actions=("a",)),
            parent_delegation_id=d1.delegation_id,
        )
        self.assertTrue(self.calc.authorize("charlie", Action(kind="a")))
        self.assertFalse(self.calc.authorize("charlie", Action(kind="b")))

    # ---------- delegation expiry propagation ----------

    def test_delegation_chain_expiry_denied_when_intermediate_expired(self):
        """If an intermediate delegation expires, the chain should be denied."""
        future = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("*",)),
            delegable=True,
            expiry=future,
        )
        # Alice delegates to Bob with short-lived expiry (but still in future)
        dl_bob = self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("*",)),
            expiry=past,  # already expired
        )
        # Bob attempts to delegate further (will fail because bob's authority is expired)
        with self.assertRaises(InvalidDelegationError):
            self.calc.delegate(
                base_grant_id=grant.grant_id,
                delegator="bob",
                delegatee="charlie",
                scope=Scope(actions=("*",)),
                parent_delegation_id=dl_bob.delegation_id,
            )
        # Charlie should not be authorized
        self.assertFalse(self.calc.authorize("charlie", Action(kind="read")))
        # Bob himself should be denied because his delegation is expired
        self.assertFalse(self.calc.authorize("bob", Action(kind="read")))

    def test_delegation_from_expired_grant_raises(self):
        """Cannot delegate from an already expired grant."""
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("*",)),
            delegable=True,
            expiry=past,
        )
        with self.assertRaises(InvalidDelegationError):
            self.calc.delegate(
                base_grant_id=grant.grant_id,
                delegator="alice",
                delegatee="bob",
                scope=Scope(actions=("*",)),
            )

    def test_delegation_shortened_expiry_propagates(self):
        """A delegation's expiry should be at most the chain's earliest expiry."""
        future_grant = (datetime.now(timezone.utc) + timedelta(hours=5)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        future_delegation = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("*",)),
            delegable=True,
            expiry=future_grant,
        )
        dl = self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("*",)),
            expiry=future_delegation,
        )
        # The effective expiry should be future_delegation (the earlier one).
        # Bob should be authorized now (it's not expired).
        self.assertTrue(self.calc.authorize("bob", Action(kind="read")))
        # Test that a further delegation cannot exceed future_delegation.
        with self.assertRaises(InvalidDelegationError):
            self.calc.delegate(
                base_grant_id=grant.grant_id,
                delegator="bob",
                delegatee="charlie",
                scope=Scope(actions=("*",)),
                parent_delegation_id=dl.delegation_id,
                expiry=future_grant,  # later than bob's
            )

    # ---------- serialization ----------

    def test_grant_serialization_roundtrip(self):
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="agent-1",
            scope=Scope(actions=("read",), objects=("obj1",), params_constraints={"k": "v"}),
            caveats=[Caveat("deny_action:write")],
            expiry="2025-12-31T23:59:59+00:00",
            delegable=True,
            proof_refs=("proof-1",),
        )
        data = grant_to_dict(grant)
        restored = grant_from_dict(data)
        self.assertEqual(grant.grant_id, restored.grant_id)
        self.assertEqual(grant.issuer, restored.issuer)
        self.assertEqual(grant.holder, restored.holder)
        self.assertEqual(grant.scope.actions, restored.scope.actions)
        self.assertEqual(grant.scope.objects, restored.scope.objects)
        self.assertEqual(grant.scope.params_constraints, restored.scope.params_constraints)
        self.assertEqual(grant.expiry, restored.expiry)
        self.assertEqual(grant.delegable, restored.delegable)
        self.assertEqual(len(grant.caveats), len(restored.caveats))
        self.assertEqual(grant.proof_refs, restored.proof_refs)

    def test_delegation_serialization_roundtrip(self):
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("*",)),
            delegable=True,
        )
        delegation = self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("read",)),
            caveats=[Caveat("require_param:x=1")],
            expiry="2025-06-01T00:00:00+00:00",
        )
        data = delegation_to_dict(delegation)
        restored = delegation_from_dict(data)
        self.assertEqual(delegation.delegation_id, restored.delegation_id)
        self.assertEqual(delegation.base_grant_id, restored.base_grant_id)
        self.assertEqual(delegation.delegator, restored.delegator)
        self.assertEqual(delegation.delegatee, restored.delegatee)
        self.assertEqual(delegation.scope.actions, restored.scope.actions)
        self.assertEqual(delegation.expiry, restored.expiry)
        self.assertEqual(
            tuple(c.predicate for c in delegation.caveats),
            tuple(c.predicate for c in restored.caveats),
        )

    # ---------- edge cases ----------

    def test_authorize_unknown_principal_denied(self):
        self.assertFalse(self.calc.authorize("nobody", Action(kind="any")))

    def test_empty_grants_denied(self):
        self.assertFalse(self.calc.authorize("agent-1", Action(kind="read")))

    def test_wildcard_scope_allows_actions(self):
        scope = Scope(actions=("*",))
        self.calc.issue_grant(issuer="admin", holder="agent-1", scope=scope)
        self.assertTrue(self.calc.authorize("agent-1", Action(kind="anything")))
        self.assertTrue(self.calc.authorize("agent-1", Action(kind="delete")))

    def test_prefix_wildcard(self):
        scope = Scope(actions=("filesystem:*",))
        self.calc.issue_grant(issuer="admin", holder="agent-1", scope=scope)
        self.assertTrue(
            self.calc.authorize("agent-1", Action(kind="filesystem:read"))
        )
        self.assertTrue(
            self.calc.authorize("agent-1", Action(kind="filesystem:delete"))
        )
        self.assertFalse(
            self.calc.authorize("agent-1", Action(kind="network:read"))
        )

    def test_expiry_at_future_still_allowed(self):
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime(
            "%Y-%m-%dT%H:%M:%S+00:00"
        )
        scope = Scope(actions=("read",))
        self.calc.issue_grant(issuer="admin", holder="agent-1", scope=scope, expiry=future)
        self.assertTrue(self.calc.authorize("agent-1", Action(kind="read")))

    def test_revocation_twice_ignores_second(self):
        grant = self.calc.issue_grant(
            issuer="admin", holder="agent-1", scope=Scope(actions=("read",))
        )
        rev1 = self.calc.revoke_grant(grant.grant_id, reason="first")
        # Second revocation is allowed (idempotent basically) - no error raised
        rev2 = self.calc.revoke_grant(grant.grant_id, reason="second")
        self.assertEqual(len(self.calc.list_revocations()), 2)
        self.assertFalse(self.calc.authorize("agent-1", Action(kind="read")))

    def test_revocation_of_nonexistent_grant_raises(self):
        with self.assertRaises(RevocationError):
            self.calc.revoke_grant("nonexistent")

    def test_delegation_scope_objects_narrowing(self):
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("read",), objects=("obj1", "obj2")),
            delegable=True,
        )
        self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("read",), objects=("obj1",)),
        )
        self.assertTrue(
            self.calc.authorize("bob", Action(kind="read", target="obj1"))
        )
        self.assertFalse(
            self.calc.authorize("bob", Action(kind="read", target="obj2"))
        )

    # ---------- prefix wildcard in delegation ----------

    def test_delegation_from_prefix_wildcard_grant(self):
        """Delegation from a prefix-wildcard grant should narrow correctly."""
        grant = self.calc.issue_grant(
            issuer="admin",
            holder="alice",
            scope=Scope(actions=("filesystem:*",)),
            delegable=True,
        )
        self.calc.delegate(
            base_grant_id=grant.grant_id,
            delegator="alice",
            delegatee="bob",
            scope=Scope(actions=("filesystem:read", "filesystem:write")),
        )
        self.assertTrue(self.calc.authorize("bob", Action(kind="filesystem:read")))
        self.assertTrue(self.calc.authorize("bob", Action(kind="filesystem:write")))
        self.assertFalse(self.calc.authorize("bob", Action(kind="filesystem:delete")))


if __name__ == "__main__":
    unittest.main()
