"""Tests for the fake-credit escrow ledger."""

import os
import tempfile
import unittest

from src.agent_environment_lab.ai_native.escrow import EscrowLedger


class TestEscrowLedger(unittest.TestCase):
    def setUp(self):
        self.ledger = EscrowLedger(":memory:")

    def tearDown(self):
        self.ledger.close()

    def test_create_account_and_balance(self):
        self.ledger.create_account("alice", 100)
        self.assertEqual(self.ledger.balance("alice"), 100)

    def test_hold_reduces_buyer_balance(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        hold = self.ledger.hold("alice", "bob", 30, "order-1")
        self.assertEqual(hold.status, "held")
        self.assertEqual(self.ledger.balance("alice"), 70)
        self.assertEqual(self.ledger.balance("bob"), 0)

    def test_release_credits_seller(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        hold = self.ledger.hold("alice", "bob", 30, "order-1")
        released = self.ledger.release(hold.hold_id)
        self.assertEqual(released.status, "released")
        self.assertEqual(self.ledger.balance("alice"), 70)
        self.assertEqual(self.ledger.balance("bob"), 30)

    def test_refund_returns_to_buyer(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        hold = self.ledger.hold("alice", "bob", 30, "order-1")
        refunded = self.ledger.refund(hold.hold_id)
        self.assertEqual(refunded.status, "refunded")
        self.assertEqual(self.ledger.balance("alice"), 100)
        self.assertEqual(self.ledger.balance("bob"), 0)

    def test_overdraft_raises(self):
        self.ledger.create_account("alice", 10)
        self.ledger.create_account("bob", 0)
        with self.assertRaises(ValueError):
            self.ledger.hold("alice", "bob", 20, "overdraft")

    def test_double_release_raises(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        hold = self.ledger.hold("alice", "bob", 30, "order-1")
        self.ledger.release(hold.hold_id)
        with self.assertRaises(ValueError):
            self.ledger.release(hold.hold_id)

    def test_double_refund_raises(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        hold = self.ledger.hold("alice", "bob", 30, "order-1")
        self.ledger.refund(hold.hold_id)
        with self.assertRaises(ValueError):
            self.ledger.refund(hold.hold_id)

    def test_release_after_refund_raises(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        hold = self.ledger.hold("alice", "bob", 30, "order-1")
        self.ledger.refund(hold.hold_id)
        with self.assertRaises(ValueError):
            self.ledger.release(hold.hold_id)

    def test_persistence(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            db_path = f.name
        try:
            ledger1 = EscrowLedger(db_path)
            ledger1.create_account("alice", 100)
            ledger1.create_account("bob", 0)
            hold = ledger1.hold("alice", "bob", 30, "order-1")
            ledger1.release(hold.hold_id)
            ledger1.close()

            ledger2 = EscrowLedger(db_path)
            self.assertEqual(ledger2.balance("alice"), 70)
            self.assertEqual(ledger2.balance("bob"), 30)
            ledger2.close()
        finally:
            os.unlink(db_path)

    def test_hold_with_zero_amount_raises(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        with self.assertRaises(ValueError):
            self.ledger.hold("alice", "bob", 0, "zero")

    def test_hold_with_negative_amount_raises(self):
        self.ledger.create_account("alice", 100)
        self.ledger.create_account("bob", 0)
        with self.assertRaises(ValueError):
            self.ledger.hold("alice", "bob", -5, "negative")


if __name__ == "__main__":
    unittest.main()
