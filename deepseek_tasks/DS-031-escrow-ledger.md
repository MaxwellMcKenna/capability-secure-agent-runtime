id: DS-031
title: Fake escrow ledger

Implement fake-credit escrow for agent contracts and market bids.

Modify ONLY:
- src/agent_environment_lab/ai_native/escrow.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_escrow.py

Use stdlib only.

Requirements:
- Dataclasses: Account, EscrowHold, LedgerEntry.
- SQLite-backed EscrowLedger.
- create_account(agent_id, balance), balance(agent_id), hold(buyer, seller, amount, ref), release(hold_id), refund(hold_id).
- Prevent overdraft and double release/refund.
- Tests: hold/release/refund/overdraft/persistence.

Output full file blocks only, then === DONE ===
