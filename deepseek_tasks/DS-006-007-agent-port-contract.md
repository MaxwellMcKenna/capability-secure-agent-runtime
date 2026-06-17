id: DS-006-007
title: Agent Port v0 and Contract Runtime v0

Implement the next AI-native primitives. This task should be substantial but
bounded.

Modify ONLY these files:

- src/agent_environment_lab/ai_native/agent_port.py
- src/agent_environment_lab/ai_native/contract.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_agent_port.py
- tests/test_ai_native_contract.py

Do not modify any other file.
Do not add dependencies.
Use only Python stdlib and existing agent_environment_lab modules.

Concept:

- Agent Port is the machine-to-machine interface. It lets agents exchange
  signed messages, contract proposals, proof submissions, and state capsules
  without browser/email/SaaS.
- Contract Runtime makes work between agents a first-class state machine.

Agent Port requirements:

- Classes:
  - SignedEnvelope
  - AgentPortMessage
  - AgentPort
  - InProcessAgentTransport
- SignedEnvelope fields should include envelope_id, sender_id, recipient_id,
  message_type, payload, ts, signature.
- Use deterministic canonical JSON for signing.
- V0 may use HMAC-SHA256 shared secrets per agent to avoid heavy key plumbing.
  The API should still make identity explicit.
- AgentPort should support:
  - register_agent(agent_id: str, secret: bytes)
  - send(sender_id: str, recipient_id: str, message_type: str, payload: dict) -> SignedEnvelope
  - receive(agent_id: str) -> list[SignedEnvelope]
  - verify(envelope: SignedEnvelope) -> bool
  - reject invalid signatures on receive_verified(agent_id: str)
- InProcessAgentTransport should be an in-memory mailbox.
- Message helpers:
  - contract.proposed
  - contract.accepted
  - proof.submitted
  - capsule.transferred

Contract Runtime requirements:

- Classes:
  - Contract
  - ContractProof
  - ContractEvent
  - ContractStore
- SQLite-backed store.
- States:
  - draft
  - offered
  - accepted
  - running
  - proof_submitted
  - verified
  - settled
  - rejected
  - failed
  - revoked
  - disputed
- Contract fields:
  - contract_id
  - requester_id
  - provider_id
  - task
  - price
  - currency
  - authority_grant_id
  - verifier
  - deadline
  - state
  - created_at
  - updated_at
  - metadata
- ContractStore methods:
  - create_draft(...)
  - offer(contract_id)
  - accept(contract_id)
  - start(contract_id)
  - submit_proof(contract_id, proof: dict, passed: bool | None = None)
  - mark_verified(contract_id)
  - settle(contract_id)
  - reject(contract_id, reason=None)
  - fail(contract_id, reason=None)
  - revoke(contract_id, reason=None)
  - dispute(contract_id, reason=None)
  - get/require/list/events
- Enforce legal transitions. Invalid transition raises ValueError.
- Append events for every transition and proof submission.
- No real money. Price/currency are metadata for fake settlement.

Tests:

- AgentPort signs/verifies messages.
- Tampered message fails verification.
- receive_verified only returns valid envelopes.
- Contract lifecycle success path:
  draft -> offered -> accepted -> running -> proof_submitted -> verified -> settled.
- Invalid transition raises.
- Reject/revoke/fail/dispute paths are persisted as events.
- Persistence across restart for contracts/events.

Output format:

Reply ONLY with full file blocks in the exact format required by the runner:

=== FILE: relative/path.ext ===
<full file contents>
=== END FILE ===

After the final file block, append exactly:
=== DONE ===
