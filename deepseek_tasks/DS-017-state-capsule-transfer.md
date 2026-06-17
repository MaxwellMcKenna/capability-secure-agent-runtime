id: DS-017
title: State capsule transfer protocol over Agent Port

Implement a first-class capsule transfer helper on top of AgentPort/HTTP.

Modify ONLY:
- src/agent_environment_lab/ai_native/capsule_transfer.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_capsule_transfer.py

Use stdlib only.

Requirements:
- Classes:
  - CapsuleTransferRequest
  - CapsuleTransferResult
  - CapsuleTransferService
- Service uses:
  - StateCapsuleStore
  - AgentPort or AgentPortHTTPClient-compatible object
- Methods:
  - export_for_transfer(capsule_id, sender_id, recipient_id, transfer_id=None) -> CapsuleTransferRequest
  - send_capsule(capsule_id, sender_id, recipient_id) -> CapsuleTransferResult
  - receive_capsule(raw_payload, overwrite=False) -> StateCapsule
- Payload message_type must be "capsule.transferred".
- Include capsule export dict, transfer_id, sender_id, recipient_id, created_at.
- Receiving should import into StateCapsuleStore using existing import_capsule().
- Tests:
  - export includes capsule and transfer metadata
  - send through in-process AgentPort, receive verified payload, import into recipient store
  - duplicate import without overwrite raises/returns failure
  - overwrite works

Output full file blocks only.
=== DONE ===
