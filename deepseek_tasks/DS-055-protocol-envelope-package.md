id: DS-055
title: Protocol envelope package

Implement shared signed protocol envelopes for AI-native protocols.

Modify ONLY:
- src/agent_environment_lab/ai_native/protocol_envelope.py
- tests/test_ai_native_protocol_envelope.py

Use stdlib only.

Requirements:
- Provide ProtocolEnvelope dataclass with:
  envelope_id, protocol, message_type, sender_ref, recipient_ref, body,
  object_refs, nonce, created_at, signature.
- Provide:
  - create_envelope(...)
  - sign_envelope(envelope: ProtocolEnvelope, secret: bytes) -> ProtocolEnvelope
  - verify_envelope(envelope: ProtocolEnvelope, secret: bytes) -> bool
  - envelope_to_dict(envelope: ProtocolEnvelope) -> dict
  - envelope_from_dict(data: dict) -> ProtocolEnvelope
- Signing must use deterministic canonical JSON and HMAC-SHA256.
- Signature verification must fail if any signed field changes.
- Validate sender_ref, recipient_ref, and object_refs using object_ref.py.
- Support these protocol names: intent, capsule, capability, agent_port,
  contract, proof, mesh, instrument, memory, economy, human_control,
  oldworld_adapter.
- Tests must cover round-trip, signing, tamper detection, bad refs, and unknown
  protocols.

Output full file blocks only, then === DONE ===
