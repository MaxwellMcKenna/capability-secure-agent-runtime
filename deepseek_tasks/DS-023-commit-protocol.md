id: DS-023
title: Branch commit protocol

Implement commit proposals and verifier-gated commits around ShadowWorld.

Modify ONLY:
- src/agent_environment_lab/ai_native/commit_protocol.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_commit_protocol.py

Use stdlib only and existing ShadowWorld/VerifierMesh/ConstraintField if available.

Requirements:
- Dataclasses: CommitProposal, CommitDecision, CommitRecord.
- SQLite-backed CommitProtocol.
- propose(intent_id, branch_id, destination, summary, required_verifiers, metadata=None).
- evaluate(proposal_id) runs/reads verifier outcomes and constraints if configured.
- commit(proposal_id) only if allowed and latest branch verification passed.
- reject(proposal_id, reason).
- list/get/events persistence.
- Tests: cannot commit without verifier pass, successful commit copies files, rejection path, persistence.

Output full file blocks only, then === DONE ===
