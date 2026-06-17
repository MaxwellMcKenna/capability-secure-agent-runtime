id: DS-024
title: Authority audit and secret scanner

Implement a lightweight authority auditor for the AI-native userland.

Modify ONLY:
- src/agent_environment_lab/ai_native/authority_audit.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_authority_audit.py

Use stdlib only.

Requirements:
- Dataclasses: AuditFinding, AuthorityAuditReport.
- Scan CapabilityWallet grants: expired active grants, broad wildcard grants, high-risk actions, revoked grants still referenced.
- Scan files/text for secret-like patterns without printing secret values: sk-*, API_KEY=, token=, PRIVATE KEY.
- Redact values in findings.
- severity: info/warn/high/critical.
- Tests use temp files and wallet grants; assert no secret values leak.

Output full file blocks only, then === DONE ===
