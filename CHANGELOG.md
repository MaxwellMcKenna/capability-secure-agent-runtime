# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog, and this project uses semantic
versioning while the public API is still pre-1.0.

## [Unreleased]

No unreleased changes yet.

## [0.1.0] - 2026-04-27

### Added

- Day-10 SEP Package: first public object-capability package for the Model
  Context Protocol action boundary.
- `src/agent_environment_lab/capabilities.py`: HMAC-bound `CapabilityToken`,
  `Decision`, and `CapabilityGate` with issuance, attenuation, revocation,
  caveats, and all-or-nothing plan authorization.
- `src/agent_environment_lab/mcp_middleware.py`: MCP-shaped middleware that
  extracts `capability_id`, authorizes tool calls before execution, emits grant
  or denial payloads, and exposes an optional FastMCP bridge.
- `SEP_OCAP.md`: draft Standards Extension Proposal for
  `org.agent-environment-lab/ocap`, including token format, caveat profile,
  conformance classes, audit schema, and MCP tool-call binding.
- `THREAT_MODEL.md`: engineering threat model for the reference gate and
  runtime commit boundary, including malicious planners, confused deputies,
  prompt injection, malicious adapters, replay, TOCTOU, leakage, and forgery.
- `COMPATIBILITY_OAUTH.md`: compatibility statement explaining how MCP OAuth
  remains the transport/resource authorization layer while capabilities enforce
  per-invocation authority.
- `run_capability_enforcement_demo.py`: runtime demo where an adversarial
  sensitive-export `send_reply` is denied, a normal pipeline succeeds, and
  revocation blocks later commits.
- `run_mcp_capability_demo.py`: MCP wire-shape demo covering extension
  negotiation, denied tool call, attenuation, safe batch authorization, and
  ancestor revocation.
- `tests/test_capability_gate.py`: conformance-oriented tests for token
  integrity, target scoping, caveats, expiry, revocation, attenuation,
  plan-level denial, and audit event ordering.
- `tests/test_mcp_middleware.py`: tests for capability extraction, middleware
  authorization, batch all-or-nothing behavior, audit emission, and FastMCP
  attachment behavior.
- `eval/coding_agent_eval/`: small coding-agent eval harness and tests used by
  the repository verification script.
- `verify.sh`: canonical project health check running lab tests, eval harness
  tests, the capability enforcement demo, and the MCP capability demo.

### Security

- Capability checks run before `adapter.commit()` in the reference runtime.
- Unknown and malformed caveats fail closed.
- Target-scoped tokens deny targetless actions by default.
- Direct revocation and ancestor revocation both deny authorization.
- Denied plans do not emit `plan_committed`.

[Unreleased]: https://github.com/agent-environment-lab/agent-environment-lab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/agent-environment-lab/agent-environment-lab/releases/tag/v0.1.0
