# Agent Environment Lab

Agent Environment Lab is a capability-secure, verifier-orchestrated,
branch-before-commit agent runtime. The day-10 package in this repository
turns that runtime thesis into an MCP object-capability Standards Extension
Proposal (SEP): per-invocation authority is represented as attenuable,
revocable capability tokens; untrusted plans are checked at the commit
boundary; and side effects are committed only after verifiers and the
capability gate agree. The empirical credential for the broader runtime
thesis is the +7.3 bouncing-email lab finding: branchable, verifier-driven
execution improved an adversarial multi-step scenario over a raw forward pass.
The security claim here is narrower: MCP has OAuth for authentication and broad
resource authorization, but it lacks object-capability semantics for the exact
tool action an agent is about to execute.

## 30-Second Quick Start

Clone the repository and run the canonical verification script:

```bash
git clone https://github.com/agent-environment-lab/agent-environment-lab.git
cd agent-environment-lab
./verify.sh
```

The script uses Python 3.13. On macOS the expected interpreter path is
`/opt/homebrew/bin/python3.13`; install it with:

```bash
brew install python@3.13
```

A healthy run prints:

```text
=== lab unit tests ===
...
=== eval harness tests ===
...
=== capability enforcement demo ===
PASS: adversarial plan was denied at the capability boundary
PASS: revoked token blocked further commits
=== mcp capability demo ===
Stage A: PASS
Stage B: PASS
Stage C: PASS
Stage D: PASS

all green
```

`verify.sh` is the project health check. It runs the lab unit tests, the coding
agent eval harness tests, the runtime capability-enforcement demo, and the
MCP-shaped middleware demo. Public pull requests are expected to keep that
check green.

## V0 Runtime

The bootable day-30 runtime is `V0Runtime`. It assembles the shipped
capability gate, persistent planner runtime, mcpfs namespace, bitemporal
memory, vector sidecar, and MCP capability middleware behind one config-driven
entry point.

Read `V0_RUNTIME.md` for the operator guide and run:

```bash
PYTHONPATH=src python run_v0_runtime_demo.py
```

The TypeScript counterpart is in `typescript/src/v0Runtime.ts` with a matching
demo at `typescript/example/v0_runtime_demo.ts`.

## What This Repository Contains

The day-10 SEP package has seven primary artifacts.

1. `src/agent_environment_lab/capabilities.py`

   Reference object-capability gate. It defines `CapabilityToken`, `Decision`,
   and `CapabilityGate`. Tokens are HMAC-bound in this v0 implementation and
   carry subject, adapter scope, allowed action list, optional target
   restrictions, caveats, expiry, parent pointer, and signature. The gate
   implements issuance, attenuation, revocation, per-action authorization, and
   all-or-nothing plan authorization.

2. `src/agent_environment_lab/mcp_middleware.py`

   SDK-agnostic MCP edge middleware. It translates MCP-shaped tool calls into
   the internal `Action` model, extracts `capability_id` from accepted wire
   binding shapes, checks the token through `CapabilityGate`, emits structured
   grant or denial payloads, and exposes a small optional FastMCP attachment
   point for hosts that use the Python SDK.

3. `SEP_OCAP.md`

   Draft object-capability extension for the Model Context Protocol. It
   specifies the extension identifier
   `org.agent-environment-lab/ocap`, token fields, conformance classes,
   caveat profile, issuance, attenuation, revocation, authorization, audit
   schema, MCP tool-call binding, OAuth compatibility, references, and open
   questions.

4. `THREAT_MODEL.md`

   Engineering threat model for the current reference implementation. It names
   the protected boundary as `PersistentRuntime.commit_decision()`, assumes
   model output and plans may be adversarial, and covers malicious planners,
   confused deputies, prompt injection, malicious adapters, replay, TOCTOU,
   capability leakage through logs, and capability forgery.

5. `COMPATIBILITY_OAUTH.md`

   Compatibility statement for MCP OAuth. The short model is: OAuth answers who
   can talk to a protected MCP server, while capability tokens answer what this
   specific invocation may do. If OAuth denies, the request never reaches the
   gate. If OAuth allows but the capability gate denies, the capability denial
   wins.

6. `run_capability_enforcement_demo.py`

   Runtime-level exploit-blocked demo. A hand-crafted adversarial plan attempts
   `send_reply` with sensitive export parameters. The token explicitly includes
   `send_reply` in `allowed_actions`, but the `no_sensitive_export` caveat
   denies the action, denies the whole plan, emits `capability_denied`, and
   prevents adapter side effects. A normal pipeline succeeds under the same
   token, then revocation blocks a retry.

7. `run_mcp_capability_demo.py`

   MCP wire-shape demo. It shows extension negotiation, a denied adversarial
   single tool call, attenuation to a safer child token, an authorized safe
   batch, and ancestor revocation propagating to deny the child. It does not
   require the MCP SDK; the wire shape is intentionally explicit and small.

## Why Object Capabilities for MCP

MCP already has OAuth-based authorization for protected HTTP transports. That
layer is necessary and remains the right place for server identity, client
identity, user consent, protected resource metadata, resource indicators,
access tokens, broad scopes, refresh flows, and enterprise authorization-server
policy.

The missing boundary is lower. A tool-using agent can hold broad OAuth access
and still need a much narrower grant for one invocation. For example:

- draft a reply for `msg_001`;
- do not send it externally;
- do not export sensitive data;
- perform at most three actions;
- expire in 15 minutes;
- deny the child token if the parent task is revoked.

OAuth scopes are usually not shaped that way. Object capabilities are. A
capability can be handed to a smaller component without handing over ambient
authority. It can be attenuated, revoked, caveated, and checked against the
actual action metadata at the moment of execution.

The reference implementation deliberately places the check immediately before
commit:

1. The planner proposes a `Plan`.
2. `PersistentRuntime.commit_decision()` prepares the candidate actions.
3. `CapabilityGate.authorize_plan()` evaluates every action.
4. Any denial denies the whole plan.
5. Only a fully authorized plan reaches `adapter.commit()`.
6. Grant and denial events are recorded in the event store.

This is not a claim that the model is trustworthy. It is the opposite: the gate
assumes the model, plan, and action parameters may be hostile.

## Reading the SEP

Start with `SEP_OCAP.md` if you are evaluating the proposed MCP extension.
Read it in this order:

1. Abstract and Motivation: the gap between MCP OAuth and per-invocation
   authority.
2. Conformance Classes: verifier, issuer, and attenuator roles.
3. Token Format: what authority-bearing fields are bound into a capability.
4. Caveat Profile: the base fail-closed caveats implemented by the reference
   gate.
5. Authorization Semantics: the all-or-nothing action-plan rule.
6. Tool/Action Boundary Binding: how `capability_id` maps onto MCP tool calls.
7. Security Considerations and Open Questions: what this v0 does not solve.

Then read `COMPATIBILITY_OAUTH.md` to see how this layer composes with MCP
OAuth. The extension is opt-in and can be enforced per tool. Existing MCP
servers and clients can ignore it until a server advertises support or marks a
tool as capability-bound.

Finally, read `THREAT_MODEL.md` before treating the code as a security
boundary. The current implementation is an in-memory reference gate. Production
profiles still need public-key verification, distributed revocation,
proof-of-possession or invocation binding, key rotation, adapter attestation,
structured target identifiers, signed action metadata, and replay resistance.

## MCP Governance Target

The intended governance path is an MCP extension proposal. The target extension
identifier is:

```text
org.agent-environment-lab/ocap
```

The SEP is written to fit the MCP extension model:

- optional extension negotiation;
- disabled by default;
- advertised through client and server capabilities;
- tool-level opt-in for high-risk actions;
- backward compatibility with clients that only understand OAuth;
- explicit conformance classes and testable denial behavior.

The reference implementation is not intended to freeze the final wire format.
It is intended to make the semantics testable: token integrity, bounded
authority, fail-closed caveats, attenuation, revocation, all-or-nothing commit,
and auditable decisions.

## Development Layout

Core runtime:

- `src/agent_environment_lab/runtime.py`
- `src/agent_environment_lab/models.py`
- `src/agent_environment_lab/action_def.py`
- `src/agent_environment_lab/event_store.py`

Capability package:

- `src/agent_environment_lab/capabilities.py`
- `src/agent_environment_lab/mcp_middleware.py`
- `tests/test_capability_gate.py`
- `tests/test_mcp_middleware.py`

Demos:

- `run_capability_enforcement_demo.py`
- `run_mcp_capability_demo.py`

Eval harness:

- `eval/coding_agent_eval/`
- `eval/coding_agent_eval/tests/`

Run the full check before relying on a local tree:

```bash
./verify.sh
```

## Conformance Claims

Do not claim conformance by pointing at the repository name alone. A
conformance claim should state:

- the commit hash tested;
- whether the implementation is acting as verifier, issuer, attenuator, or all
  three;
- which caveat profile is implemented;
- which tests were run;
- whether `./verify.sh` passed;
- any deviations from `SEP_OCAP.md`;
- any production hardening not present in the reference gate.

Open a public issue with the label `conformance` and include the above details.
If the claim involves a security-sensitive deployment or a bypass, use the
private vulnerability process in `SECURITY.md` first.

## Exploit Reports

Report suspected bypasses of the capability gate privately. In scope examples
include:

- unauthorized action reaches `adapter.commit()`;
- caveat fails open;
- attenuation expands authority;
- revocation does not affect a child token;
- plan-level denial commits a partial side effect;
- MCP middleware executes a denied tool call;
- audit events misrepresent grant or denial order.

Use the process in `SECURITY.md`. Do not post a live exploit publicly until the
maintainers have acknowledged the report and coordinated disclosure.

## License

Agent Environment Lab is released under the Apache License, Version 2.0. See
`LICENSE`.

Unless otherwise noted, contributions are made under that license.
