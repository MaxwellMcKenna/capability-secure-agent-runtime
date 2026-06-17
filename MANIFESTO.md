# Capability semantics for MCP - what's missing, and what the demo shows

MCP has made tool access legible. It gives clients and servers a common way to
expose tools, resources, prompts, and authorization flows. Its OAuth work is
the right foundation for identity, transport authorization, protected resource
metadata, scope challenges, and enterprise policy. But OAuth is not the same
thing as capability semantics. OAuth can say that an agent may talk to a Gmail
or calendar MCP server under a broad scope. It does not, by itself, say that
this invocation may draft one reply for `msg_001`, may not send it, may not
export sensitive data, expires in 15 minutes, and loses authority if the parent
task is revoked.

That missing layer matters because agent failures happen at the tool boundary.
The damaging case is not only that a model produces bad text. It is that a
model processes untrusted text, treats it as instruction, and invokes a real
tool with inherited authority. The runtime then turns confused reasoning into
external side effects.

The security posture should therefore assume that the model and planner can be
wrong, compromised, or prompt-injected. The executor should not ask whether the
plan sounds plausible. It should ask whether the plan presents authority for
the exact action, target, metadata, and caveats being committed.

This is an old idea applied to a new boundary. Mark Miller's 2006 thesis,
"Robust Composition: Towards a Unified Approach to Access Control and
Concurrency Control", gives the object-capability design root: authority should
be carried by unforgeable references that can be passed, narrowed, and withheld
rather than by ambient permission. Macaroons, introduced by Birgisson et al. in
2014, showed how bearer credentials can be attenuated through contextual
caveats. CaMeL, "Defeating Prompt Injections by Design" (arXiv 2503.18813),
applies a closely related lesson to LLM agents: separate trusted control flow
from untrusted data flow and use capabilities to prevent unauthorized tool
effects.

The proposed MCP object-capability SEP takes that line seriously. It does not
replace OAuth. OAuth remains the answer to "who can talk to this protected MCP
server?" The capability layer answers "what can this specific tool invocation
or action plan do right now?"

The reference implementation is deliberately small. `capabilities.py` defines
an HMAC-bound `CapabilityToken`, a `Decision`, and a `CapabilityGate`. Tokens
carry subject, adapter scope, allowed action list, target restrictions,
caveats, expiry, parent pointer, and signature. The gate issues, attenuates,
revokes, and authorizes tokens. `runtime.py` wires the gate into
`PersistentRuntime.commit_decision()`, so untrusted plans reach
`adapter.commit()` only after the full action plan passes authorization.
`mcp_middleware.py` shows the protocol edge: MCP-shaped tool calls are
translated into the internal action model, checked against the gate, and
returned as structured grants or denials before a host executes the tool.

The exploit-blocked demo is intentionally simple. A malicious plan attempts to
triage a message and then call `send_reply` with parameters indicating a
sensitive export. The token explicitly includes `send_reply` in its
`allowed_actions`, but it also carries the `no_sensitive_export` caveat; the
gate denies the send, denies the whole plan, emits `capability_denied`, and no
adapter side effect occurs. A normal pipeline then succeeds under the same
token, and revoking the token blocks later attempts, including attempts made
through an attenuated child in the MCP-shaped demo.

This is not merely an allowlist. Allowing an action kind is necessary but not
sufficient. The authorization decision also depends on target, adapter,
metadata tags, caveats, expiry, revocation state, and parent chain. That is the
difference between broad permission and per-invocation authority.

The cost is small enough to be boring in the common path. On this Apple Silicon
machine, the TypeScript reference verifies HS256 signatures at 3.67 us median,
EdDSA signatures at 48.54 us median, and authorizes a 50-action all-allowed
plan at 185.46 us median. The Python reference authorizes a one-action
all-allowed plan at 11.08 us median. Those are not universal constants, but
they are concrete evidence that checking authority at every tool boundary is
not where a production agent workload should run out of budget.

The SEP proposes a base extension profile for MCP:

- optional extension negotiation under `org.agent-environment-lab/ocap`;
- verifier, issuer, and attenuator conformance classes;
- a capability token carrying bounded action authority;
- fail-closed caveats such as `no_irreversible`, `no_sensitive_export`,
  `no_external_communication`, `deny_action:X`, `deny_tag:X`,
  `require_param:K=V`, and `max_actions:N`;
- all-or-nothing plan authorization;
- direct and ancestor revocation;
- auditable `capability_granted` and `capability_denied` events;
- a proposed `capability_id` binding for MCP tool invocations;
- explicit compatibility with MCP OAuth.

The reference gate is not a production authorization service. It is local,
in-memory, and HMAC-based. A production MCP profile still needs public-key
verification, issuer and audience binding, key rotation, distributed
revocation, proof-of-possession or invocation binding, replay resistance,
signed action metadata, adapter identity, and structured target identifiers.
Those gaps are named because the goal is not to oversell the demo. The goal is
to make the missing primitive concrete enough for standards discussion and
conformance tests.

The broader Agent Environment Lab thesis is that capability-bounded,
branchable, verifier-driven environments can outperform single-forward-pass
agents in adversarial multi-step tasks. The lab's +7.3 bouncing-email finding
is evidence for that broader runtime direction: branch-before-commit plus
explicit verifiers improved the measured scenario. That result is useful
credentialing, but it is not the lead security argument for this SEP. The
security argument stands on the boundary: an untrusted plan should not be able
to mint or amplify authority merely because the model produced it.

The next step is review. Read `SEP_OCAP.md` for the proposed normative
semantics, `THREAT_MODEL.md` for the current assumptions and residual risks,
and `COMPATIBILITY_OAUTH.md` for the two-layer authorization model. Run
`./verify.sh` and inspect the two demos. If you find a bypass, report it
privately through `SECURITY.md`. If you have an implementation, file a
conformance issue that states the commit tested, the conformance class claimed,
the caveat profile implemented, and the deviations from the SEP.

MCP does not need a parallel identity system. It needs a precise invocation
authority layer beneath identity. That is what object capabilities are for.
