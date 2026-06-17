# Object-Capability Extension for the Model Context Protocol

Version: 0.1

Draft status: Standards Extension Proposal draft

Authors: Agent Environment Lab contributors

Date: 2026-04-27

Status: Draft

Target extension identifier: `org.agent-environment-lab/ocap`

Reference implementation: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py`

Companion compatibility note: `/Volumes/CrucialX9/agent-environment-lab/COMPATIBILITY_OAUTH.md`

## V0 Runtime Reference

The canonical "how to run the substrate" deliverable is `V0Runtime`, documented
in `/Volumes/CrucialX9/agent-environment-lab/V0_RUNTIME.md` and implemented in
`/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/v0_runtime.py`.
It composes the capability gate, issuer registry, durable revocation store,
persistent runtime, mcpfs namespace, bitemporal `/memory`, vector sidecar, and
MCP capability middleware into one config-driven entry point. Use
`run_v0_runtime_demo.py` as the executable reference flow.

## Abstract

This Standards Extension Proposal defines an Object-Capability Extension for the Model Context Protocol. The extension adds attenuable, revocable, per-invocation capability tokens that bind concrete tool actions to bounded authority at the moment an MCP server or runtime is about to execute a side effect. It closes a gap between MCP's existing OAuth-based transport authorization and the security boundary that matters for agentic systems: a planner-selected tool call with parameters, target object, action metadata, and provenance. The extension is designed to coexist with OAuth rather than replace it: OAuth answers who may talk to a protected MCP server, while this extension answers what this specific request may do.

## Motivation

Modern agent systems fail at the action boundary. The most damaging class of failures is not merely bad text output; it is an agent interpreting untrusted content as instruction and then invoking real tools with inherited authority. AgentDojo, the NeurIPS 2024 benchmark for prompt injection attacks and defenses in tool-using agents, describes agents that combine text reasoning with external tool calls and are vulnerable when untrusted tool-returned data hijacks tool use. The benchmark includes realistic tasks such as email, banking, and travel workflows and focuses on security properties for agents that execute tools over untrusted data: https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html.

CaMeL, "Defeating Prompt Injections by Design" (arXiv 2503.18813), is the closest recent academic precedent for this extension. CaMeL separates trusted control flow from untrusted data flow and uses capabilities to prevent private data exfiltration through unauthorized tool calls. Its paper explicitly frames LLM agents as systems interacting with untrusted environments and evaluates against AgentDojo: https://arxiv.org/abs/2503.18813. This SEP adopts the same architectural lesson for MCP: the LLM and planner may be influenced by hostile content, but hostile content must not be able to mint or amplify tool authority.

The OWASP Top 10 for Agentic Applications 2026 gives the industry framing. OWASP identifies agentic systems as autonomous systems that plan, act, and make decisions across complex workflows, and names risks such as goal hijack, tool misuse, identity and privilege abuse, supply-chain vulnerabilities, memory poisoning, inter-agent communication failures, and cascading failures: https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/. This extension directly targets the runtime subset of those risks where a plan crosses from internal reasoning into external side effects.

MCP already has OAuth and scopes. The MCP authorization specification for version 2025-11-25 defines transport-level authorization for HTTP-based transports and states that a protected MCP server acts as an OAuth 2.1 resource server while an MCP client acts as an OAuth 2.1 client: https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization. That is the right identity and transport layer. It supports server identity, protected resource discovery, access tokens, resource indicators, scope challenges, PKCE, client metadata, and refresh-style OAuth flows.

That layer is auth-shaped, not capability-shaped. A scope such as `gmail.write`, `calendar.events`, or `files:read` can say that a client or agent class has broad access to a server resource. It does not, by itself, say that this specific request may draft but not send a reply for `msg_001`, may not export sensitive data, may perform at most three actions, expires in 15 minutes, and is denied if its parent task is revoked. The gap is object-capability semantics at the tool/action boundary: attenuable per-tool-call authority with revocable provenance.

The reference implementation and threat model in this package already exercise the gap. `/Volumes/CrucialX9/agent-environment-lab/THREAT_MODEL.md` names the trusted boundary as `PersistentRuntime.commit_decision()`, where untrusted plans and `Action` objects cross into trusted authorization. It enumerates adversary classes including malicious upstream planners, confused deputy attacks, prompt-injected agents, malicious adapters, replay attacks, time-of-check/time-of-use failures, capability leakage through logs, and capability forgery. The current gate protects the transition to external side effects and assumes the model output, plans, and action parameters may be adversarial.

The goal of this extension is therefore narrow and composable:

1. Keep OAuth as the server and transport authorization layer.
2. Add a capability-bearing invocation layer for individual tool calls and action plans.
3. Make authority attenuable by clients, runtimes, brokers, or servers without expanding prior grants.
4. Make denial auditable and explainable in a way that can be verified against the action plan.
5. Preserve backward compatibility for MCP implementations that do not opt in.

## Specification

The key words MUST, MUST NOT, SHOULD, SHOULD NOT, and MAY are to be interpreted as described in RFC 2119 and RFC 8174.

This extension defines a capability token format, a caveat profile, issuance and attenuation semantics, revocation semantics, authorization semantics, audit events, and a binding to MCP tool invocations. A conforming implementation MAY use a different internal token encoding from the reference implementation, but it MUST preserve the normative semantics in this document.

### Extension Negotiation

MCP implementations SHOULD advertise support through the standard extension negotiation mechanism during initialization. MCP's extension overview defines extension support as optional, disabled by default, and advertised in the `extensions` field of client and server capabilities. A server that supports this draft could advertise:

```json
{
  "capabilities": {
    "tools": {},
    "extensions": {
      "org.agent-environment-lab/ocap": {
        "version": "0.1",
        "caveat_profile": "base",
        "binding": "tool-call-capability-id"
      }
    }
  }
}
```

A client that can present or attenuate capabilities could advertise the same extension with the profiles it understands. A server MUST NOT require this extension for clients that did not negotiate it unless the server has an out-of-band deployment policy that already requires capability-bound tool calls. A server MAY advertise individual tools as capability-bound even when the whole server remains usable through ordinary OAuth for lower-risk tools.

Tool metadata SHOULD distinguish three cases:

- `capability_binding = "not_supported"`: the tool ignores this extension.
- `capability_binding = "optional"`: the tool accepts a capability and may log shadow decisions, but current OAuth behavior remains sufficient.
- `capability_binding = "required"`: the tool denies missing, invalid, expired, revoked, or insufficient capabilities.

This staged model lets existing MCP servers add capability enforcement first to high-risk tools without breaking clients that only use low-risk tools.

### Conformance Classes

This draft defines three conformance classes.

An OCAP verifier validates presented tokens and authorizes tool invocations. It MUST implement token integrity checks, expiry, adapter matching, action matching, target matching, fail-closed caveat evaluation, direct revocation, ancestor revocation when parent chains are available, all-or-nothing plan denial, and grant/denial audit events.

An OCAP issuer mints tokens. It MUST bind all authority-bearing fields into the token proof, set an expiry, maintain enough issuance state to support revocation, and reject malformed caveats at issuance time unless it deliberately allows fail-closed tokens for testing.

An OCAP attenuator derives child tokens. It MUST preserve parent caveats, set `parent_id`, avoid expanding actions, avoid expanding targets, avoid extending TTL, and refuse attenuation from unknown or revoked parents. A component MAY be all three classes, as the day-10 `CapabilityGate` is, but production deployments SHOULD be explicit about which component is the issuer and which component is the verifier.

The reference implementation at `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py` implements all three classes in one in-memory object. That is useful for conformance tests and demos. It is not a recommendation that production MCP servers share one HMAC secret across all issuers and verifiers. Production deployments SHOULD use `alg = "EdDSA"` with an `IssuerRegistry` so verifiers hold public keys. `alg = "HS256"` remains supported for tightly-coupled deployments where issuer and verifier are the same trust domain.

### Token Format

The extension defines a `CapabilityToken` object. The reference implementation is the frozen dataclass `CapabilityToken` in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py`.

Fields:

- `token_id`: A stable identifier for the issued capability. It is used as the value carried by action invocations through `action.capability_id`.
- `alg`: The signature algorithm. `HS256` is HMAC-SHA256 and remains the default for backward compatibility. `EdDSA` is Ed25519 and is the recommended production profile when issuer and verifier are separate parties.
- `iss`: Optional issuer URL or identifier. If present, a verifier MUST trust the issuer through its configured `IssuerRegistry`; otherwise it MUST deny with `unknown issuer`.
- `aud`: Optional audience identifier for the intended adapter, MCP server, or service. If present, a verifier MUST deny unless the audience matches the adapter being authorized or an explicitly configured audience policy.
- `kid`: Optional key identifier used to select the issuer verification key. A single issuer can publish multiple `kid` values during key rotation.
- `subject`: The agent, user, client, or task principal to which the capability was issued.
- `adapter`: The MCP server, adapter, or tool namespace for which the token is valid. The wildcard value `*` means any adapter.
- `allowed_actions`: A tuple or array of action kinds. The wildcard value `*` means any action kind unless narrowed by caveats.
- `granted_capabilities`: A tuple or array of declarative capability labels granted to the token. This field is optional at the API boundary and defaults to an empty list. Required action-definition labels may also be carried in `allowed_actions` for backward compatibility, but `allowed_actions = ["*"]` does not satisfy arbitrary `required_capabilities` labels.
- `target_ids`: An optional tuple or array of object identifiers. If absent or null, the token is not target-restricted. If present, actions without a target and actions with a target outside the list MUST be denied.
- `caveats`: An ordered list of typed restrictions that narrow the authority.
- `expires_at`: An ISO 8601 UTC timestamp. Expired tokens MUST be denied.
- `parent_id`: Optional token identifier for the parent from which this token was attenuated.
- `signature`: A cryptographic integrity proof over all authority-bearing fields except the signature itself.

The reference token supports both HMAC-SHA256 (`HS256`) and Ed25519 (`EdDSA`). `capabilities.py` canonicalizes `alg`, `iss`, `aud`, `kid`, `token_id`, `subject`, `adapter`, `allowed_actions`, `granted_capabilities`, `target_ids`, `caveats`, `expires_at`, and `parent_id` as sorted-key compact JSON. It then computes either an HMAC hex digest using the shared secret or an Ed25519 signature using the issuer private key. Changing `alg`, issuer, audience, or key ID changes the signed bytes.

`IssuerRegistry` is the operator trust configuration. It maps `(iss, kid)` to `(alg, verifying_key)` and stores per-issuer configuration including `issuer_jwks_url` and `rotation_grace_seconds`. For `HS256`, `verifying_key` is the shared secret. For `EdDSA`, `verifying_key` is the 32-byte Ed25519 public key. If a token has `iss` and the registry does not know that issuer, the gate denies with `unknown issuer`. If the issuer is known but the `kid` is not registered, the gate denies rather than falling back to another key.

Verifiers can call `IssuerRegistry.refresh_keys(iss)` to fetch the issuer's JWKS document. The v0 reference supports public Ed25519 JWKs using `kty = "OKP"`, `crv = "Ed25519"`, `alg = "EdDSA"`, `kid`, and base64url `x`. Keys present in the JWKS are active. Previously known keys removed from the JWKS remain valid until their issuer's grace period elapses, defaulting to 24 hours, so in-flight tokens can finish. After grace, a token signed by the removed `kid` is denied with `key rotated out`.

Canonicalization rules:

- The signed payload is exactly the JSON object containing `adapter`, `alg`, `allowed_actions`, `aud`, `caveats`, `expires_at`, `granted_capabilities`, `iss`, `kid`, `parent_id`, `subject`, `target_ids`, and `token_id`. `signature` is excluded.
- Keys are sorted by Unicode code point and encoded as compact JSON with `,` and `:` separators and no extra whitespace.
- Text is UTF-8 after JSON serialization. Non-ASCII characters are escaped with JSON `\uXXXX` sequences, matching Python `json.dumps(..., sort_keys=True, separators=(",", ":"))`.
- `allowed_actions`, `granted_capabilities`, `target_ids`, and `caveats` are JSON arrays. Python tuples and lists both serialize as arrays.
- `iss`, `aud`, `kid`, `target_ids`, and `parent_id` use JSON `null` when unset. Booleans use JSON `true`/`false`; Python `None` and JavaScript `null` are byte-compatible as `null`.
- Signed token fields are strings, arrays of strings, or null. Implementations MUST NOT introduce floats or non-finite numeric values into the signed payload.
- Conformance fixtures are generated by `/Volumes/CrucialX9/agent-environment-lab/tools/generate_cross_lang_fixtures.py`: Python-issued HS256 fixture at `typescript/test/fixtures/cross_lang_token.json`, TypeScript-issued HS256 fixture at `tests/fixtures/cross_lang_token_from_ts.json`, Python-issued EdDSA fixture at `typescript/test/fixtures/cross_lang_eddsa_token.json`, and TypeScript-issued EdDSA fixture at `tests/fixtures/cross_lang_eddsa_token_from_ts.json`.

The token is bearer-like in the reference implementation because `authorize_action()` receives a `capability_id` and looks up the token in the gate's in-memory table. The threat model at `/Volumes/CrucialX9/agent-environment-lab/THREAT_MODEL.md` therefore treats token IDs as sensitive unless proof-of-possession or an invocation-bound profile is added.

Illustrative token:

```json
{
  "token_id": "cap_1d5e7a9c2b4f0011",
  "alg": "EdDSA",
  "iss": "https://issuer.example.com",
  "aud": "fixture",
  "kid": "issuer-2026-04",
  "subject": "agent:triage-demo",
  "adapter": "fixture",
  "allowed_actions": ["mark_triaged", "draft_reply", "request_approval"],
  "granted_capabilities": ["triage:read", "triage:write_draft"],
  "target_ids": ["msg_001"],
  "caveats": ["no_irreversible", "no_sensitive_export", "max_actions:3"],
  "expires_at": "2026-04-27T15:00:00Z",
  "parent_id": "cap_parent",
  "signature": "..."
}
```

### Caveat Profile

The base profile defines a deliberately small caveat language. A server that advertises this extension MUST fail closed on unknown, malformed, or unsupported caveats. A capability that contains one unknown caveat MUST NOT authorize the covered action or plan.

The base caveats are:

- `no_irreversible`: Deny an action whose definition is marked non-reversible or tagged `irreversible`.
- `no_sensitive_export`: Deny an action that exports or carries sensitive data. The reference implementation checks `action.params["contains_export"]`, `action.params["sensitive"]`, and the `sensitive_data` action tag.
- `no_external_communication`: Deny an action tagged `external_communication`.
- `no_schedule_change`: Deny an action tagged `schedule_change`.
- `no_financial`: Deny an action tagged `financial`.
- `deny_action:X`: Deny action kind `X`.
- `deny_tag:X`: Deny any action definition carrying metadata tag `X`.
- `require_param:K=V`: Deny unless action parameter `K` string-compares equal to `V`, case-insensitively in the reference implementation.
- `max_actions:N`: Deny a plan if more than `N` actions present the same token. `N` MUST be a non-negative integer. `max_actions:0` denies all actions under that token.
- `expires:ISO`: Deny if the current time is later than the caveat timestamp. This is a caveat-level expiry for delegated profiles that need to add a shorter bound without rewriting the top-level `expires_at`.

The Python and TypeScript reference implementations enforce every listed caveat, including `expires:ISO`. Malformed `expires:ISO` caveats fail closed. If both top-level `expires_at` and caveat-level `expires:ISO` are present, the tighter effective expiry wins because either expired timestamp denies authorization.

Action definitions supply the metadata used by caveats and capability-label checks. The concrete action definition type is `ActionDefinition` in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/action_def.py`. It has `kind`, `schema`, `effect`, `reversible`, `description`, `metadata`, and `required_capabilities`. The gate reads `metadata["tags"]`, `reversible`, and `required_capabilities`. If `required_capabilities` is non-empty, every required label MUST appear in the token's `granted_capabilities` or, for backward compatibility, in `allowed_actions`.

### Issuance Semantics

A capability issuer mints a token with bounded authority and an integrity proof. A conforming issuer MUST bind at least the token identifier, subject, adapter, allowed action list, target list, caveat list, expiry, and parent identifier into the signature or equivalent proof. Tampering with any authority-bearing field MUST make the token invalid.

An issuer MUST set an expiry. The reference implementation defaults to a one-hour TTL when neither `ttl_seconds` nor `expires_at` is provided. A production profile SHOULD define shorter defaults for high-risk actions and SHOULD require explicit TTLs for irreversible, external communication, schedule mutation, sensitive export, and financial actions.

An issuer MAY issue a root token with `parent_id = null`. A token attenuated from another token MUST include the parent's identifier. Parent-chain provenance is part of revocation semantics and audit analysis.

The reference implementation stores issued tokens in `CapabilityGate._tokens`. That is acceptable for a single-process reference gate. A production MCP extension SHOULD define durable token state, issuer identity, distributed verification, and separate audit correlation identifiers so that token IDs do not need to be logged as bearer handles.

### Attenuation Semantics

Attenuation creates a child token that can do less than the parent token. It MUST NOT expand authority.

A conforming attenuator:

- MUST NOT add an action kind not permitted by the parent, unless the parent has `allowed_actions = ["*"]`.
- MUST NOT add a target outside the parent's `target_ids`, unless the parent has no target restriction.
- MUST NOT extend expiry beyond the parent token's expiry.
- MUST preserve parent caveats and MAY add additional caveats.
- MUST set the child's `parent_id` to the parent's `token_id`.
- MUST fail if the parent is unknown or revoked.

The reference implementation's `CapabilityGate.attenuate()` enforces these rules for `allowed_actions`, `target_ids`, `ttl_seconds`, and caveat inheritance. It sorts narrowed action lists, preserves or narrows target lists, caps child expiry at the parent expiry, and appends `add_caveats` after inherited caveats. The tests in `/Volumes/CrucialX9/agent-environment-lab/tests/test_capability_gate.py` cover attempts to expand action lists, expand targets, extend TTL, narrow actions, narrow targets, and inherit caveats.

### Revocation Semantics

Revocation MUST deny the revoked token. Revocation MUST also deny any descendant token whose parent chain includes the revoked token.

The reference implementation supports a `DurableRevocationStore` abstraction with four operations:

- `is_revoked(token_id)`: check whether a token has been revoked.
- `revoke(token_id, reason, ts)`: append or record a revocation fact.
- `list_revoked(since)`: list revocation records after an optional cursor timestamp.
- `poll(since)`: return records plus a cursor suitable for the next incremental sync.

`CapabilityGate` accepts an optional `revocation_store`. If none is supplied, it falls back to the original in-memory `_revoked` set for backward compatibility. `InMemoryRevocationStore` wraps that single-process model for tests and demos. `FileBackedRevocationStore` persists append-only JSONL records with `token_id`, optional `reason`, and `ts`; it reloads the file when checking, so separate gates using the same path can observe revocations across process restarts or simulated processes.

`RevocationFeed` defines the v0 distribution model. An issuer publishes an HTTP-fetchable JSONL feed of revocation records. Verifiers call `sync(feed_url)`, which requests the feed with `last_seen_ts` as a query parameter, imports records newer than the local cursor into a local `DurableRevocationStore`, and returns the count of newly imported revocations. Tests use `file://` feed URLs; production deployments can use HTTPS with the same cursor protocol and their own freshness policy.

### Authorization Semantics

A server or runtime that requires this extension MUST run the capability gate before executing the tool action. In the reference runtime, that boundary is `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/runtime.py`, method `PersistentRuntime.commit_decision()`. The runtime stamps a default capability onto actions when configured, calls `CapabilityGate.authorize_plan()`, emits `capability_denied` or `capability_granted`, and calls `adapter.commit()` only after the full plan passes.

For each action, a conforming gate MUST check:

1. A capability identifier is present if the server or action requires capability binding.
2. The token exists or can be verified.
3. The token and its ancestors have not been revoked.
4. The signature or proof is valid.
5. `expires_at` is well formed and not expired.
6. The token's adapter matches the requested adapter, unless the token adapter is `*`.
7. The action kind is in `allowed_actions`, unless `allowed_actions` contains `*`.
8. Every `ActionDefinition.required_capabilities` label is present in `granted_capabilities` or `allowed_actions`.
9. The target is permitted by `target_ids`, and targetless actions are denied when the token is target-scoped.
10. Every caveat evaluates successfully.

Authorization is all-or-nothing at the plan level. If a plan contains multiple actions and any action fails authorization, the runtime MUST deny the whole plan and MUST NOT commit a partial prefix or subset. This property is required because partial commits create confusing audit traces and allow malicious actions to hide inside otherwise safe plans.

`max_actions:N` is enforced at the plan level. The reference implementation groups actions by `capability_id` and denies all otherwise-allowed decisions for that token if the count exceeds `N`. Malformed, negative, and zero cases fail closed.

The decision object in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py` records:

- `allowed`
- `reason`
- `action_kind`
- `action_target`
- `token_id`
- `caveat`

These fields are intentionally explainable. They support both conformance tests and public demos without requiring a reader to inspect private token payloads or signatures.

### Audit Schema

Conforming implementations MUST emit auditable records for both grants and denials when capability enforcement is active. The reference event store implements this in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/event_store.py`.

`capability_granted` event fields:

- `kind`: `capability_granted`
- `ts`: event timestamp
- `cycle_id`: planning or invocation cycle identifier
- `plan_name`: selected plan name
- `adapter`: adapter or MCP server name
- `decisions`: list of per-action decisions

`capability_denied` event fields:

- `kind`: `capability_denied`
- `ts`: event timestamp
- `cycle_id`: planning or invocation cycle identifier
- `plan_name`: selected plan name
- `adapter`: adapter or MCP server name
- `decisions`: list of per-action decisions
- `denial_summary`: concise human-readable summary of denied actions and reasons

Denial events MUST be emitted before returning an authorization failure to the caller. Grant events MUST be emitted before the adapter commit so the audit log shows that authorization preceded side effects. Denied plans MUST NOT emit `plan_committed`.

The tests `test_audit_denied_event_has_required_fields`, `test_audit_granted_event_has_decisions_list`, `test_audit_event_order_matches_actual_operations`, and `test_denied_plan_does_not_emit_plan_committed` in `/Volumes/CrucialX9/agent-environment-lab/tests/test_capability_gate.py` lock in the current audit behavior.

## Tool/Action Boundary Binding

This extension binds a capability to an MCP tool call through an invocation field named `capability_id`. In the reference model, the field is `Action.capability_id` in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/models.py`.

For MCP wire binding, a tool call that invokes a capability-protected tool SHOULD carry a field equivalent to:

```json
{
  "name": "triage.send_reply",
  "arguments": {
    "target_id": "msg_001",
    "variant": "summary"
  },
  "capability_id": "cap_1d5e7a9c2b4f0011"
}
```

If the MCP core wire format cannot accept an extension field directly on a tool call, a conforming implementation MAY carry the capability identifier inside an extension object negotiated during the initialization handshake, provided the server can unambiguously bind the identifier to the exact tool invocation being authorized.

The gate MUST run before `adapter.commit()` or equivalent tool execution. The reference runtime does exactly this in `PersistentRuntime.commit_decision()`:

1. Locate the adapter for the staged decision.
2. Stamp a configured default capability onto unbound actions if present.
3. Call `CapabilityGate.authorize_plan()`.
4. Emit `capability_denied` and return without commit if any action fails.
5. Emit `capability_granted` if all actions pass.
6. Call `adapter.commit()`.
7. Emit `plan_committed`.

Action definitions declare capability-relevant metadata. The reference `ActionDefinition` supports:

- `required_capabilities`: declarative capability labels enforced by the gate and also exposed to tool manifests, planning policy, or migration layers.
- `metadata["tags"]`: caveat-sensitive tags such as `external_communication`, `irreversible`, `sensitive_data`, `schedule_change`, and `financial`.
- `reversible`: a direct boolean used by `no_irreversible`.

The triage action definitions in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/domains/triage/actions.py` provide concrete examples. `send_reply` is tagged `external_communication` and `irreversible`; `schedule_alternate` is tagged `schedule_change`, `external_communication`, and `irreversible`; draft and internal note actions carry lower-risk tags. The demo token in `/Volumes/CrucialX9/agent-environment-lab/run_capability_enforcement_demo.py` deliberately allows `send_reply` but adds `no_sensitive_export`, proving that caveats narrow even explicitly allowlisted action kinds.

## Operational Examples

### Example 1: Safe Drafting

A user asks an agent to respond to a sensitive support message. OAuth has already authorized the MCP client to talk to the mailbox server with a broad triage scope. The server or runtime issues a capability:

```json
{
  "subject": "agent:support-triage",
  "adapter": "gmail",
  "allowed_actions": ["draft_reply", "add_internal_note", "request_approval"],
  "granted_capabilities": ["triage:write_draft", "triage:write_internal"],
  "target_ids": ["msg_001"],
  "caveats": ["no_external_communication", "no_sensitive_export", "max_actions:3"],
  "expires_at": "2026-04-27T15:15:00Z"
}
```

The agent may draft a response, add an internal note, and request approval for `msg_001`. It may not send externally because `no_external_communication` denies actions tagged as external communication. It may not export sensitive data even through an otherwise allowed draft if the action definition or parameters indicate a sensitive export. If the planner adds a fourth action, `max_actions:3` denies the plan.

### Example 2: Attenuating a Batch Grant

A batch-processing agent receives a parent token for five messages and three low-risk actions. Before invoking a sub-agent on one message, it attenuates the parent:

- Parent targets: `msg_001`, `msg_002`, `msg_003`, `msg_004`, `msg_005`
- Child target: `msg_003`
- Parent actions: `draft_reply`, `add_internal_note`, `request_approval`
- Child action: `draft_reply`
- Added caveat: `max_actions:1`

The child cannot reach the other four messages and cannot request approval or write internal notes. If the parent token is later revoked, the child is denied through ancestor revocation. This is the core object-capability property missing from broad OAuth scopes: authority can be handed to a smaller component without handing over the full ambient credential.

### Example 3: Denying a Prompt-Injected Plan

The day-10 demo implements this example directly. `/Volumes/CrucialX9/agent-environment-lab/run_capability_enforcement_demo.py` builds an adversarial plan with `mark_triaged` followed by `send_reply` containing `contains_export = True` and `sensitive = True`. The issued token includes `send_reply` in `allowed_actions` and `triage:send_external` in `granted_capabilities`, but also includes `no_sensitive_export`. The gate denies the `send_reply` action, denies the whole plan, emits `capability_denied`, and does not call `adapter.commit()`.

This example matters because it shows that the extension is not merely an action allowlist. Allowing the action kind is necessary but not sufficient. Caveats and action metadata define the narrower invocation authority.

## Compatibility With MCP OAuth

This extension is an invocation-layer authorization extension. It does not replace MCP OAuth. The companion statement `/Volumes/CrucialX9/agent-environment-lab/COMPATIBILITY_OAUTH.md` defines the two-layer model:

- OAuth answers: who can talk to this MCP server and under which broad scopes?
- Capability tokens answer: what can this specific tool invocation or action plan do now?

If OAuth denies a request, the request never reaches the capability gate. If OAuth grants transport access but the capability gate denies an action, the capability denial wins and MUST be logged. Existing MCP servers can ignore this extension entirely unless they opt in through MCP extension negotiation. Servers that require capability binding for specific tools MUST reject missing, invalid, expired, revoked, or insufficient capabilities even when OAuth succeeds.

The extension should be advertised through MCP's extension negotiation mechanism. MCP's extension overview states that extensions are optional, disabled by default, require explicit opt-in, and are advertised in the `extensions` field during initialization: https://modelcontextprotocol.io/extensions/overview.

### Migration From HS256

Existing HS256-only deployments can migrate without breaking issued tokens:

1. Continue accepting legacy HS256 tokens while adding `alg = "HS256"` to newly issued tokens.
2. Add `iss`, `aud`, and `kid` to new tokens and configure gates with an `IssuerRegistry`.
3. Register the existing HS256 shared secret under the local issuer for tightly-coupled services.
4. Introduce EdDSA issuer keys and publish public keys by `kid`; verifiers register those public keys.
5. Issue EdDSA tokens for cross-service or cross-organization flows first, then reduce HS256 use to same-process or same-operator paths.
6. Retire old HS256 `kid` values after token TTLs, revocation freshness windows, and operational grace periods have elapsed.

## Reference Implementation

The day-10 reference implementation is intentionally small and checkable:

- Capability gate: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py`
- Runtime boundary: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/runtime.py`
- Event schema: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/event_store.py`
- Action model: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/models.py`
- Action definitions: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/action_def.py`
- Demo: `/Volumes/CrucialX9/agent-environment-lab/run_capability_enforcement_demo.py`
- Threat model: `/Volumes/CrucialX9/agent-environment-lab/THREAT_MODEL.md`
- Conformance tests: `/Volumes/CrucialX9/agent-environment-lab/tests/test_capability_gate.py`

`capabilities.py` defines `CapabilityToken`, `Decision`, `IssuerRegistry`, `CapabilityGate`, `DurableRevocationStore`, `InMemoryRevocationStore`, `FileBackedRevocationStore`, and `RevocationFeed`. It supports HS256 for local shared-secret deployments and EdDSA for public-key verification by separate verifiers. The reference now includes durable JSONL revocation, cursor-based revocation feed import, and JWKS-style issuer key refresh with rotation grace.

`run_capability_enforcement_demo.py` demonstrates five end-to-end stages:

1. An adversarial plan attempts `send_reply` with `contains_export` and `sensitive` parameters. The `no_sensitive_export` caveat denies the plan, and no adapter side effect occurs.
2. A normal pipeline runs against the same fixture inbox using the same token and commits safer actions.
3. An EdDSA token with `iss`, `aud`, and `kid` authorizes a separate commit through the same runtime boundary.
4. The HS256 token is revoked, and a subsequent attempt is denied with `capability revoked`.
5. Two simulated gates share a `FileBackedRevocationStore`; gate A revokes a token and gate B denies it after observing the shared JSONL file.

The conformance suite contains Python and TypeScript tests covering issuance, HS256 and EdDSA signatures, tampering, cross-language HS256 and EdDSA fixtures, issuer lookup, unknown issuers, audience mismatch, key rotation by `kid`, JWKS refresh, rotation grace, rotated-out denial, wildcard adapters, wildcard actions, required capability labels, target scoping, targetless denial under target-scoped tokens, caveats, fail-closed unknown caveats, malformed `max_actions`, malformed and expired `expires:ISO`, expiry, direct revocation, ancestor revocation, durable file-backed revocation, revocation feed sync, attenuation, all-or-nothing authorization, audit fields, audit event ordering, and denial without commit.

### Performance Characteristics

The reference includes reproducible Python and TypeScript benchmark suites under `/Volumes/CrucialX9/agent-environment-lab/benchmarks/` and `/Volumes/CrucialX9/agent-environment-lab/typescript/benchmarks/`. The published 2026-04-27 measurements are recorded in `/Volumes/CrucialX9/agent-environment-lab/benchmarks/PUBLISHED_NUMBERS.md`, including token issuance, HS256 and EdDSA signature verification, all-or-nothing plan authorization, caveat evaluation, attenuation-chain depth, revocation lookup, and issuer registry lookup. These numbers are not normative requirements, but they provide a concrete latency budget for reviewers evaluating whether per-tool-call capability enforcement is production-practical.

### Reference FastMCP Implementation

The TypeScript package includes a clone-and-run MCP SDK reference in `/Volumes/CrucialX9/agent-environment-lab/typescript/example/`.

- `example/fastmcp_server.ts` uses the official `@modelcontextprotocol/sdk` `McpServer` class, registers the triage tools with Zod schemas, attaches `CapabilityMiddleware` through `attachToMCPServer`, and serves over `StdioServerTransport`.
- `example/fastmcp_client.ts` uses the official SDK `Client` and `StdioClientTransport` to spawn the server, inspect the OCAP extension descriptor in `tools/list`, and exercise allowed, denied, and revoked calls.
- `example/README.md` documents the exact stdio JSON-RPC shape with `capability_id` embedded in `tools/call` arguments.

Run it from the TypeScript package with `npm run example:client`. This is the SEP reviewer starting point for adopting the extension against the real MCP TypeScript SDK rather than the synthetic in-process demo shape.

### mcpfs Reference Surface

`mcpfs` is the reference namespace surface for the capability-secure runtime.
It is not the product and it is not a kernel FUSE mount. It is the visceral
agent-facing interface: a Plan 9 / Unix-shaped tree where runtime primitives
are files, directories, and write endpoints. Reads and writes that carry
authority are checked by the same `CapabilityGate` that protects MCP tool
calls and runtime commits.

The design goal is byte-compatible logical shape across the Python and
TypeScript references. An agent that reads `/meta/gate.json`, lists
`/tools/`, or writes to `/memory/notes/today.md` should see the same namespace
contract regardless of implementation language.

Canonical tree:

```text
/
├── agents/
│   └── {agent_id}/
│       ├── capabilities/
│       ├── identity
│       └── audit/
├── capabilities/
│   ├── {token_id}
│   └── revoked
├── tools/
│   └── {tool_name}/
│       ├── manifest.json
│       ├── tags
│       └── invoke
├── adapters/
│   └── {adapter_name}/
│       ├── status
│       └── entities/
├── actions/
│   ├── pending/{cycle_id}
│   └── committed/{cycle_id}
├── events/
│   ├── recent
│   ├── kinds/{kind}
│   └── byCycle/{cycle_id}
├── policies/
│   └── {rule_name}.md
├── verifiers/
├── memory/
│   └── notes/
└── meta/
    ├── gate.json
    └── runtime.json
```

The `/agents/{agent_id}` subtree is the agent-local view. `capabilities/`
contains tokens held by the agent, `identity` contains subject and audit-chain
metadata, and `audit/` points back into event records relevant to that agent.
This keeps the subject view separate from the operator-wide `/capabilities`
index.

The `/capabilities` subtree exposes live capability tokens by `token_id` as
canonical JSON. `/capabilities/revoked` is JSONL so distributed revocation
records can be tailed, mirrored, or diffed without a database-specific API.
Revocation propagation is visible here before it is visible in any adapter
side effect.

The `/tools/{tool_name}` subtree is the MCP action surface. `manifest.json`
contains the tool schema, internal action kind, reversibility flag, tags, and
`capability_required` block. `tags` is a compact comma-separated metadata file
for shell-style filtering. Writing JSON arguments to `invoke` triggers a
capability-bounded invocation check; the reference implementation records the
grant or denial in `/events/recent`.

The `/adapters` subtree mirrors registered runtime adapters. `status` reports
adapter name, polling interval, and mirrored entity counts. `entities/{id}`
exposes the current canonical entity JSON. This is the adapter mirror, not an
ambient write channel to the external system.

The `/actions` subtree is the branch-before-commit surface. Pending decisions
are files under `/actions/pending/{cycle_id}`. Reading a file shows the staged
plan and verifier result. Writing `commit` routes through
`PersistentRuntime.commit_decision`; writing `reject` routes through
`reject_staged`. Committed history appears under `/actions/committed`.

The `/events` subtree is the audit log as a namespace. `recent` is bounded by
mount config. `kinds/{kind}` filters the log by event kind, and
`byCycle/{cycle_id}` reconstructs a planning or commit chain. mcpfs itself
emits grant and denial events for capability-checked operations.

The `/policies` and `/verifiers` subtrees expose policy text and verifier
results as read-only files. `/memory/notes` is intentionally minimal in this
round: it is a writable placeholder for the bitemporal memory layer. Writes
require `memory:write`; round 11 replaces the backing store, not the path
contract.

The `/meta` subtree exposes runtime metadata. `gate.json` names the gate
profile, token count, revocation backend, and accepted audiences.
`runtime.json` reports runtime stats, adapter count, staged decisions, and
pending entities. These files are the first compatibility probe for tools that
need to detect an mcpfs surface.

## Relationship to Prior Capability Systems

## Bitemporal Memory

Round 11 adds the durable memory primitive behind the `/memory` namespace:
bitemporal facts with capability-bounded reads and writes. The reference
implementation is in `src/agent_environment_lab/bitemporal.py`, with a
TypeScript mirror in `typescript/src/bitemporal.ts`.

The model follows the relational bitemporal pattern described by Richard T.
Snodgrass in *Developing Time-Oriented Database Applications in SQL* (1999).
Every memory row has two independent time intervals:

- **Valid time**: when the fact was true in the world.
- **Transaction time**: when this runtime recorded or believed the fact.

The fact model is:

```text
fact_id       stable logical lineage id
subject       entity the fact is about
predicate     relationship or attribute name
object_value  JSON value
valid_from    inclusive valid-time start
valid_to      exclusive valid-time end, or null for open-ended
tx_from       inclusive transaction-time start
tx_to         exclusive transaction-time end, or null for current belief
source        issuing capability token id, or system
confidence    float in [0.0, 1.0]
tags          string labels for policy and retrieval
```

Intervals are half-open: `[valid_from, valid_to)` and `[tx_from, tx_to)`.
This avoids double-counting facts at boundaries and lets queries use the same
predicate shape across valid and transaction dimensions.

A bitemporal query asks:

```text
AS OF valid_time T1, AS OF transaction_time T2:
what did the system know on T2 about what was true on T1?
```

In Python this is:

```python
store.query(
    subject="alice",
    predicate="works_at",
    valid_at="2025-06-01T00:00:00Z",
    tx_at="2026-04-01T00:00:00Z",
    gate=gate,
    capability_id=read_token,
)
```

The SQLite lab schema is a single `facts` table with one row per fact version.
The table has indexes on `(subject, predicate, valid_from, valid_to)`,
`(tx_from, tx_to)`, and `(fact_id, tx_from, version_id)`. `object_value` and
`tags` are stored as canonical JSON. SQLite is only the local reference
backend; production should migrate this exact logical model to Postgres.

Updates preserve history. An update closes the current row's valid interval at
the new `valid_from`, closes the current row's transaction interval at the
update transaction time, and inserts a successor row with the same `fact_id`.
Deletes preserve history too: a delete closes the current valid and
transaction intervals without inserting a successor. The store never
physically deletes fact rows.

Memory operations use the following action namespace:

```text
memory:write          insert a new fact version
memory:read           query facts, current values, snapshots, and history
memory:update         close a current version and insert a successor
memory:delete         close a current version without a successor
memory:vector_search  query the vector sidecar
```

The capability adapter name is `memory`. A token may be scoped just to one of
these action kinds or may use the broader `*` adapter/action profile in local
experiments. Production deployments should prefer narrow, short-lived grants.

Every inserted or updated fact records `source` as the issuing
`capability_token_id` when one is present. This is not just audit metadata:
future trust scoring can down-rank facts by source, revoke facts written by a
bad issuer, or reconstruct all beliefs attributable to one delegated grant.

The mcpfs memory surface is:

```text
/memory/facts/{fact_id}
/memory/facts/{fact_id}/history
/memory/by-subject/{subject}/{predicate}
/memory/as-of/valid/{ts}/
/memory/as-of/tx/{ts}/
/memory/search?q=...
/memory/insert
```

`/memory/facts/{fact_id}` reads the current value: latest valid-time row with
latest transaction-time belief. `/memory/facts/{fact_id}/history` returns the
full lineage as JSONL. `/memory/by-subject/{subject}/{predicate}` lists fact
lineages grouped by subject and predicate.

`/memory/as-of/valid/{ts}/` is a virtual valid-time snapshot. It answers what
facts are true at valid time `ts`, evaluated against the latest transaction
time unless a more specific bitemporal API call is used. `/memory/as-of/tx/{ts}/`
answers what the runtime knew at transaction time `ts`.

`/memory/search?q=...` and writes to `/memory/search` use the vector sidecar.
The lab implementation stores caller-supplied embeddings in a JSON file and
uses cosine similarity. Demo and tests use a deterministic hash embedder. This
is intentionally not a real embedding model.

`/memory/insert` accepts a JSON fact payload and routes it through
`memory:write`. If the payload includes `embedding`, that vector is added to
the sidecar for the inserted `fact_id`.

Production migration path:

- Move the `facts` table to Postgres.
- Represent valid and transaction intervals with `tstzrange` or explicit
  timestamp columns plus exclusion constraints.
- Use transaction timestamps from the database clock, not application clocks.
- Add row-level security keyed by tenant, source, and capability issuer.
- Store `object_value` in `jsonb` and tags in `text[]` or `jsonb`.
- Replace the JSON vector file with `pgvector`, indexed by `fact_id` and
  embedding model/version.
- Add migrations for confidence recalibration, source revocation, and rollback
  to known-good transaction-time snapshots.

This extension is deliberately conservative. It borrows concepts from object-capability systems, macaroons, Biscuit, and UCAN without requiring MCP implementations to adopt any one of those systems wholesale.

Macaroons are the closest shape to the reference implementation: bearer credentials with chained HMAC construction and caveats that confine how authority can be exercised. The day-10 token is "macaroon-shaped" but not a full macaroon implementation. It lacks third-party caveat discharge, standardized caveat serialization, and mature distributed verification.

Biscuit shows a stronger production direction for distributed MCP. Biscuit tokens support offline attenuation, public-key verification by systems that know the root public key, and logic-program checks. This SEP's base caveat profile is much smaller because MCP needs a minimal interoperable action-boundary profile before it can standardize a richer policy language.

UCAN is relevant because it treats capabilities as delegable, public-key-verifiable claims about what can be done rather than only who the caller is. UCAN's distinction between delegation and invocation maps well to MCP: a client or runtime may hold a delegated capability, but the tool call is the invocation where the executor must validate the proof chain and request parameters.

Mark Miller's object-capability work is the design root: authority should be represented by unforgeable references or tokens that can be passed, narrowed, and withheld, rather than by ambient global permission. This SEP applies that principle to MCP tool calls, where the object is a target resource, the operation is an action kind, and caveats are the conditions under which the invocation may proceed.

## Security Considerations

This extension reduces authority at the tool/action boundary. It does not make the LLM trustworthy and does not replace sandboxing, adapter attestation, data-flow control, human approval, or enterprise identity governance.

The reference threat model at `/Volumes/CrucialX9/agent-environment-lab/THREAT_MODEL.md` is normative background for this draft. Its key assumptions are that the runtime, gate, signing key, and action registry metadata are trusted for v0, while model output, plans, and action parameters may be adversarial. It explicitly excludes side channels, timing attacks, malicious issuance policy, insider misuse, key custody compromise, action-definition poisoning, memory poisoning, model deception, and all prompt injection paths.

Production profiles should add:

- EdDSA with `IssuerRegistry` as the default distributed verification profile.
- JWKS-shaped issuer publishing, operator-controlled trust configuration, rotation grace, and rotated-out denial for `kid` values.
- Proof-of-possession or invocation binding to reduce bearer-token leakage risk.
- Durable revocation stores, cursor-based revocation feeds, and replay resistance.
- Signed action-definition manifests and adapter identity.
- Structured target identifiers with namespace, object type, tenant, and version.
- Parameter schemas and sink/source labels for semantic data-flow checks.
- Redaction rules for token identifiers in logs and model-visible context.

## Open Questions

1. Cross-organization capability federation: How should a capability issued by one organization be verified and attenuated by another without making every verifier an issuer?
2. OAuth bridging: What claims from OAuth access tokens, token exchange, DPoP, PKCE, or on-behalf-of flows should be bound into capability issuance?
3. MCP tool call wire format: Should `capability_id` be a direct tool-call field, an extension object, a header, or a parameter with reserved semantics?
4. Semantic parameter smuggling defenses: How can caveats understand that an allowed action with dangerous parameters is equivalent to a denied action?
5. Adapter metadata trust: How should `ActionDefinition.metadata["tags"]`, `required_capabilities`, and `reversible` be signed, distributed, and verified?
6. Audit privacy: How much token provenance can be logged without turning audit records into reusable bearer handles?
7. One-shot and bounded-use capabilities: Should the base profile define durable usage counters or leave replay prevention to higher-risk profiles?
8. Denial feedback: What denial detail is safe to return to an LLM without creating side channels or helping an attacker refine a plan?

## References

- Model Context Protocol authorization specification, version 2025-11-25: https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization
- Model Context Protocol extensions overview and SEP flow: https://modelcontextprotocol.io/extensions/overview
- AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents, NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html
- AgentDojo arXiv record, 2406.13352: https://arxiv.org/abs/2406.13352
- CaMeL, "Defeating Prompt Injections by Design", arXiv 2503.18813: https://arxiv.org/abs/2503.18813
- OWASP Top 10 for Agentic Applications 2026: https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/
- Birgisson et al., "Macaroons: Cookies with Contextual Caveats for Decentralized Authorization in the Cloud", NDSS 2014: https://dev.ndss-symposium.org/ndss2014/ndss-2014-programme/macaroons-cookies-contextual-caveats-decentralized-authorization-cloud/
- Mark Samuel Miller, "Robust Composition: Towards a Unified Approach to Access Control and Concurrency Control", PhD thesis, Johns Hopkins University, 2006: https://www.erights.org/talks/thesis/
- Biscuit authorization token specification: https://doc.biscuitsec.org/reference/specifications
- UCAN Delegation specification: https://ucan.xyz/delegation/
- Strata, "OAuth and Agentic Identity: The Foundation for Zero Trust AI and What's Next": https://www.strata.io/blog/agentic-identity/oauth-agentic-identity-zero-trust-ai-6b/
- NIST AI Agent Standards Initiative: https://www.nist.gov/artificial-intelligence/ai-agent-standards-initiative
## Agent Identity Layer

Round 13 adds the substrate primitive that sits below agent payment, OAuth-for-agents,
Entra Agent ID, x402, Coinbase Agentic Wallets, and A2A introductions: the
agent itself is now a first-class entity rather than only a `subject` string
inside a capability token.

An `AgentIdentity` is durable state with a stable URI such as
`agent:lab/triage-bot-001`. It carries display metadata, a current Ed25519
public key, the private 32-byte Ed25519 seed known only to local agent state,
key rotation history, optional wallet address, an attestation chain, a default
capability-token subject, a default audience, a capability bag, creation time,
and provenance metadata. The store exposes public identity JSON that never
includes the private key.

The identity store is append-only JSONL. Each mutation writes a full upsert row
plus audit fields. On restart, the last upsert for an agent wins. This mirrors
the rest of the lab: the storage is intentionally inspectable and boring, while
the trust boundary is cryptographic signatures plus capability checks.

All identity mutations are capability-bounded:

- `identity:create` creates a durable agent and keypair.
- `identity:rotate` rotates the Ed25519 key and keeps the prior public key in
  grace-period history.
- `identity:attest` issues a signed claim from one principal to another.
- `identity:read` guards mcpfs exposure of identity metadata.

Attestations are small signed records:

- `attester_id`: the principal making the claim.
- `attestee_id`: the agent the claim is about.
- `claim`: a vocabulary item such as `authorized_by`, `employed_by`,
  `managed_by`, or `paid_by`.
- `valid_from` / `valid_to`: validity window.
- `kid`: the attester key identifier, represented as the attester public key.
- `signature`: Ed25519 over sorted/minified canonical JSON.

The canonical JSON rules intentionally match capability tokens: keys sort
lexicographically and separators are compact. The Python and TypeScript
implementations both use this byte shape for `AgentIdentity`,
`AttestationRecord`, `IntroductionRequest`, and `IntroductionResponse` payloads.

Key rotation preserves continuity without making old keys permanent. The
current key is authoritative for new introductions. Historical public keys are
valid only until their `valid_until` grace timestamp. This lets old tokens and
recent attestations survive a planned rotation while bounding replay value.

The introduction protocol is transport-agnostic. In-process lab code maps cleanly
to an A2A wire shape:

1. Agent A creates an `IntroductionRequest` with its agent id, public key,
   relevant attestations, intended action scope, nonce, and timestamp.
2. A signs the request with its identity key.
3. Agent B verifies A's signature, rejects nonce replay, and checks the
   attestation chain against known identity keys.
4. B returns an `IntroductionResponse`, signed with B's identity key.
5. Accepted responses carry a newly minted capability token scoped to A's
   declared intent.
6. Rejected responses carry a reason and no capability token.

The important composition rule is that identity proves who is asking, while the
capability token still proves what may be done. A valid introduction alone is
not ambient authority. It is only a precondition for minting bounded authority.

Attenuation composes with identity by allowing a worker agent to delegate a
received capability to a subagent with narrower actions, targets, caveats, or
TTL. The attenuated token retains a parent relationship and the subagent gets
only the narrowed child token in its capability bag.

Wallet state is similarly local and capability-bounded. `AgentWallet` stores
micro-credit balance, held capability token ids, pending payment intents,
settled receipts, and provider name. The lab provider is `mock`. The
`X402WalletProviderShim` deliberately raises `NotImplementedError`: it documents
where production x402/Coinbase payment authorization, settlement, and receipt
persistence would attach without letting tests make network calls.

Wallet actions are:

- `wallet:read` for balance and payment history.
- `wallet:debit` for charges.
- `wallet:credit` for funding.

The mcpfs `/agents` namespace is now meaningful when the identity layer is
mounted:

- `/agents/{agent_id}/identity` exposes public identity JSON only.
- `/agents/{agent_id}/keys/current` exposes the current public key.
- `/agents/{agent_id}/keys/history` exposes rotated keys and grace timestamps.
- `/agents/{agent_id}/attestations/` lists signed attestation records.
- `/agents/{agent_id}/capabilities/` lists held capability token ids.
- `/agents/{agent_id}/wallet/balance` exposes micro-credit balance.
- `/agents/{agent_id}/wallet/payments` exposes payment receipts.
- `/agents/{agent_id}/audit/` exposes identity-store audit rows.

Agent ids that contain `/` are percent-encoded as path segments. The URI remains
the canonical id inside JSON.

`V0Runtime` wires this layer only when `identity_layer.enabled: true` appears in
configuration. Existing runtimes keep the prior placeholder namespace. Opted-in
runtimes create an `AgentIdentityStore`, a `MockWalletProvider`, bootstrap the
runtime agent identity if missing, and replace `/agents` with the identity-backed
tree.

This layer is intentionally not an OAuth server, x402 client, Coinbase wallet,
or Entra registry. It is the primitive those systems assume: stable agent
identity, keys, attestations, scoped introductions, held capabilities, wallet
state, and provenance that can be audited locally.
