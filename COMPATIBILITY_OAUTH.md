# Compatibility With MCP OAuth

Status: Draft compatibility statement

Date: 2026-04-27

Related SEP: `/Volumes/CrucialX9/agent-environment-lab/SEP_OCAP.md`

Reference implementation: `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py`

## Summary

The proposed object-capability extension does not replace MCP's OAuth-based authorization. It adds a narrower layer below OAuth, at the tool/action boundary. OAuth remains the mechanism for deciding who can connect to a protected MCP server and under which broad scopes. Capability tokens decide what a specific tool invocation or action plan may do after that connection has already been authorized.

The short model is:

- OAuth: who can talk to this server?
- Capability tokens: what can this specific request do?

If OAuth says no, the request never reaches the capability gate. If OAuth says yes but the capability token says no, the capability denial wins and the denial is logged.

## Where MCP OAuth Still Applies

MCP's authorization specification for version 2025-11-25 is a transport and resource authorization layer for HTTP-based MCP transports: https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization. A protected MCP server acts as an OAuth resource server. An MCP client acts as an OAuth client. The authorization server issues access tokens for the MCP server, and clients use those tokens in the HTTP `Authorization: Bearer` header.

That layer remains necessary.

OAuth still applies to:

- Server identity and protected resource discovery.
- Client identity and client registration.
- User consent and enterprise authorization-server policy.
- Broad resource scopes such as `files:read`, `calendar.events`, or `gmail.write`.
- Refresh and step-up flows.
- OAuth security controls such as PKCE, resource indicators, audience binding, and proof-of-possession profiles where deployed.
- Enterprise identity controls such as on-behalf-of flows, token exchange, continuous access evaluation, and centralized revocation.

The object-capability extension assumes this layer may already have succeeded. It does not attempt to discover authorization servers, replace OAuth metadata, replace access tokens, or decide whether a client is allowed to establish an MCP session.

## Where Capability Tokens Add Value

OAuth scopes are usually broad compared with the authority an agent needs for one invocation. An agent may have an OAuth token with a Gmail write scope, but a single task should often be allowed only to draft one reply, for one message, without sending it, without exporting sensitive data, and only for a short time.

Capability tokens add:

- Per-invocation attenuation: a broad grant can be narrowed to one action or one plan.
- Target restriction: a token can be limited to `msg_001`, `event_123`, or another concrete object.
- Caveat enforcement: action tags and parameters can deny irreversible, external, financial, schedule-changing, or sensitive-exporting behavior.
- All-or-nothing plan semantics: if one action in a plan is unauthorized, no part of the plan commits.
- Revocable provenance: a child token can be denied when its parent is revoked.
- Audit records: denials produce `capability_denied` with per-action decisions and a denial summary.

These properties are implemented in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/capabilities.py` and wired into the commit boundary in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/runtime.py`. The demo at `/Volumes/CrucialX9/agent-environment-lab/run_capability_enforcement_demo.py` shows the distinction concretely: a token that includes `send_reply` in `allowed_actions` is still denied when the `no_sensitive_export` caveat sees `contains_export` and `sensitive` parameters.

## Two-Layer Request Model

A server adopting this extension evaluates requests in two stages.

Stage 1: OAuth transport/resource authorization.

The MCP server validates the HTTP request, access token, audience, resource indicator, and required OAuth scope. Failure at this layer returns the normal OAuth or MCP authorization failure. No capability decision is produced because the request is not accepted as an authenticated protected-resource request.

Stage 2: Capability invocation authorization.

For tools that require object-capability binding, the server then checks the presented `capability_id` against the requested tool action, target, parameters, and action metadata. Failure at this layer returns a capability denial and emits an audit event. Success allows the server to execute the tool action.

Example policy:

```json
{
  "tool": "triage.send_reply",
  "oauth": {
    "required_scopes": ["triage.write"]
  },
  "capability": {
    "required": true,
    "allowed_actions": ["send_reply"],
    "metadata_tags_checked": ["external_communication", "irreversible", "sensitive_data"]
  }
}
```

Example tool call:

```json
{
  "name": "triage.send_reply",
  "arguments": {
    "target_id": "msg_001",
    "body": "Thanks. I drafted a response for review.",
    "contains_export": false
  },
  "capability_id": "cap_1d5e7a9c2b4f0011"
}
```

In the reference code, the same binding is represented by `Action.capability_id` in `/Volumes/CrucialX9/agent-environment-lab/src/agent_environment_lab/models.py`. The gate runs before `adapter.commit()` in `PersistentRuntime.commit_decision()`.

## Concrete Adoption Flow

A server that adopts this extension can present both requirements:

1. OAuth requirement: the MCP protected resource requires a valid access token with a broad scope such as `triage.write`.
2. Capability requirement: selected tool calls require a `capability_id` whose token permits the action kind, target, caveats, and TTL.

A client can receive or mint a narrowed capability for one task:

1. The client completes OAuth and obtains an access token for the MCP server.
2. The client or server asks a capability issuer to mint a task token for `subject = agent:triage-demo`, `adapter = fixture`, `allowed_actions = ["draft_reply"]`, `target_ids = ["msg_001"]`, `caveats = ["no_external_communication", "max_actions:1"]`, and a short TTL.
3. The client attaches the resulting `capability_id` to the tool call.
4. The server validates OAuth first.
5. The server validates the capability against the exact tool call.
6. The server executes only if both layers pass.

The same model supports attenuation. A parent capability might allow `draft_reply`, `request_approval`, and `add_internal_note` for a message batch. A client can derive a child token that permits only `draft_reply` for `msg_001` and adds `max_actions:1`. The child cannot expand the parent's action list, targets, or TTL.

## Migration Path

Existing MCP servers can ignore the extension entirely. They continue using OAuth and MCP authorization exactly as before. No existing client is required to send a `capability_id`, and no server is required to enforce one unless it opts in.

Servers that adopt the extension gain capability semantics for the tools they mark as capability-bound. Adoption can be gradual:

1. Advertise extension support during MCP initialization.
2. Add action metadata and tags to tool definitions.
3. Accept optional `capability_id` on tool calls and log decisions in shadow mode.
4. Require `capability_id` for high-risk tools first, such as external communication, irreversible mutation, financial movement, schedule changes, and sensitive data export.
5. Expand enforcement to more tools after clients support capability minting and attenuation.

Clients that present invalid or missing `capability_id` values fall through to current OAuth behavior unless the server requires capability binding for the specific tool. This preserves compatibility for existing tools while allowing high-risk tools to opt into stricter enforcement.

If a server requires capability binding and the client omits `capability_id`, the capability gate denies the action with the equivalent of `no capability presented`. The reference implementation returns this as a `Decision` from `authorize_action()`.

## Failure Modes

OAuth says no.

The MCP server rejects the request at the OAuth layer. The capability gate is not reached. No `capability_granted` or `capability_denied` event is emitted because the request has not crossed into the tool/action authorization layer.

OAuth says yes, capability says yes.

The server executes the tool action. If audit is enabled, it emits `capability_granted` before commit. In the reference runtime, successful authorization is followed by `adapter.commit()` and then `plan_committed`.

OAuth says yes, capability says no.

The capability denial wins. The server does not execute the tool action. The denial is logged with `capability_denied`, including `cycle_id`, `plan_name`, `adapter`, `decisions`, and `denial_summary`. In the reference runtime, denied plans do not emit `plan_committed`.

Capability is missing.

If capability binding is optional for that tool, the server may process the request under current OAuth behavior. If capability binding is required, the server denies before execution.

Capability is malformed, expired, unknown, revoked, has an invalid signature, targets the wrong adapter, lacks the action kind, lacks the target, or violates a caveat.

The server denies before execution. Unknown and malformed caveats fail closed. A revoked ancestor also denies a child token.

## Backward Compatibility Statement

This extension is backward compatible with MCP OAuth because it is optional, negotiated, and enforceable per tool. It does not change OAuth token issuance, protected resource metadata, client registration, access-token transport, or scope challenge handling.

Existing servers and clients that do not advertise or require the extension continue to interoperate under MCP's current OAuth behavior. Servers that adopt the extension can require capability binding only for selected tools. Clients can add `capability_id` only when a server advertises support or when a tool definition requires it.

The only intentional behavior change occurs after opt-in: when a server marks a tool as capability-bound, OAuth success is no longer sufficient for that tool invocation. The capability gate becomes the narrower authority check, and capability denial prevents execution.

## Implementation Notes From the Day-10 Reference

The reference implementation proves the model but is not the final production wire format.

Implemented today:

- HMAC-signed `CapabilityToken`.
- Per-action `Decision`.
- `CapabilityGate.issue()`, `attenuate()`, `revoke()`, `authorize_action()`, and `authorize_plan()`.
- Caveats for irreversible actions, sensitive export, external communication, schedule changes, financial actions, action denial, tag denial, required params, and max action count.
- Direct and ancestor revocation.
- All-or-nothing plan denial.
- Audit events for grants and denials.
- Binding through `Action.capability_id`.

Known production gaps:

- No public-key verification profile.
- No distributed revocation.
- No proof-of-possession binding.
- No durable one-shot or bounded-use counters.
- No final MCP wire-format field name beyond the proposed `capability_id`.
- No direct enforcement of `ActionDefinition.required_capabilities` by `CapabilityGate`.
- No caveat-level `expires:ISO` implementation yet; expiry is top-level `expires_at`.

These gaps do not block compatibility with OAuth. They define the work needed before standardizing a production-grade MCP capability profile.

