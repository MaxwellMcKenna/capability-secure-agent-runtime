# @agent-environment-lab/ocap

TypeScript reference implementation of the Agent Environment Lab OCAP extension.

This package mirrors the Python reference implementation in:

- `src/agent_environment_lab/capabilities.py`
- `src/agent_environment_lab/mcp_middleware.py`
- `SEP_OCAP.md`

It is intentionally small and auditable. It is not a production distributed
capability system. The goal is to make the SEP concrete for the Node.js and
TypeScript MCP ecosystem: bounded authority is issued, attenuated, revoked, and
checked at the tool-call boundary before a tool handler runs.

## Contents

- `src/capabilities.ts`: signed capability tokens and authorization gate.
- `src/mcpMiddleware.ts`: MCP-shaped tool-call middleware and SEP descriptor.
- `demo/run_capability_demo.ts`: in-memory MCP client/server demo.
- `example/`: runnable official MCP SDK stdio server/client reference.
- `test/*.test.ts`: conformance tests mirroring the Python test suite.

## Install

From this directory:

```sh
npm install
```

The package pins the official TypeScript MCP SDK:

```json
"@modelcontextprotocol/sdk": "1.29.0"
```

Node 22 is the intended runtime. The scripts use `tsx` for direct TypeScript
execution in tests and demos, and `tsc` for strict checking and declaration
output.

## Scripts

```sh
npm test
npm run lint
npm run build
npm run demo
npm run example:client
```

`npm test` runs the Vitest conformance tests.

`npm run lint` runs `tsc --noEmit`.

`npm run build` emits JavaScript, declarations, and source maps to `dist/`.

`npm run demo` starts an in-memory MCP client/server pair and runs four stages:

- Stage A: capability negotiation.
- Stage B: adversarial single tool call denied before side effects.
- Stage C: attenuated capability permits a safe batch.
- Stage D: parent revocation propagates to the attenuated child.

The demo exits non-zero if any stage fails.

`npm run example:client` builds the package and runs the compiled
`example/fastmcp_client`, which spawns the compiled `example/fastmcp_server`
over the official SDK stdio transport. This is the clone-and-run reference for
SEP reviewers: real `McpServer`, real
`StdioServerTransport`, Zod tool schemas, `attachToMCPServer`, JSONL audit, and
live denials before tool handlers perform side effects.

## Protocol Descriptor

The middleware exposes the canonical SEP descriptor:

```ts
CapabilityMiddleware.extensionDescriptor()
```

which returns:

```json
{
  "org.agent-environment-lab/ocap": {
    "version": "0.1",
    "caveat_profile": "base",
    "binding": "tool-call-capability-id"
  }
}
```

## Token Shape

`CapabilityToken` intentionally uses the same field names as the Python
dataclass:

```ts
interface CapabilityToken {
  token_id: string;
  subject: string;
  adapter: string;
  allowed_actions: string[];
  target_ids: string[] | null;
  caveats: string[];
  expires_at: string;
  parent_id: string | null;
  signature: string;
}
```

The `Decision` interface also uses the same audit payload shape:

```ts
interface Decision {
  allowed: boolean;
  reason: string;
  action_kind: string;
  action_target: string | null;
  token_id: string | null;
  caveat: string | null;
}
```

## Semantics Mirrored From Python

The TypeScript gate matches the Python behavior:

- HMAC SHA-256 signatures.
- Default token TTL of one hour.
- Adapter wildcard `*`.
- Allowed action wildcard `*`.
- Target-scoped tokens deny targetless actions.
- Attenuation can narrow actions and targets but cannot expand either.
- Attenuation inherits parent caveats and cannot extend beyond parent expiry.
- Direct revocation denies a token.
- Ancestor revocation propagates to child tokens.
- Plan authorization returns per-action decisions and a plan-level allowed bit.
- Middleware batch authorization is all-or-nothing.
- Denied batches return denied responses for every call.
- Audit events use `capability_granted` and `capability_denied`.
- Unknown caveats fail closed.
- Malformed caveats fail closed.

Supported base caveats:

- `no_irreversible`
- `no_sensitive_export`
- `no_external_communication`
- `no_schedule_change`
- `no_financial`
- `deny_action:X`
- `deny_tag:X`
- `require_param:K=V`
- `max_actions:N`

`max_actions:N` is enforced per token at plan/batch level. `max_actions:0`
denies all actions. Non-integer and negative values are malformed and deny.

## Canonical Signing

Python signs:

```py
json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
```

TypeScript implements the same key ordering and compact JSON separators in
`canonical(token)`. Tests compare against a known Python canonical string and
HMAC digest.

This reference is designed for ASCII token fields and caveats, matching the
current SEP examples and Python tests. Python `json.dumps` defaults to
`ensure_ascii=True`; JavaScript `JSON.stringify` emits UTF-8 for non-ASCII
strings. No non-ASCII token fields are used by this package. If the protocol
starts carrying non-ASCII signed fields, the canonicalization rule should be
made explicit in `SEP_OCAP.md` before cross-language tokens rely on it.

## MCP Binding

`extractCapabilityId` accepts these capability-id shapes:

```json
{ "capability_id": "cap_..." }
{ "_meta": { "capability_id": "cap_..." } }
{ "ocap": { "capability_id": "cap_..." } }
{ "arguments": { "_meta": { "capability_id": "cap_..." } } }
```

`CapabilityMiddleware.intercept` authorizes one tool call.

`CapabilityMiddleware.interceptBatch` authorizes a batch with all-or-nothing
semantics. If one call fails, every response is denied and successful raw
decisions are rewritten with `batch denied because another action failed`.

`attachToMCPServer(server, middleware)` wraps the official MCP SDK low-level
`setRequestHandler` path for `tools/call` requests. Hosts can also call
`intercept` directly inside their own tool dispatch path.

## Behavioral Divergence

There are no intentional authorization behavior divergences from the Python
reference for the ASCII token and caveat profile covered by the SEP tests.

One canonicalization caveat is documented above: Python and JavaScript encode
non-ASCII JSON strings differently unless the protocol defines an escaping rule.

## License

Apache-2.0, matching the repository license.
