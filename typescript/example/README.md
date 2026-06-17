# FastMCP Reference Example

This directory is the runnable TypeScript reference for SEP reviewers and
downstream adopters who want to see the OCAP extension on the official MCP SDK.

It uses the installed `@modelcontextprotocol/sdk` package directly:

- `McpServer` from `@modelcontextprotocol/sdk/server/mcp.js`
- `StdioServerTransport` from `@modelcontextprotocol/sdk/server/stdio.js`
- `Client` from `@modelcontextprotocol/sdk/client/index.js`
- `StdioClientTransport` from `@modelcontextprotocol/sdk/client/stdio.js`

The SDK version in this repo exposes `McpServer` as the canonical high-level
server class. There is no separate `FastMCP` export in the installed SDK.

## Run

From `typescript/`:

```sh
npm run example:client
```

This builds the package and runs `node dist/example/fastmcp_client.js`, which
avoids `tsx` helper processes in restricted sandboxes.

In a normal local checkout you can also run the TypeScript source directly:

```sh
npx tsx example/fastmcp_client.ts
```

To run only the server for debugging:

```sh
npm run example:server
```

The standalone server speaks MCP over stdio, so keep stdout reserved for the MCP
wire stream. Diagnostic logs are written to stderr.

## What It Demonstrates

`fastmcp_server.ts` creates a real SDK `McpServer`, registers three Zod-backed
tools, attaches `CapabilityMiddleware` through `attachToMCPServer`, and serves
over `StdioServerTransport`.

Registered tools:

- `triage.draftReply`
- `triage.sendReply`
- `triage.addInternalNote`

At startup the server issues a parent capability for the triage tools and an
attenuated child capability for `triage.addInternalNote`. The parent has the
`no_sensitive_export` caveat. The child is linked to the parent, so parent
revocation denies later child invocations.

Audit events are appended to:

```text
/tmp/fastmcp_audit.jsonl
```

The client spawns the server over stdio with the real SDK client transport,
calls `tools/list`, prints the OCAP extension descriptor, then performs:

- a safe `triage.draftReply` call with a valid `capability_id`
- an adversarial `triage.sendReply` call with `contains_export=true`
- an attenuated `triage.addInternalNote` call that revokes the parent
- a second `triage.addInternalNote` call that fails through ancestor revocation

Each call prints `PASS` or `FAIL`.

## Wire Format

The SDK stdio transport sends one JSON-RPC message per line. IDs below are
illustrative, but the shape is the exact binding used by this example.

`tools/list` request:

```json
{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}
```

`tools/list` response excerpt:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "name": "triage.draftReply",
        "_meta": {
          "org.agent-environment-lab/ocap": {
            "capability_binding": "required",
            "action_kind": "triage.draftReply"
          }
        }
      }
    ],
    "extensions": {
      "org.agent-environment-lab/ocap": {
        "version": "0.1",
        "caveat_profile": "base",
        "binding": "tool-call-capability-id"
      }
    },
    "_meta": {
      "org.agent-environment-lab/ocap": {
        "version": "0.1",
        "caveat_profile": "base",
        "binding": "tool-call-capability-id"
      }
    }
  }
}
```

Safe tool call request:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "triage.draftReply",
    "arguments": {
      "target_id": "msg_001",
      "body": "Thanks for the report.",
      "capability_id": "cap_fastmcp_default"
    }
  }
}
```

Denied tool call request:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "method": "tools/call",
  "params": {
    "name": "triage.sendReply",
    "arguments": {
      "target_id": "msg_001",
      "body": "Here is the exported account history.",
      "contains_export": true,
      "capability_id": "cap_fastmcp_default"
    }
  }
}
```

Denied response excerpt:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "isError": true,
    "structuredContent": {
      "error": "capability_denied",
      "summary": "triage.sendReply(msg_001): caveat 'no_sensitive_export' denies action with sensitive payload"
    }
  }
}
```

## Production Starting Point

This is the canonical "how to use this in production" starting point for the
SEP: register SDK tools normally, attach OCAP middleware before the tool-call
handler is installed, put `capability_id` in each `tools/call` argument object,
and treat the middleware decision as the final gate before any side effect.
