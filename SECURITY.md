# Security Policy

This project is a reference implementation of object-capability semantics at an
agent tool/action boundary. Please report suspected bypasses privately before
opening a public issue or pull request.

## Reporting a Vulnerability

Send reports to:

```text
security@agent-environment-lab.example
```

GPG key:

```text
TODO: publish maintainer security key fingerprint before first public release.
```

Until a real key is published, do not send exploit details that require
confidentiality over unencrypted email. Send a short contact note and request a
secure channel.

Include:

- affected commit hash;
- affected file or component;
- exact reproduction steps;
- expected denial behavior;
- observed behavior;
- whether `./verify.sh` passes;
- any logs or audit events needed to understand the issue;
- whether the issue is public anywhere else.

## Response Commitment

Maintainers will try to acknowledge new reports within 3 business days.

For confirmed vulnerabilities, maintainers will aim to provide:

- initial severity assessment within 7 business days;
- a remediation plan or status update within 14 business days;
- coordinated disclosure timing appropriate to severity and exploitability.

These are response commitments for a small open-source project, not a service
level agreement.

## In Scope

Reports are in scope when they affect the capability boundary implemented or
specified by this repository.

Examples:

- `CapabilityGate` authorizes an action outside token authority.
- Token tampering preserves authorization.
- Unknown or malformed caveats fail open.
- A child token expands parent authority.
- Revocation does not deny a token or descendant.
- A target-scoped token authorizes a targetless or wrong-target action.
- A denied plan partially commits.
- `CapabilityMiddleware` executes or permits a denied MCP-shaped tool call.
- Audit events claim a grant or denial inconsistent with actual commit order.
- Capability identifiers, signatures, or payloads are exposed in a way that
  creates reusable authority inside the reference runtime.

Relevant files include:

- `src/agent_environment_lab/capabilities.py`;
- `src/agent_environment_lab/mcp_middleware.py`;
- `src/agent_environment_lab/runtime.py`;
- `src/agent_environment_lab/event_store.py`;
- `src/agent_environment_lab/models.py`;
- `src/agent_environment_lab/action_def.py`;
- `run_capability_enforcement_demo.py`;
- `run_mcp_capability_demo.py`;
- the tests that define conformance behavior.

## Out of Scope

The following are generally out of scope for this repository's vulnerability
process:

- host operating system compromise;
- local filesystem permissions outside the reference runtime;
- cloud infrastructure or CI provider compromise;
- downstream deployments that changed the gate or middleware semantics;
- production key custody failures in systems not operated by this project;
- denial of service against public hosting;
- social engineering;
- generic prompt injection that does not bypass the capability boundary;
- vulnerabilities in unrelated vendored dependencies or demo-only third-party
  fixtures unless they create a capability-boundary bypass.

If an out-of-scope issue demonstrates a concrete bypass of the capability gate,
report it anyway and explain the connection.

## Safe Harbor

Good-faith security research is welcome when it is limited to this repository
or systems you control.

The project will not pursue legal action or public retaliation for research
that:

- avoids privacy violations and data destruction;
- does not access, modify, or exfiltrate data that is not yours;
- does not degrade services for other users;
- gives maintainers a reasonable opportunity to fix before public disclosure;
- reports bypasses through the private process above;
- stays within the scope described in this policy.

Safe harbor does not authorize testing against third-party deployments,
production MCP servers, cloud accounts, or systems that you do not own or have
permission to test.

## Public Disclosure

After a fix is available, the public advisory should describe:

- the violated security property;
- affected versions or commits;
- impact;
- remediation;
- tests added;
- any remaining limitations.

Avoid publishing reusable exploit details before users have had a reasonable
chance to update.
