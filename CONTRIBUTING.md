# Contributing

This repository is a reference implementation and standards package for an MCP
object-capability extension. Contributions should keep that purpose narrow:
make authority at the tool/action boundary more precise, more testable, or
easier to evaluate against the SEP.

## Development Setup

Use Python 3.13.

On macOS:

```bash
brew install python@3.13
```

From the repository root:

```bash
./verify.sh
```

`verify.sh` is the canonical health check. It runs:

- lab unit tests under `tests/`;
- coding agent eval harness tests under `eval/coding_agent_eval/tests/`;
- `run_capability_enforcement_demo.py`;
- `run_mcp_capability_demo.py`.

The script exits non-zero on failure and prints `all green` on success.

If your Python 3.13 interpreter is not at `/opt/homebrew/bin/python3.13`, set
`PY` explicitly:

```bash
PY="$(command -v python3.13)" ./verify.sh
```

## Review Bar

Every pull request must satisfy:

- `./verify.sh` passes.
- Behavioral changes are locked in by tests.
- Denial behavior remains fail-closed.
- New authority-bearing fields are bound into token integrity checks.
- Audit records remain sufficient to explain why a side effect was granted or
  denied.
- Public docs are updated when semantics change.

Changes that alter `CapabilityGate`, `CapabilityMiddleware`, runtime commit
behavior, token format, caveat semantics, or audit event shape require tests.
Tests should cover both the positive path and the denial path.

## Coding Style

Match the existing code.

- Prefer small dataclasses and explicit return objects.
- Keep authorization decisions readable in test output.
- Avoid ambient global state.
- Keep security-sensitive checks close to the commit boundary.
- Do not add a framework unless the local code already needs it.
- Use standard-library tools when they are enough.
- Keep comments short and useful.

The current reference implementation is intentionally small. Do not hide core
authorization logic behind a large abstraction unless it removes real
complexity and keeps tests clearer.

## Adding a New Caveat

A caveat is part of the security contract. Treat it as a spec change, not only
as a code change.

Required steps:

1. Update `src/agent_environment_lab/capabilities.py`.

   Add caveat parsing and evaluation in the gate. Unknown or malformed caveats
   must continue to fail closed. If the caveat depends on action metadata, make
   the required metadata explicit.

2. Add tests.

   Add tests to `tests/test_capability_gate.py` or a focused new test module.
   Cover:

   - the caveat permits an action that satisfies it;
   - the caveat denies an action that violates it;
   - malformed input denies;
   - interaction with plan-level all-or-nothing behavior if applicable;
   - interaction with attenuation if the caveat is inherited or narrowed.

3. Update `SEP_OCAP.md`.

   Add the caveat to the base profile only if it is intended to be normative.
   Otherwise document it as an implementation extension or experimental
   caveat. Include the exact fail-closed behavior.

4. Update demos only if the caveat changes the public story.

   The demos should remain small and inspectable. Do not add demo complexity
   just to exercise every caveat; tests are the primary conformance surface.

5. Run `./verify.sh`.

## Adding a New Conformance Test

Conformance tests should be written at the semantic boundary, not only against
private implementation details.

Good conformance tests answer one of these questions:

- Can a forged or tampered token authorize an action?
- Can a child token expand parent authority?
- Can a revoked ancestor still authorize a descendant?
- Can a target-scoped token authorize a targetless action?
- Can a plan partially commit after one action is denied?
- Does an MCP-shaped tool call execute after denial?
- Does the audit log prove authorization preceded commit?

Prefer table-style tests only when the denial reason remains readable. A failed
security test should tell the reviewer which property regressed.

If a test is meant to become part of the SEP conformance suite, name the
property in the test function and mention the relevant section of
`SEP_OCAP.md` in a short comment or docstring.

## Proposing SEP Changes

The SEP is the public contract. Changing it requires more care than changing
the reference code.

Open an issue or pull request that includes:

- the current SEP section being changed;
- the proposed normative language;
- whether the change is backward compatible;
- which conformance class is affected: verifier, issuer, attenuator, or more
  than one;
- whether existing tests should change;
- how the change composes with MCP OAuth;
- any new security considerations.

Normative words such as MUST, MUST NOT, SHOULD, SHOULD NOT, and MAY should be
used only when the behavior is testable. If the behavior is not testable yet,
put it under Open Questions or Implementation Notes.

## Documentation Changes

Documentation should be precise enough that an implementer can build against
it. Avoid broad claims such as "secure by default" unless the exact enforced
property is named.

When changing public docs, check for consistency across:

- `README.md`;
- `SEP_OCAP.md`;
- `THREAT_MODEL.md`;
- `COMPATIBILITY_OAUTH.md`;
- `SECURITY.md`;
- `CHANGELOG.md`.

If a document cites a property, make sure the implementation and tests still
support it.

## Security-Sensitive Work

Do not open a public pull request that contains an uncoordinated exploit for a
live bypass. Use `SECURITY.md` first.

Security-sensitive changes should include denial tests and, where possible, an
audit assertion. A fix that blocks an exploit but leaves no explainable audit
trace is incomplete for this project.

## Pull Request Checklist

Before requesting review:

- Run `./verify.sh`.
- Add tests for behavioral changes.
- Update `SEP_OCAP.md` for normative semantics.
- Update `THREAT_MODEL.md` when the trust boundary or residual risk changes.
- Update `COMPATIBILITY_OAUTH.md` if OAuth interaction changes.
- Keep unrelated formatting or metadata churn out of the diff.
- Include the relevant verification output in the PR description.

## Release Notes

User-visible or standards-visible changes should update `CHANGELOG.md` under
an Unreleased section. Include one-line entries for:

- added caveats;
- changed caveat semantics;
- token format changes;
- middleware binding changes;
- audit schema changes;
- demo changes;
- conformance test additions.

## License

By contributing, you agree that your contribution is provided under the
Apache License, Version 2.0, unless a different license is explicitly agreed in
writing by the maintainers.
