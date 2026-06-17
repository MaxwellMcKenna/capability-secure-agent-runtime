# Capability Benchmarks

This directory contains deterministic-as-possible microbenchmarks for the
reference capability gate. They use only the Python standard library or Node
built-ins plus the project source. No network access or package installation is
required.

## How to Run

Run the Python suite from the repository root:

```bash
PYTHONPATH=src python3 benchmarks/bench_capabilities.py
```

Run the TypeScript suite from the TypeScript package directory:

```bash
cd typescript && npx tsx benchmarks/bench_capabilities.ts
```

Some restricted sandboxes block the IPC pipe that `npx tsx` opens. In that
case, use the equivalent loader form:

```bash
cd typescript && node --import tsx benchmarks/bench_capabilities.ts
```

Each suite prints a Markdown table and writes JSON results under
`benchmarks/results/` for that language:

- Python: `benchmarks/results/python_<timestamp>.json`
- TypeScript: `typescript/benchmarks/results/typescript_<timestamp>.json`

By default each case runs 10,000 measured iterations after warmup. For local
smoke checks, set `BENCH_N=1000`. `verify.sh` uses that short mode only when
`BENCH=1` is set.

## Cases

Token issuance measures minting a capability, canonicalizing the authority
fields, and signing the payload. This predicts issuer cost for agents that
create per-task or per-sub-agent grants.

Signature verification measures only the signature check. This is the number to
quote when asking whether HMAC or Ed25519 verification is small enough to run at
every tool boundary.

Plan authorization measures end-to-end authorization for 1, 5, and 50 actions.
The all-allowed path predicts normal agent plans. The one-denial path predicts
prompt-injection or policy-failure handling where the whole plan must fail
closed.

Caveat evaluation isolates each base caveat kind:
`no_irreversible`, `no_sensitive_export`, `no_external_communication`,
`no_schedule_change`, `no_financial`, `deny_action`, `deny_tag`,
`require_param`, `expires`, and `max_actions`. These predict the incremental
cost of adding semantic restrictions to otherwise valid tokens.

Attenuation chain authorization measures parent-chain depth 1, 5, and 20. This
predicts delegated workflows where a root user grant is narrowed by a planner,
then by one or more sub-agents.

Revocation lookup measures in-memory and file-backed stores with 0, 100, and
10,000 revoked token IDs. This predicts the steady-state cost of checking
whether a token was killed after issuance.

IssuerRegistry lookup measures trust-store lookup with 1, 100, and 1,000
registered issuers. This predicts distributed verification deployments where
verifiers hold public keys or shared secrets for multiple issuers.

## Rough Sanity Checks

These are order-of-magnitude expectations, not assertions. Hardware, thermal
state, Python/Node versions, and filesystem behavior all move the numbers.

| Case | M-series rough expectation |
| --- | ---: |
| HS256 signature verify | < 5 us |
| EdDSA signature verify | < 100 us |
| HS256 token issuance | < 15 us |
| EdDSA token issuance | < 100 us |
| 1-action all-allowed plan | < 25 us |
| 5-action all-allowed plan | < 100 us |
| 50-action all-allowed plan | < 1 ms |
| Caveat evaluation | < 2 us |
| In-memory revocation lookup | < 1 us |
| File-backed revocation lookup | implementation-dependent |
| IssuerRegistry lookup | < 2 us |

File-backed revocation differs sharply between languages today: Python reloads
the JSONL file on every lookup, while TypeScript keeps the opened store in
memory after `open()`. Treat the file-backed rows as implementation-specific
signals, not cross-language algorithm comparisons.

## How to Interpret the Numbers

Capability checks sit in the tool-call budget. If an agent makes 10 tool calls
per second and the product budget leaves 10 ms total for authorization, each
call can spend about 1 ms on capability enforcement before it becomes visible.

For typical MCP tool calls that cross process, network, database, or model
boundaries, microsecond-scale checks are usually below the noise floor. The
important regression signal is not whether a caveat costs 0.2 us or 0.5 us; it
is whether a normal 1-action authorization remains far below 1 ms.

Use p99 for production planning. Median shows the core algorithmic cost, but p99
is closer to the latency a user-facing system must budget.

Compare rows within the same run. Cross-machine comparisons are useful only when
the hardware, OS, runtime versions, and power state are recorded.

The JSON output is better for graphs and release comparisons. The Markdown table
is meant for quick review and for copying measured rows into the SEP or public
post draft.
