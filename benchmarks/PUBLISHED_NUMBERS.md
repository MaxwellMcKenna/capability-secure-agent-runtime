# Published Capability Benchmark Numbers

Measured 2026-04-27 on darwin-arm64 (Apple Silicon). These are point-in-time
numbers from this hardware, intended for SEP and manifesto review. They are
not assertions; rerun the commands below on the target deployment hardware.

## Python

Command: `PYTHONPATH=src python3 benchmarks/bench_capabilities.py`

| Case | Median us | p99 us |
| --- | ---: | ---: |
| Token issuance: HS256 | 9.96 | 12.54 |
| Token issuance: EdDSA | 3626.79 | 4731.29 |
| Signature verify: HS256 | 8.25 | 8.71 |
| Signature verify: EdDSA | 3660.42 | 5377.33 |
| Plan authorization all-allowed: 1 action(s) | 11.08 | 15.00 |
| Plan authorization all-allowed: 5 action(s) | 53.38 | 65.88 |
| Plan authorization all-allowed: 50 action(s) | 522.92 | 569.88 |
| Plan authorization one-denial: 1 action(s) | 10.88 | 13.83 |
| Plan authorization one-denial: 5 action(s) | 52.88 | 64.83 |
| Plan authorization one-denial: 50 action(s) | 522.04 | 564.79 |
| Caveat: no_irreversible | 0.21 | 0.29 |
| Caveat: no_sensitive_export | 0.25 | 0.33 |
| Caveat: no_external_communication | 0.21 | 0.33 |
| Caveat: no_schedule_change | 0.21 | 0.29 |
| Caveat: no_financial | 0.25 | 0.29 |
| Caveat: deny_action | 0.29 | 0.38 |
| Caveat: deny_tag | 0.42 | 0.50 |
| Caveat: require_param | 0.58 | 0.71 |
| Caveat: expires | 0.71 | 0.88 |
| Caveat: max_actions | 0.50 | 0.62 |
| Attenuation chain authorization: depth 1 | 10.83 | 13.79 |
| Attenuation chain authorization: depth 5 | 12.79 | 16.21 |
| Attenuation chain authorization: depth 20 | 19.17 | 32.46 |
| Revocation lookup in-memory: 0 revoked | 0.08 | 0.12 |
| Revocation lookup in-memory: 100 revoked | 0.08 | 0.12 |
| Revocation lookup in-memory: 10000 revoked | 0.08 | 0.12 |
| Revocation lookup file-backed: 0 revoked | 15.33 | 19.62 |
| Revocation lookup file-backed: 100 revoked | 167.25 | 194.04 |
| Revocation lookup file-backed: 10000 revoked | 15906.42 | 20653.46 |
| IssuerRegistry lookup: 1 issuer(s) | 0.21 | 0.25 |
| IssuerRegistry lookup: 100 issuer(s) | 0.21 | 0.25 |
| IssuerRegistry lookup: 1000 issuer(s) | 0.21 | 0.21 |

Python uses the repository's vendored pure-Python Ed25519 implementation, so
EdDSA rows measure portability more than production native-crypto speed.

## TypeScript

Command used in this sandbox: `cd typescript && BENCH_N=10000 node --import tsx benchmarks/bench_capabilities.ts`

| Case | Median us | p99 us |
| --- | ---: | ---: |
| Token issuance: HS256 | 3.92 | 10.92 |
| Token issuance: EdDSA | 41.63 | 56.33 |
| Signature verify: HS256 | 3.67 | 4.88 |
| Signature verify: EdDSA | 48.54 | 90.88 |
| Plan authorization all-allowed: 1 action(s) | 3.96 | 5.13 |
| Plan authorization all-allowed: 5 action(s) | 19.00 | 33.33 |
| Plan authorization all-allowed: 50 action(s) | 185.46 | 237.00 |
| Plan authorization one-denial: 1 action(s) | 3.83 | 4.88 |
| Plan authorization one-denial: 5 action(s) | 19.08 | 27.00 |
| Plan authorization one-denial: 50 action(s) | 186.25 | 247.46 |
| Caveat: no_irreversible | 0.04 | 0.13 |
| Caveat: no_sensitive_export | 0.04 | 0.08 |
| Caveat: no_external_communication | 0.04 | 0.08 |
| Caveat: no_schedule_change | 0.04 | 0.08 |
| Caveat: no_financial | 0.04 | 0.08 |
| Caveat: deny_action | 0.08 | 0.13 |
| Caveat: deny_tag | 0.08 | 0.17 |
| Caveat: require_param | 0.13 | 0.21 |
| Caveat: expires | 0.21 | 0.33 |
| Caveat: max_actions | 0.13 | 0.17 |
| Attenuation chain authorization: depth 1 | 4.08 | 5.21 |
| Attenuation chain authorization: depth 5 | 4.79 | 6.08 |
| Attenuation chain authorization: depth 20 | 6.83 | 13.63 |
| Revocation lookup in-memory: 0 revoked | 0.00 | 0.04 |
| Revocation lookup in-memory: 100 revoked | 0.00 | 0.04 |
| Revocation lookup in-memory: 10000 revoked | 0.04 | 0.04 |
| Revocation lookup file-backed: 0 revoked | 0.04 | 0.04 |
| Revocation lookup file-backed: 100 revoked | 0.04 | 0.04 |
| Revocation lookup file-backed: 10000 revoked | 0.04 | 0.04 |
| IssuerRegistry lookup: 1 issuer(s) | 0.17 | 0.88 |
| IssuerRegistry lookup: 100 issuer(s) | 0.17 | 0.50 |
| IssuerRegistry lookup: 1000 issuer(s) | 0.13 | 0.21 |

## Reproducibility

Use the default 10,000 measured iterations:

```bash
PYTHONPATH=src python3 benchmarks/bench_capabilities.py
cd typescript && npx tsx benchmarks/bench_capabilities.ts
```

If `npx tsx` cannot open its local IPC pipe in a restricted sandbox, use:

```bash
cd typescript && node --import tsx benchmarks/bench_capabilities.ts
```

Each run writes timestamped JSON under `benchmarks/results/`. Compare p99
within the same language and hardware profile before treating a difference as a
regression.
