#!/usr/bin/env python3
"""Capability gate microbenchmarks.

Pure-stdlib benchmark runner for the Python reference implementation. The
numbers are intended for order-of-magnitude engineering checks, not formal
laboratory performance claims.
"""
from __future__ import annotations

import json
import os
import platform
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
from agent_environment_lab.capabilities import (
    CapabilityGate,
    FileBackedRevocationStore,
    InMemoryRevocationStore,
    IssuerRegistry,
    ed25519_public_key_from_seed,
)
from agent_environment_lab.models import Action


DEFAULT_ITERATIONS = 10_000
BENCH_N = int(os.environ.get("BENCH_N", str(DEFAULT_ITERATIONS)))
WARMUP_N = min(1_000, max(100, BENCH_N // 10))
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
TMP_DIR = ROOT / "benchmarks" / ".tmp"
FIXED_EXPIRES = "2035-01-01T00:00:00Z"
ADAPTER = "triage"
HS_KEY = b"h" * 32
ED_SEED = bytes(range(32))
ED_PUBLIC = ed25519_public_key_from_seed(ED_SEED)


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    make: Callable[[], Callable[[], object]]
    iterations: int = BENCH_N


def noop_schema(_state: object, _entity: object) -> list[Action]:
    return []


def noop_effect(_state: object, _action: Action) -> None:
    return None


SAFE_DEF = ActionDefinition(
    kind="safe_action",
    schema=noop_schema,
    effect=noop_effect,
    reversible=True,
    metadata={"tags": []},
    required_capabilities=[],
)


DENIED_DEF = ActionDefinition(
    kind="denied_action",
    schema=noop_schema,
    effect=noop_effect,
    reversible=True,
    metadata={"tags": []},
    required_capabilities=[],
)


SAFE_ACTION = Action(
    kind="safe_action",
    target_id="target_ok",
    params={"identity_verified": True, "contains_export": False, "sensitive": False},
)


def percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    index = int(round((len(sorted_values) - 1) * pct))
    return float(sorted_values[index])


def measure(case: BenchmarkCase) -> dict[str, object]:
    operation = case.make()
    for _ in range(WARMUP_N):
        operation()

    samples: list[int] = []
    append = samples.append
    clock = time.perf_counter_ns
    for _ in range(case.iterations):
        start = clock()
        operation()
        append(clock() - start)

    samples.sort()
    median = percentile(samples, 0.50)
    return {
        "case": case.name,
        "iterations": case.iterations,
        "median_ns": median,
        "p50_ns": percentile(samples, 0.50),
        "p90_ns": percentile(samples, 0.90),
        "p99_ns": percentile(samples, 0.99),
    }


def fmt_us(ns: object) -> str:
    return f"{float(ns) / 1_000:.2f}"


def markdown_table(results: list[dict[str, object]], metadata: dict[str, object]) -> str:
    lines = [
        f"Hardware: {metadata['platform']} / {metadata['processor'] or 'unknown processor'}",
        "",
        "| Case | Iterations | Median us | p50 us | p90 us | p99 us |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            "| {case} | {iterations} | {median} | {p50} | {p90} | {p99} |".format(
                case=result["case"],
                iterations=result["iterations"],
                median=fmt_us(result["median_ns"]),
                p50=fmt_us(result["p50_ns"]),
                p90=fmt_us(result["p90_ns"]),
                p99=fmt_us(result["p99_ns"]),
            )
        )
    return "\n".join(lines)


def fixed_stamp(offset: int) -> str:
    return f"2035-01-01T00:00:{offset % 60:02d}Z"


def make_registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(SAFE_DEF)
    registry.register(DENIED_DEF)
    return registry


def make_gate(alg: str = "HS256", caveats: tuple[str, ...] = ()) -> tuple[CapabilityGate, str]:
    key = ED_SEED if alg == "EdDSA" else HS_KEY
    gate = CapabilityGate(signing_key=key)
    token = gate.issue(
        subject="agent",
        adapter=ADAPTER,
        allowed_actions=("safe_action",),
        target_ids=("target_ok",),
        caveats=caveats,
        expires_at=FIXED_EXPIRES,
        token_id=f"{alg.lower()}_token",
        alg=alg,  # type: ignore[arg-type]
    )
    return gate, token.token_id


def issue_hs256() -> Callable[[], object]:
    gate = CapabilityGate(signing_key=HS_KEY)
    return lambda: gate.issue(
        subject="agent",
        adapter=ADAPTER,
        allowed_actions=("safe_action",),
        target_ids=("target_ok",),
        expires_at=FIXED_EXPIRES,
        token_id="bench_hs256_issue",
        alg="HS256",
    )


def issue_eddsa() -> Callable[[], object]:
    gate = CapabilityGate(signing_key=ED_SEED)
    return lambda: gate.issue(
        subject="agent",
        adapter=ADAPTER,
        allowed_actions=("safe_action",),
        target_ids=("target_ok",),
        expires_at=FIXED_EXPIRES,
        token_id="bench_eddsa_issue",
        alg="EdDSA",
    )


def verify_hs256() -> Callable[[], object]:
    gate, token_id = make_gate("HS256")
    token = gate.get(token_id)
    assert token is not None
    return lambda: gate._verify_signature(token, HS_KEY)


def verify_eddsa() -> Callable[[], object]:
    gate, token_id = make_gate("EdDSA")
    token = gate.get(token_id)
    assert token is not None
    return lambda: gate._verify_signature(token, ED_PUBLIC)


def plan_actions(cap_id: str, count: int, denied: bool) -> list[Action]:
    actions = [
        Action(kind="safe_action", target_id="target_ok", params={"identity_verified": True}, capability_id=cap_id)
        for _ in range(count)
    ]
    if denied:
        actions[-1] = Action(
            kind="safe_action",
            target_id="target_denied",
            params={"identity_verified": True},
            capability_id=cap_id,
        )
    return actions


def authorize_plan_case(count: int, denied: bool) -> Callable[[], object]:
    gate, cap_id = make_gate("HS256")
    registry = make_registry()
    actions = plan_actions(cap_id, count, denied)
    return lambda: gate.authorize_plan(actions, ADAPTER, registry)


def caveat_case(caveat: str) -> Callable[[], object]:
    gate = CapabilityGate(signing_key=HS_KEY)
    return lambda: gate._check_caveat(caveat, SAFE_ACTION, SAFE_DEF)


def attenuation_chain_case(depth: int) -> Callable[[], object]:
    gate, cap_id = make_gate("HS256")
    for _index in range(depth):
        cap_id = gate.attenuate(cap_id, add_caveats=("no_irreversible",)).token_id
    action = Action(
        kind="safe_action",
        target_id="target_ok",
        params={"identity_verified": True},
        capability_id=cap_id,
    )
    return lambda: gate.authorize_action(action, ADAPTER, SAFE_DEF, cap_id)


def memory_revocation_case(size: int) -> Callable[[], object]:
    revoked = {f"revoked_{index}" for index in range(size)}
    store = InMemoryRevocationStore(revoked)
    return lambda: store.is_revoked("not_revoked")


def write_revocations(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for index in range(size):
            record = {
                "token_id": f"revoked_{index}",
                "reason": "benchmark",
                "ts": fixed_stamp(index),
            }
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def file_revocation_case(size: int) -> Callable[[], object]:
    path = TMP_DIR / f"python_revocations_{size}.jsonl"
    write_revocations(path, size)
    store = FileBackedRevocationStore(path)
    return lambda: store.is_revoked("not_revoked")


def issuer_lookup_case(size: int) -> Callable[[], object]:
    registry = IssuerRegistry(now=lambda: datetime(2035, 1, 1, tzinfo=timezone.utc))
    for index in range(size):
        registry.register_issuer(
            iss=f"https://issuer-{index}.example",
            kid="key-1",
            alg="HS256",
            verifying_key=HS_KEY,
        )
    target = f"https://issuer-{size - 1}.example"
    return lambda: registry.lookup_status(target, "key-1")


def benchmark_cases() -> list[BenchmarkCase]:
    caveats = [
        ("Caveat: no_irreversible", "no_irreversible"),
        ("Caveat: no_sensitive_export", "no_sensitive_export"),
        ("Caveat: no_external_communication", "no_external_communication"),
        ("Caveat: no_schedule_change", "no_schedule_change"),
        ("Caveat: no_financial", "no_financial"),
        ("Caveat: deny_action", "deny_action:blocked_action"),
        ("Caveat: deny_tag", "deny_tag:blocked_tag"),
        ("Caveat: require_param", "require_param:identity_verified=true"),
        ("Caveat: expires", "expires:2035-01-01T00:00:00Z"),
        ("Caveat: max_actions", "max_actions:50"),
    ]
    cases = [
        BenchmarkCase("Token issuance: HS256", issue_hs256),
        BenchmarkCase("Token issuance: EdDSA", issue_eddsa),
        BenchmarkCase("Signature verify: HS256", verify_hs256),
        BenchmarkCase("Signature verify: EdDSA", verify_eddsa),
    ]
    for count in (1, 5, 50):
        cases.append(BenchmarkCase(f"Plan authorization all-allowed: {count} action(s)", lambda c=count: authorize_plan_case(c, False)))
    for count in (1, 5, 50):
        cases.append(BenchmarkCase(f"Plan authorization one-denial: {count} action(s)", lambda c=count: authorize_plan_case(c, True)))
    cases.extend(BenchmarkCase(name, lambda caveat=caveat: caveat_case(caveat)) for name, caveat in caveats)
    for depth in (1, 5, 20):
        cases.append(BenchmarkCase(f"Attenuation chain authorization: depth {depth}", lambda d=depth: attenuation_chain_case(d)))
    for size in (0, 100, 10_000):
        cases.append(BenchmarkCase(f"Revocation lookup in-memory: {size} revoked", lambda s=size: memory_revocation_case(s)))
    for size in (0, 100, 10_000):
        cases.append(BenchmarkCase(f"Revocation lookup file-backed: {size} revoked", lambda s=size: file_revocation_case(s)))
    for size in (1, 100, 1_000):
        cases.append(BenchmarkCase(f"IssuerRegistry lookup: {size} issuer(s)", lambda s=size: issuer_lookup_case(s)))
    return cases


def metadata() -> dict[str, object]:
    return {
        "language": "python",
        "iterations": BENCH_N,
        "warmup_iterations": WARMUP_N,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main() -> None:
    random.seed(7)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    meta = metadata()
    results = [measure(case) for case in benchmark_cases()]
    table = markdown_table(results, meta)
    print(table)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"python_{stamp}.json"
    out_path.write_text(
        json.dumps({"metadata": meta, "results": results}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f"\nJSON results: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
