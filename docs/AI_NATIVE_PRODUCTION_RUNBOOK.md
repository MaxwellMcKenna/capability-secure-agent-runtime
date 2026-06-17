# AI-Native Production Runbook

## Overview

This runbook documents the operational procedures for deploying, managing, and troubleshooting the AI-native substrate in production environments. It covers local (single-node), team (multi-node), and private mesh (federated) deployment scenarios.

The AI-native substrate provides primitives for intent-driven computation, state capsules, capability-based security, agent communication, contract execution, and causal event logging. This runbook focuses on making the system deployable and operable outside the lab.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Service Management](#service-management)
5. [Backup and Restore](#backup-and-restore)
6. [Monitoring and Observability](#monitoring-and-observability)
7. [Key Management and Rotation](#key-management-and-rotation)
8. [Enterprise Policy Management](#enterprise-policy-management)
9. [Upgrade Safety](#upgrade-safety)
10. [Compliance Exports](#compliance-exports)
11. [Performance Benchmarks](#performance-benchmarks)
12. [Troubleshooting](#troubleshooting)
13. [Disaster Recovery](#disaster-recovery)

---

## Architecture Overview

The AI-native substrate consists of the following core components:

- **AIDaemon**: Central daemon that composes all stores (intents, capsules, wallet, contracts, instruments, ledger, namespace).
- **IntentCellStore**: Persistent store for intent cells (durable goals).
- **StateCapsuleStore**: Store for transferable work state capsules.
- **CapabilityWallet**: Capability-based authorization store.
- **ContractStore**: Contract state machine store.
- **InstrumentRegistry**: Registry for executable instruments.
- **CausalLedger**: Append-only causal event log.
- **NamespaceCatalog**: Logical path namespace.
- **PeerRegistry**: Peer discovery and agent cards.
- **MeshRouter**: Capability/reputation/cost-based routing.
- **ReputationLedger**: Agent reputation tracking.
- **AgentMarket**: Fake-credit market for capabilities.
- **EscrowLedger**: Escrow for contracts and market bids.
- **DisputeResolver**: Verifier-backed dispute resolution.
- **Supervisor**: Actor-style worker supervisor.
- **VerifierMesh**: Registry and runner for verifiers.
- **ConstraintField**: Commit policy constraints.
- **CommitProtocol**: Gated commit protocol.
- **AttentionScheduler**: Human and model work queues.
- **CommandSandbox**: Capability-gated command execution.
- **KeyManagementStore**: Cryptographic key lifecycle management.
- **EnterprisePolicyEngine**: Organizational policy templates.
- **ObservabilityFacade**: Metrics, logs, traces, health checks.
- **BackupEngine/RestoreEngine**: Backup and restore for all stores.
- **UpgradeSafetyManager**: Preflight checks, migrations, rollback.
- **ComplianceExports**: Authority, events, proofs, contracts, lineage exports.

### Deployment Scenarios

| Scenario | Description | Key Components |
|----------|-------------|----------------|
| **Local** | Single-node deployment for development or personal use | AIDaemon, all stores, local HTTP API |
| **Team** | Multi-node deployment with shared stores and peer discovery | AIDaemon per node, PeerRegistry, MeshRouter, shared database |
| **Private Mesh** | Federated deployment across trust boundaries | FederationNode, PeerRegistry, MeshRouter, EscrowLedger, DisputeResolver |

---

## Installation

### Prerequisites

- Python 3.10 or later
- SQLite 3.31+ (for WAL mode support)
- Linux (systemd) or macOS (launchd) for service management
- At least 512 MB RAM (local), 2 GB RAM (team/mesh)
- At least 1 GB disk space for stores

### Install from Source

```bash
# Clone the repository
git clone https://github.com/agent-environment-lab/ai-native.git
cd ai-native

# Install the package
pip install -e .

# Verify installation
python -c "from agent_environment_lab.ai_native import AIDaemon; print('OK')"
```

### Install from Wheel

```bash
pip install agent-environment-lab-*.whl
```

### Verify Installation

```bash
# Run the test suite
./verify.sh

# Or run specific tests
python -m pytest tests/test_ai_native_production_runbook.py -v
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AI_NATIVE_HOME` | `~/.ai-native` | Root directory for all data |
| `AI_NATIVE_LOG_LEVEL` | `info` | Log level (debug, info, warn, error) |
| `AI_NATIVE_LOG_FILE` | (none) | Path to log file |
| `AI_NATIVE_EXPORT_DIR` | `{AI_NATIVE_HOME}/exports` | Export directory |
| `AI_NATIVE_BACKUP_DIR` | `{AI_NATIVE_HOME}/backups` | Backup directory |
| `AI_NATIVE_SERVICE_MANAGER` | auto-detect | `systemd` or `launchd` |
| `AI_NATIVE_HTTP_HOST` | `127.0.0.1` | HTTP API bind address |
| `AI_NATIVE_HTTP_PORT` | `0` (random) | HTTP API port |
| `AI_NATIVE_SIGNING_KEY` | (auto-generated) | Hex-encoded signing key |

### Configuration File

Create `{AI_NATIVE_HOME}/config.yaml`:

```yaml
daemon:
  host: "127.0.0.1"
  port: 8080
  data_dir: "/var/lib/ai-native/data"
  log_level: "info"

stores:
  intents: "intents.sqlite"
  capsules: "capsules.sqlite"
  wallet: "wallet.sqlite"
  contracts: "contracts.sqlite"
  instruments: "instruments.sqlite"
  ledger: "ledger.sqlite"
  namespace: "namespace.sqlite"

backup:
  enabled: true
  interval_hours: 24
  retention_days: 30
  output_dir: "/var/lib/ai-native/backups"

monitoring:
  metrics_window_seconds: 60
  log_buffer_size: 1000
  trace_buffer_size: 500
  health_check_interval_seconds: 30

key_management:
  rotation_interval_days: 90
  backup_required: true
  recovery_key_path: "/etc/ai-native/recovery.key"

enterprise_policy:
  enabled: true
  default_pack: "Default Enterprise Policy Pack"
  audit_level: "full"
```

---

## Service Management

### Using systemd (Linux)

#### Install Service

```bash
# Generate and install the systemd unit file
python -c "
from agent_environment_lab.ai_native.service_management import generate_example_systemd_unit
unit = generate_example_systemd_unit()
with open('/etc/systemd/system/ai-native-daemon.service', 'w') as f:
    f.write(unit)
"

# Reload systemd and enable the service
systemctl daemon-reload
systemctl enable ai-native-daemon
systemctl start ai-native-daemon
```

#### Lifecycle Commands

```bash
# Start
systemctl start ai-native-daemon

# Stop
systemctl stop ai-native-daemon

# Restart
systemctl restart ai-native-daemon

# Status
systemctl status ai-native-daemon

# Enable (start on boot)
systemctl enable ai-native-daemon

# Disable
systemctl disable ai-native-daemon

# View logs
journalctl -u ai-native-daemon -f
```

### Using launchd (macOS)

#### Install Service

```bash
# Generate and install the launchd plist
python -c "
from agent_environment_lab.ai_native.service_management import generate_example_launchd_plist
plist = generate_example_launchd_plist()
with open('/Library/LaunchDaemons/ai-native-daemon.plist', 'w') as f:
    f.write(plist)
"

# Load the service
launchctl load /Library/LaunchDaemons/ai-native-daemon.plist
```

#### Lifecycle Commands

```bash
# Start (load)
launchctl load /Library/LaunchDaemons/ai-native-daemon.plist

# Stop (unload)
launchctl unload /Library/LaunchDaemons/ai-native-daemon.plist

# Restart
launchctl unload /Library/LaunchDaemons/ai-native-daemon.plist && \
launchctl load /Library/LaunchDaemons/ai-native-daemon.plist

# Status
launchctl list ai-native-daemon

# Enable (load with -w)
launchctl load -w /Library/LaunchDaemons/ai-native-daemon.plist

# Disable (unload with -w)
launchctl unload -w /Library/LaunchDaemons/ai-native-daemon.plist
```

### Using the ServiceManager API

```python
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.service_management import ServiceManager

# Create sandbox and manager
sandbox = CommandSandbox(policy=CommandPolicy())
manager = ServiceManager(sandbox, service_manager="systemd")

# Start the daemon
result = manager.start("ai-native-daemon", grant_id="grant-123")
print(f"Success: {result.success}, State: {result.state_before} -> {result.state_after}")

# Check status
status = manager.status("ai-native-daemon")
print(f"Running: {status.success}")

# Stop
manager.stop("ai-native-daemon")
```

---

## Backup and Restore

### Creating Backups

#### Full Backup

```python
from agent_environment_lab.ai_native.backup_restore import create_backup

# Create a full backup
result = create_backup(
    daemon=my_daemon,
    output_dir="/var/lib/ai-native/backups",
    metadata={"reason": "scheduled", "operator": "admin"},
)

if result.success:
    print(f"Backup {result.backup_id} created successfully")
    print(f"Stores: {result.manifest.stores}")
else:
    print(f"Backup failed: {result.error}")
```

#### Single Store Backup

```python
from agent_environment_lab.ai_native.backup_restore import BackupEngine

engine = BackupEngine("/var/lib/ai-native/backups")
result = engine.backup_store("intents", my_daemon.intents)
```

### Listing Backups

```python
from agent_environment_lab.ai_native.backup_restore import list_backups

backups = list_backups("/var/lib/ai-native/backups")
for b in backups:
    print(f"{b['backup_id']}: {b['created_at']} - {b['stores']}")
```

### Verifying Backups

```python
from agent_environment_lab.ai_native.backup_restore import verify_backup

if verify_backup("/var/lib/ai-native/backups/backup-123"):
    print("Backup integrity verified")
else:
    print("Backup integrity check FAILED")
```

### Restoring from Backup

```python
from agent_environment_lab.ai_native.backup_restore import restore_backup

result = restore_backup(
    daemon=my_daemon,
    backup_dir="/var/lib/ai-native/backups/backup-123",
    overwrite=True,
    policy_token="ai://capability/restore-policy",
)

if result.success:
    print(f"Restored {result.records_restored} records across {result.stores_restored}")
else:
    print(f"Restore failed: {result.error}")
```

### Automated Backup Schedule

Add to crontab:

```bash
# Daily backup at 2 AM
0 2 * * * /usr/local/bin/ai-native-backup --output /var/lib/ai-native/backups --retention 30
```

---

## Monitoring and Observability

### Metrics

The `MetricsRegistry` provides counters, gauges, and histograms with sliding windows.

```python
from agent_environment_lab.ai_native.observability import MetricsRegistry

metrics = MetricsRegistry(window_seconds=60)

# Record a counter/histogram point
metrics.record("intents.created", 1.0, tags={"env": "prod"})

# Set a gauge
metrics.set_gauge("active_connections", 42.0, tags={"host": "node-1"})

# Get a snapshot
snap = metrics.snapshot("intents.created")
if snap:
    print(f"Count: {snap.count}, Avg: {snap.avg}, Last: {snap.last}")

# Export as JSON
print(metrics.export_json())
```

### Structured Logging

```python
from agent_environment_lab.ai_native.observability import LogBuffer, LogEntry

logs = LogBuffer(max_size=1000, file_path="/var/log/ai-native/daemon.log")

logs.log(LogEntry(
    level="info",
    message="Intent created",
    module="intent_cell",
    intent_id="intent-123",
    actor_id="agent-1",
    correlation_id="corr-456",
    metadata={"goal": "process data"},
))

# Replay with filters
entries = logs.replay(level="error", module="intent_cell")
```

### Distributed Tracing

```python
from agent_environment_lab.ai_native.observability import TraceBuffer

traces = TraceBuffer(max_size=500)

# Start a trace
trace_id = traces.start_trace()

# Add spans
span_id = traces.start_span(trace_id, "process_intent", tags={"intent_id": "intent-123"})
child_span = traces.start_span(trace_id, "validate", parent_span_id=span_id)

# End spans
traces.end_span(trace_id, child_span, status="ok")
traces.end_span(trace_id, span_id, status="ok")
traces.end_trace(trace_id)
```

### Health Checks

```python
from agent_environment_lab.ai_native.observability import HealthChecker, HealthCheckResult

health = HealthChecker()

def check_database() -> HealthCheckResult:
    try:
        # Check database connectivity
        return HealthCheckResult(name="database", healthy=True, message="Connected")
    except Exception as e:
        return HealthCheckResult(name="database", healthy=False, message=str(e))

health.register("database", check_database)
health.register("disk_space", lambda: HealthCheckResult(
    name="disk_space", healthy=True, message="OK"
))

# Run all checks
results = health.run_all()
for r in results:
    print(f"{r.name}: {'PASS' if r.healthy else 'FAIL'} - {r.message}")

# Quick check
if health.is_healthy():
    print("All systems healthy")
```

### Observability Facade

```python
from agent_environment_lab.ai_native.observability import ObservabilityFacade

obs = ObservabilityFacade(
    metrics_window_seconds=60,
    log_buffer_size=1000,
    log_file_path="/var/log/ai-native/daemon.log",
    trace_buffer_size=500,
    export_dir="/var/lib/ai-native/exports",
)

# Record a metric
obs.record_metric("api.requests", 1.0, tags={"endpoint": "/intent/create"})

# Log an event
obs.log("info", "Intent created", module="api", intent_id="intent-123")

# Start a trace
trace_id = obs.start_trace()
span_id = obs.start_span(trace_id, "handle_request")
obs.end_span(trace_id, span_id)
obs.end_trace(trace_id)

# Register health checks
obs.register_health_check("api", lambda: HealthCheckResult(
    name="api", healthy=True, message="OK"
))

# Export all data
exported = obs.export_all_json()
print(exported["metrics"])
print(exported["logs"])
print(exported["traces"])
print(exported["health"])
```

### Event Export

```python
from agent_environment_lab.ai_native.observability import EventExporter, ExportConfig

exporter = EventExporter("/var/lib/ai-native/exports")

# Export events as JSON
path = exporter.export_events(
    events=my_events,
    filename="events-2025-01-01.json",
    config=ExportConfig(format="json", max_events=10000),
)

# Export as JSONL
path = exporter.export_events(
    events=my_events,
    filename="events-2025-01-01.jsonl",
    config=ExportConfig(format="jsonl"),
)
```

---

## Key Management and Rotation

### Creating Keys

```python
from agent_environment_lab.ai_native.key_management import KeyManagementStore, default_key_policy

store = KeyManagementStore()
policy = default_key_policy()

# Create a signing key
key = store.create_key(
    owner="agent-1",
    purpose="signing",
    policy=policy,
    metadata={"env": "prod"},
)
print(f"Key ID: {key.key_id}")
print(f"Public Key: {key.key_material.public_key.hex()}")
```

### Signing and Verification

```python
# Sign a payload
payload = {"message": "hello", "nonce": 42}
signature = store.sign(key.key_id, payload)
print(f"Signature: {signature}")

# Verify
if store.verify(key.key_id, payload, signature):
    print("Signature valid")
else:
    print("Signature INVALID")
```

### Key Rotation

```python
# Rotate with backup
recovery_key = secrets.token_bytes(32)
new_key, record = store.rotate_key(
    key.key_id,
    reason="scheduled_rotation",
    policy=policy,
    backup_recovery_key=recovery_key,
)
print(f"New Key ID: {new_key.key_id}")
print(f"Rotation Record: {record.rotation_id}")
print(f"Old key valid until: {record.old_key_valid_until}")
```

### Key Revocation

```python
record = store.revoke_key(
    key.key_id,
    reason="key_compromised",
    proof_ref="proof://audit/incident-123",
    authority_ref="ai://principal/security-team",
)
print(f"Revoked at: {record.revoked_at}")
```

### Key Recovery

```python
# Backup
envelope = store.backup_key(key.key_id, recovery_key, ttl_seconds=86400)

# Recover
recovered = store.recover_key(envelope.envelope_id, recovery_key)
print(f"Recovered public key: {recovered.public_key.hex()}")
```

### Audit Log

```python
log = store.audit_log()
for entry in log:
    print(f"{entry['timestamp']} - {entry['action']} - {entry['key_id']}")
```

---

## Enterprise Policy Management

### Creating Policies

```python
from agent_environment_lab.ai_native.enterprise_policy_pack import EnterprisePolicyEngine

engine = EnterprisePolicyEngine(":memory:")

# Data policy
data_policy = engine.add_data_policy(
    name="Confidential Data",
    classification="confidential",
    allowed_actions=frozenset({"read"}),
    denied_actions=frozenset({"export", "delete"}),
    require_encryption=True,
    require_audit=True,
    require_approval_for_export=True,
    max_retention_days=90,
)

# Approval policy
approval_policy = engine.add_approval_policy(
    name="Dual Approval",
    approval_type="dual",
    required_approvers=2,
    approver_roles=frozenset({"manager", "director"}),
    escalation_roles=frozenset({"vp"}),
    escalation_timeout_minutes=1440,
)

# Routing policy
routing_policy = engine.add_routing_policy(
    name="Capability Match",
    strategy="capability_match",
    source_domains=frozenset({"technical"}),
    target_pools=frozenset({"senior-team"}),
    capability_requirements=frozenset({"analyze", "resolve"}),
    min_reputation=0.8,
)

# Audit policy
audit_policy = engine.add_audit_policy(
    name="Full Audit",
    audit_level="full",
    tracked_actions=frozenset({"create", "read", "update", "delete", "export"}),
    retention_days=365,
    alert_on_anomaly=True,
    anomaly_threshold=0.8,
)
```

### Creating a Policy Pack

```python
pack = engine.create_pack(
    name="Production Policy Pack",
    description="Policies for production deployment",
    version="1.0.0",
    data_policy_ids=[data_policy.policy_id],
    approval_policy_ids=[approval_policy.policy_id],
    routing_policy_ids=[routing_policy.policy_id],
    audit_policy_ids=[audit_policy.policy_id],
)
```

### Evaluating Policies

```python
# Data policy evaluation
result = engine.evaluate_data_policy(
    data_policy.policy_id,
    action="read",
    destination="internal-server",
    has_encryption=True,
    actor="agent-1",
    target="/data/customer-records",
)
print(f"Allowed: {result.allowed}, Reason: {result.reason}")

# Approval policy evaluation
result = engine.evaluate_approval_policy(
    approval_policy.policy_id,
    requester_role="manager",
    request_value={"risk_level": "medium", "amount": 5000},
    actor="agent-1",
)
print(f"Allowed: {result.allowed}, Auto-approved: {result.auto_approved}")

# Routing policy evaluation
result = engine.evaluate_routing_policy(
    routing_policy.policy_id,
    source_domain="technical",
    required_capabilities=frozenset({"analyze", "resolve", "report"}),
    actor="router-1",
)
print(f"Allowed: {result.allowed}, Target pool: {result.target_pool}")

# Audit policy evaluation
result = engine.evaluate_audit_policy(
    audit_policy.policy_id,
    action="create",
    domain="data",
    actor="agent-1",
)
print(f"Allowed: {result.allowed}, Requires logging: {result.requires_logging}")
```

### Viewing Policy Transitions

```python
transitions = engine.get_transitions(
    policy_type="data",
    policy_id=data_policy.policy_id,
    limit=10,
)
for t in transitions:
    print(f"{t.timestamp} - {t.action} - Allowed: {t.allowed} - {t.reason}")
```

### Default Policy Pack

```python
from agent_environment_lab.ai_native.enterprise_policy_pack import create_default_enterprise_policy_pack

pack = create_default_enterprise_policy_pack(engine)
print(f"Pack: {pack.name} ({pack.version})")
print(f"Data policies: {len(pack.data_policies)}")
print(f"Approval policies: {len(pack.approval_policies)}")
print(f"Routing policies: {len(pack.routing_policies)}")
print(f"Audit policies: {len(pack.audit_policies)}")
```

---

## Upgrade Safety

### Preflight Checks

```python
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    PreflightCheck,
    make_store_integrity_check,
    make_migration_checksum_check,
)
from agent_environment_lab.ai_native.migrations import Migration

manager = UpgradeSafetyManager("/var/lib/ai-native/data/daemon.sqlite")

# Define preflight checks
checks = [
    PreflightCheck(
        name="disk_space",
        description="Check available disk space",
        check_fn=lambda: _check_disk_space("/var/lib/ai-native", min_gb=1),
    ),
    make_store_integrity_check(
        name="store_tables",
        description="Verify store tables exist",
        db_path="/var/lib/ai-native/data/daemon.sqlite",
        expected_tables=["intents", "capsules", "wallet", "contracts"],
    ),
]

# Run checks
results = manager.run_preflight_checks(checks)
if manager.all_preflight_checks_passed(results):
    print("All preflight checks passed")
else:
    for r in results:
        if not r.passed:
            print(f"FAIL: {r.name} - {r.message}")
```

### Applying Migrations

```python
migrations = [
    Migration(
        id="001_add_indexes",
        description="Add performance indexes",
        statements=(
            "CREATE INDEX IF NOT EXISTS idx_intents_owner ON intents(owner)",
            "CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)",
        ),
    ),
]

applied = manager.apply_migrations(migrations)
print(f"Applied migrations: {applied}")
```

### Rollback

```python
from agent_environment_lab.ai_native.upgrade_safety import RollbackPlan

plan = RollbackPlan(
    migrations_to_revert=("001_add_indexes",),
    revert_statements={
        "001_add_indexes": (
            "DROP INDEX IF EXISTS idx_intents_owner",
            "DROP INDEX IF EXISTS idx_events_type",
        ),
    },
)

manager.rollback(plan)
print("Rollback completed")
```

### Full Upgrade Execution

```python
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradePlan,
    CompatibilityTest,
    make_schema_compatibility_test,
    make_data_integrity_test,
)

plan = UpgradePlan(
    preflight_checks=checks,
    migrations=migrations,
    rollback_plan=plan,
    compatibility_tests=[
        make_schema_compatibility_test(
            name="schema_version",
            description="Verify schema version",
            expected_schema_version="1.0.0",
            actual_schema_version="1.0.0",
        ),
        make_data_integrity_test(
            name="intent_count",
            description="Verify intent count",
            db_path="/var/lib/ai-native/data/daemon.sqlite",
            query="SELECT COUNT(*) FROM intents",
            expected_count=100,
        ),
    ],
)

report = manager.execute_upgrade(plan)
if report.success:
    print(f"Upgrade successful. Applied: {report.migrations_applied}")
else:
    print(f"Upgrade failed: {report.error}")
```

---

## Compliance Exports

### Export Authority Grants

```python
from agent_environment_lab.ai_native.compliance_exports import export_authority

data = export_authority(
    wallet=my_wallet,
    fmt="json",
    policy_ref="ai://capability/compliance-export-policy",
    exporter="auditor-1",
    status="active",
)
with open("/var/lib/ai-native/exports/authority.json", "w") as f:
    f.write(data)
```

### Export Events

```python
from agent_environment_lab.ai_native.compliance_exports import export_events

data = export_events(
    ledger=my_ledger,
    fmt="csv",
    policy_ref="ai://capability/compliance-export-policy",
    exporter="auditor-1",
    event_type="intent.created",
)
with open("/var/lib/ai-native/exports/events.csv", "w") as f:
    f.write(data)
```

### Export Proofs

```python
from agent_environment_lab.ai_native.compliance_exports import export_proofs

data = export_proofs(
    proofs=my_proofs,
    fmt="jsonl",
    policy_ref="ai://capability/compliance-export-policy",
    exporter="auditor-1",
    state="passed",
)
with open("/var/lib/ai-native/exports/proofs.jsonl", "w") as f:
    f.write(data)
```

### Export Contracts

```python
from agent_environment_lab.ai_native.compliance_exports import export_contracts

data = export_contracts(
    contract_store=my_contract_store,
    fmt="json",
    policy_ref="ai://capability/compliance-export-policy",
    exporter="auditor-1",
    include_events=True,
    include_proofs=True,
)
with open("/var/lib/ai-native/exports/contracts.json", "w") as f:
    f.write(data)
```

### Export Data Lineage

```python
from agent_environment_lab.ai_native.compliance_exports import export_lineage

data = export_lineage(
    ledger=my_ledger,
    fmt="json",
    policy_ref="ai://capability/compliance-export-policy",
    exporter="auditor-1",
    intent_id="intent-123",
)
with open("/var/lib/ai-native/exports/lineage.json", "w") as f:
    f.write(data)
```

### Export All

```python
from agent_environment_lab.ai_native.compliance_exports import export_all

data = export_all(
    wallet=my_wallet,
    ledger=my_ledger,
    contract_store=my_contract_store,
    proofs=my_proofs,
    fmt="json",
    policy_ref="ai://capability/compliance-export-policy",
    exporter="auditor-1",
    metadata={"audit_id": "audit-2025-Q1"},
)
with open("/var/lib/ai-native/exports/full-export.json", "w") as f:
    f.write(data)
```

---

## Performance Benchmarks

### Running Benchmarks

```python
from agent_environment_lab.ai_native.performance_benchmarks import (
    run_all_benchmarks,
    default_benchmarks,
    ci_benchmarks,
)

# Run full benchmark suite
suite = default_benchmarks()
summary = suite.summary()

for b in summary["benchmarks"]:
    print(f"{b['name']}: {b['throughput']:.2f} ops/sec ({b['operations']} ops in {b['elapsed_seconds']:.4f}s)")

print(f"Total: {summary['total_operations']} ops in {summary['total_elapsed_seconds']:.4f}s")

# Run minimal suite for CI
ci_suite = ci_benchmarks()
```

### Expected Throughput (In-Memory Stores)

| Benchmark | Operations | Expected Throughput |
|-----------|------------|---------------------|
| scheduler.register | 1000 | > 10,000 ops/sec |
| scheduler.transition | 1000 | > 5,000 ops/sec |
| ledger.append | 1000 | > 10,000 ops/sec |
| ledger.replay | 1 (1000 events) | > 100 replays/sec |
| gate.issue | 1000 | > 10,000 ops/sec |
| gate.authorize | 1000 | > 10,000 ops/sec |
| mesh.route | 100 (10 peers) | > 1,000 ops/sec |
| capsule_sync.export | 1000 | > 10,000 ops/sec |
| capsule_sync.import | 1000 | > 10,000 ops/sec |
| verifier.register | 1000 | > 10,000 ops/sec |
| verifier.run_static | 1000 | > 10,000 ops/sec |

---

## Troubleshooting

### Common Issues

#### Daemon Fails to Start

**Symptoms**: `systemctl status ai-native-daemon` shows failed state.

**Checks**:
1. Check logs: `journalctl -u ai-native-daemon -n 50`
2. Verify configuration file exists and is valid YAML
3. Check disk space: `df -h /var/lib/ai-native`
4. Verify SQLite database permissions: `ls -la /var/lib/ai-native/data/`

**Resolution**:
```bash
# Check and fix permissions
chown -R ai-native:ai-native /var/lib/ai-native
chmod 755 /var/lib/ai-native/data

# Verify configuration
python -c "import yaml; yaml.safe_load(open('/etc/ai-native/config.yaml'))"
```

#### Backup Fails

**Symptoms**: Backup script exits with error.

**Checks**:
1. Check backup directory exists and is writable
2. Verify disk space: `df -h /var/lib/ai-native/backups`
3. Check store integrity: `python -c "from agent_environment_lab.ai_native.backup_restore import verify_backup; print(verify_backup('/var/lib/ai-native/backups/latest'))"`

**Resolution**:
```bash
# Create backup directory
mkdir -p /var/lib/ai-native/backups
chmod 755 /var/lib/ai-native/backups

# Retry backup
ai-native-backup --output /var/lib/ai-native/backups
```

#### Key Rotation Fails

**Symptoms**: `KeyRotationError` or `PolicyDeniedError`.

**Checks**:
1. Verify key exists and is active: `python -c "from agent_environment_lab.ai_native.key_management import KeyManagementStore; store = KeyManagementStore(); print(store.get_key('key-123'))"`
2. Check policy allows rotation
3. Verify backup recovery key is provided if required

**Resolution**:
```python
# Check key state
key = store.get_key("key-123")
if key.is_revoked():
    print("Cannot rotate revoked key")
elif not key.is_active():
    print(f"Key is in state: {key.state}")
else:
    # Provide backup key
    recovery_key = secrets.token_bytes(32)
    new_key, record = store.rotate_key("key-123", backup_recovery_key=recovery_key)
```

#### Enterprise Policy Evaluation Returns Unexpected Results

**Symptoms**: Policy evaluation denies actions that should be allowed.

**Checks**:
1. Verify policy is in `active` state
2. Check policy transitions for the action
3. Verify all required parameters are provided

**Resolution**:
```python
# Check policy state
policy = engine.get_data_policy("dp-123")
print(f"State: {policy.state}")

# View recent transitions
transitions = engine.get_transitions(policy_id="dp-123", limit=5)
for t in transitions:
    print(f"{t.timestamp}: {t.action} -> Allowed: {t.allowed}")
    print(f"  Before: {t.before_state}")
    print(f"  After: {t.after_state}")
    print(f"  Reason: {t.reason}")
```

#### Performance Degradation

**Symptoms**: Slow response times, high latency.

**Checks**:
1. Run performance benchmarks to establish baseline
2. Check metrics for bottlenecks
3. Verify database indexes exist
4. Check disk I/O and memory usage

**Resolution**:
```bash
# Run benchmarks
python -c "from agent_environment_lab.ai_native.performance_benchmarks import default_benchmarks; suite = default_benchmarks(); print(suite.summary())"

# Check database indexes
sqlite3 /var/lib/ai-native/data/daemon.sqlite ".indexes"

# Vacuum database
sqlite3 /var/lib/ai-native/data/daemon.sqlite "VACUUM;"
```

---

## Disaster Recovery

### Recovery Steps

1. **Stop the daemon**:
   ```bash
   systemctl stop ai-native-daemon
   ```

2. **Verify the latest backup**:
   ```python
   from agent_environment_lab.ai_native.backup_restore import verify_backup
   if verify_backup("/var/lib/ai-native/backups/latest"):
       print("Backup is valid")
   else:
       print("Backup is corrupted, try an earlier backup")
   ```

3. **Restore from backup**:
   ```python
   from agent_environment_lab.ai_native.backup_restore import restore_backup
   result = restore_backup(
       daemon=my_daemon,
       backup_dir="/var/lib/ai-native/backups/latest",
       overwrite=True,
   )
   ```

4. **Verify data integrity**:
   ```python
   # Check store counts
   status = my_daemon.status()
   print(f"Intents: {status['stores']['intents']['total']}")
   print(f"Capsules: {status['stores']['capsules']['total']}")
   print(f"Events: {status['stores']['ledger']['total_events']}")
   ```

5. **Restart the daemon**:
   ```bash
   systemctl start ai-native-daemon
   ```

6. **Run health checks**:
   ```python
   from agent_environment_lab.ai_native.observability import HealthChecker
   health = HealthChecker()
   # Register checks...
   if health.is_healthy():
       print("System is healthy")
   ```

### Key Recovery After Disaster

If the signing key is lost:

1. **Recover from backup envelope**:
   ```python
   from agent_environment_lab.ai_native.key_management import KeyManagementStore
   store = KeyManagementStore()
   recovered = store.recover_key("envelope-123", recovery_key)
   print(f"Recovered public key: {recovered.public_key.hex()}")
   ```

2. **If no backup exists, generate new keys and re-issue grants**:
   ```python
   new_key = store.create_key(owner="admin", purpose="recovery")
   # Re-issue all grants with new key
   ```

### Federation Recovery

If a federated peer becomes unavailable:

1. **Mark peer as unreachable**:
   ```python
   peer_registry.mark_unreachable("peer-node-1")
   ```

2. **Re-route pending requests**:
   ```python
   request = RouteRequest(required_capability="process_data")
   decision = router.route(request)
   if decision.accepted:
       print(f"Re-routed to {decision.candidate.agent_id}")
   ```

3. **When peer comes back online**:
   ```python
   # Re-import the peer's card
   card = create_card(agent_id="peer-node-1", ...)
   peer_registry.import_card(card)
   ```

---

## Appendix

### File Locations

| Component | Path |
|-----------|------|
| Daemon data | `/var/lib/ai-native/data/` |
| Configuration | `/etc/ai-native/config.yaml` |
| Logs | `/var/log/ai-native/` |
| Backups | `/var/lib/ai-native/backups/` |
| Exports | `/var/lib/ai-native/exports/` |
| Systemd unit | `/etc/systemd/system/ai-native-daemon.service` |
| Launchd plist | `/Library/LaunchDaemons/ai-native-daemon.plist` |

### Ports

| Service | Default Port | Description |
|---------|-------------|-------------|
| AIDaemon HTTP API | 8080 | REST API for daemon control |
| Peer discovery | 9090 | Peer-to-peer communication |
| Mesh routing | 9091 | Inter-node routing |

### Useful Commands

```bash
# Check daemon status via HTTP API
curl http://localhost:8080/health
curl http://localhost:8080/status

# List intents
curl http://localhost:8080/intent/list

# Create an intent
curl -X POST http://localhost:8080/intent/create \
  -H "Content-Type: application/json" \
  -d '{"owner": "agent-1", "goal": "process data"}'

# Replay ledger
curl http://localhost:8080/ledger/replay

# List namespace
curl "http://localhost:8080/namespace/list?prefix=/intent"
```
