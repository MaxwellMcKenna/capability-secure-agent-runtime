#!/usr/bin/env python3
"""Generate DeepSeek task files and manifests from AI-native roadmaps.

The generated task files are deliberately narrower than the roadmap. They give
DeepSeek implementable slices and file allowlists without attaching the private
strategy/Ralph docs to runtime prompts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ROADMAPS = [
    ROOT / "deepseek_tasks" / "AI_NATIVE_100_PERCENT_ROADMAP.md",
    ROOT / "deepseek_tasks" / "AI_NATIVE_POST_DS150_ROADMAP.md",
    ROOT / "deepseek_tasks" / "AI_NATIVE_POST_M1_ROADMAP.md",
    ROOT / "deepseek_tasks" / "AI_NATIVE_POST_M2_ROADMAP.md",
]
TASK_DIR = ROOT / "deepseek_tasks"

FORBIDDEN_CONTEXT = {
    "docs/AI_NATIVE_COMPUTER_1.0_SPEC.md",
    "docs/AI_NATIVE_COMPUTER_1.0_SPEC_RALPH_REVIEW.md",
    "deepseek_tasks/AI_NATIVE_100_PERCENT_ROADMAP.md",
    "deepseek_tasks/AI_NATIVE_POST_DS150_ROADMAP.md",
    "deepseek_tasks/AI_NATIVE_POST_M1_ROADMAP.md",
    "deepseek_tasks/AI_NATIVE_POST_M2_ROADMAP.md",
}

CORE_CONTEXT = [
    "src/agent_environment_lab/ai_native/__init__.py",
    "src/agent_environment_lab/ai_native/schemas.py",
    "src/agent_environment_lab/ai_native/object_ref.py",
    "src/agent_environment_lab/ai_native/protocol_envelope.py",
    "src/agent_environment_lab/ai_native/event_envelope.py",
]

KEYWORD_CONTEXT: dict[str, list[str]] = {
    "agent": [
        "src/agent_environment_lab/ai_native/agent_port.py",
        "src/agent_environment_lab/ai_native/agent_port_http.py",
        "src/agent_environment_lab/ai_native/agent_execution_actor.py",
        "src/agent_environment_lab/agent_identity.py",
    ],
    "audit": [
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/security_audit.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
    ],
    "approval": [
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
    ],
    "authority": [
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/capability_wallet.py",
    ],
    "budget": [
        "src/agent_environment_lab/ai_native/resource_allocator.py",
        "src/agent_environment_lab/ai_native/cost_model.py",
        "src/agent_environment_lab/ai_native/budget_planner.py",
    ],
    "capability": [
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/capability_graph.py",
        "src/agent_environment_lab/capabilities.py",
    ],
    "capsule": [
        "src/agent_environment_lab/ai_native/state_capsule.py",
        "src/agent_environment_lab/ai_native/capsule_sync.py",
        "src/agent_environment_lab/ai_native/capsule_transfer.py",
        "src/agent_environment_lab/ai_native/encrypted_capsule_sync.py",
    ],
    "causal": [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/causal.py",
    ],
    "cli": [
        "src/agent_environment_lab/ai_native/governance_cli.py",
        "src/agent_environment_lab/__main__.py",
    ],
    "command": [
        "src/agent_environment_lab/ai_native/command_sandbox.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
    ],
    "commit": [
        "src/agent_environment_lab/ai_native/commit_protocol.py",
        "src/agent_environment_lab/ai_native/shadow_world.py",
        "src/agent_environment_lab/ai_native/commit_graph.py",
    ],
    "conformance": [
        "src/agent_environment_lab/ai_native/schema_conformance.py",
        "src/agent_environment_lab/ai_native/conformance_runner.py",
        "src/agent_environment_lab/ai_native/public_protocol_specs.py",
    ],
    "contract": [
        "src/agent_environment_lab/ai_native/contract.py",
        "src/agent_environment_lab/ai_native/escrow.py",
        "src/agent_environment_lab/ai_native/dispute.py",
    ],
    "daemon": [
        "src/agent_environment_lab/ai_native/daemon.py",
        "src/agent_environment_lab/ai_native/daemon_http.py",
    ],
    "data": [
        "src/agent_environment_lab/sensitivity.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
        "src/agent_environment_lab/ai_native/data_flow_labels.py",
    ],
    "dispute": [
        "src/agent_environment_lab/ai_native/dispute.py",
        "src/agent_environment_lab/ai_native/escrow.py",
    ],
    "event": [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/event_store.py",
        "src/agent_environment_lab/ai_native/event_reconciliation.py",
    ],
    "failure": [
        "src/agent_environment_lab/ai_native/recovery_manager.py",
        "src/agent_environment_lab/ai_native/security_scorecard.py",
    ],
    "git": [
        "src/agent_environment_lab/ai_native/oldworld_git.py",
    ],
    "human": [
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/proof_review_queue.py",
    ],
    "instrument": [
        "src/agent_environment_lab/ai_native/instrument.py",
        "src/agent_environment_lab/ai_native/instrument_forge.py",
        "src/agent_environment_lab/ai_native/instrument_evolution.py",
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
        "src/agent_environment_lab/ai_native/instrument_rollback.py",
    ],
    "intent": [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_scheduler.py",
    ],
    "key": [
        "src/agent_environment_lab/_vendored_ed25519.py",
        "src/agent_environment_lab/agent_identity.py",
        "src/agent_environment_lab/ai_native/signed_identity.py",
    ],
    "market": [
        "src/agent_environment_lab/ai_native/market.py",
        "src/agent_environment_lab/ai_native/market_clearing.py",
        "src/agent_environment_lab/ai_native/reputation.py",
        "src/agent_environment_lab/ai_native/listing_schema.py",
        "src/agent_environment_lab/ai_native/auction.py",
    ],
    "memory": [
        "src/agent_environment_lab/memory_vector.py",
        "src/agent_environment_lab/ai_native/causal_memory_miner.py",
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
    ],
    "mesh": [
        "src/agent_environment_lab/ai_native/mesh_router.py",
        "src/agent_environment_lab/ai_native/peer_discovery.py",
        "src/agent_environment_lab/ai_native/reliable_agent_port.py",
        "src/agent_environment_lab/ai_native/mesh_observability.py",
        "src/agent_environment_lab/federation.py",
    ],
    "peer": [
        "src/agent_environment_lab/ai_native/peer_discovery.py",
        "src/agent_environment_lab/ai_native/mesh_router.py",
    ],
    "policy": [
        "src/agent_environment_lab/ai_native/constraint_field.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/policies.py",
    ],
    "proof": [
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/commit_protocol.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/verifier_attestation.py",
    ],
    "resource": [
        "src/agent_environment_lab/ai_native/cost_model.py",
        "src/agent_environment_lab/ai_native/resource_allocator.py",
    ],
    "revocation": [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/revocation.py",
    ],
    "risk": [
        "src/agent_environment_lab/ai_native/market_risk.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
    ],
    "route": [
        "src/agent_environment_lab/ai_native/mesh_router.py",
        "src/agent_environment_lab/ai_native/reputation.py",
    ],
    "scheduler": [
        "src/agent_environment_lab/ai_native/attention_scheduler.py",
        "src/agent_environment_lab/ai_native/intent_scheduler.py",
    ],
    "secret": [
        "src/agent_environment_lab/sensitivity.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
    ],
    "security": [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/replay_protection.py",
        "src/agent_environment_lab/ai_native/revocation.py",
        "src/agent_environment_lab/ai_native/security_conformance.py",
        "src/agent_environment_lab/ai_native/prompt_injection_boundary.py",
    ],
    "shadow": [
        "src/agent_environment_lab/ai_native/shadow_world.py",
        "src/agent_environment_lab/ai_native/shadow_commit.py",
    ],
    "verifier": [
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/reference_verifier.py",
    ],
    "worker": [
        "tools/run_deepseek_manifest.py",
        "tools/run_deepseek_autopilot.py",
        "tools/deepseek_runner.py",
    ],
    "belief": [
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/mcpfs_belief.py",
    ],
    "goal": [
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/mcpfs_goals.py",
    ],
    "counterfactual": [
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/mcpfs_counterfactual.py",
    ],
    "meta": [
        "src/agent_environment_lab/ai_native/meta_cognitive.py",
        "src/agent_environment_lab/ai_native/mcpfs_meta.py",
    ],
    "tom": [
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/causal.py",
        "src/agent_environment_lab/ai_native/agent_port.py",
    ],
    "constitution": [
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/ai_native/constraint_field.py",
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
    ],
    "imagination": [
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/shadow_world.py",
    ],
    "salience": [
        "src/agent_environment_lab/ai_native/attention_scheduler.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
    ],
    "curiosity": [
        "src/agent_environment_lab/ai_native/meta_cognitive.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
    ],
    "wisdom": [
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/causal_memory_miner.py",
        "src/agent_environment_lab/ai_native/instrument_evolution.py",
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
    ],
    "cognitive": [
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/causal.py",
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/meta_cognitive.py",
    ],
    "intent_lang": [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_compiler.py",
        "src/agent_environment_lab/ai_native/intent_dependency_graph.py",
    ],
    "marketplace": [
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
        "src/agent_environment_lab/ai_native/auction.py",
        "src/agent_environment_lab/ai_native/listing_schema.py",
        "src/agent_environment_lab/ai_native/instrument.py",
    ],
    "ledger": [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
    ],
    "tenant": [
        "src/agent_environment_lab/ai_native/trust_domain_topology.py",
        "src/agent_environment_lab/ai_native/mesh_policy_zones.py",
        "src/agent_environment_lab/ai_native/private_enterprise_mesh_scenario.py",
    ],
    "settlement": [
        "src/agent_environment_lab/ai_native/escrow.py",
        "src/agent_environment_lab/ai_native/escrow_policy.py",
        "src/agent_environment_lab/ai_native/dispute.py",
        "src/agent_environment_lab/ai_native/contract.py",
        "src/agent_environment_lab/ai_native/contract_lifecycle.py",
    ],
    "compliance": [
        "src/agent_environment_lab/ai_native/compliance_exports.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
        "src/agent_environment_lab/ai_native/privacy_and_forgetting_enforcement.py",
        "src/agent_environment_lab/ai_native/enterprise_policy_pack.py",
    ],
    "training": [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
    ],
    "vertical": [
        "src/agent_environment_lab/ai_native/oldworld_filesystem.py",
        "src/agent_environment_lab/ai_native/work_intent_templates.py",
        "src/agent_environment_lab/ai_native/real_work_benchmark_suite.py",
    ],
    "hardware": [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/performance_benchmarks.py",
    ],
}

WAVE_CONTEXT: dict[int, list[str]] = {
    11: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/constraint_field.py",
        "src/agent_environment_lab/ai_native/supervisor.py",
    ],
    12: [
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
        "src/agent_environment_lab/ai_native/authority_audit.py",
    ],
    13: [
        "src/agent_environment_lab/ai_native/agent_port.py",
        "src/agent_environment_lab/ai_native/mesh_router.py",
        "src/agent_environment_lab/ai_native/peer_discovery.py",
        "src/agent_environment_lab/ai_native/capsule_sync.py",
    ],
    14: [
        "src/agent_environment_lab/ai_native/shadow_world.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/commit_protocol.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
    ],
    15: [
        "src/agent_environment_lab/ai_native/market.py",
        "src/agent_environment_lab/ai_native/contract.py",
        "src/agent_environment_lab/ai_native/escrow.py",
        "src/agent_environment_lab/ai_native/dispute.py",
        "src/agent_environment_lab/ai_native/reputation.py",
    ],
    16: [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/causal_memory_miner.py",
        "src/agent_environment_lab/ai_native/instrument_evolution.py",
        "src/agent_environment_lab/memory_vector.py",
    ],
    17: [
        "src/agent_environment_lab/ai_native/intent_scheduler.py",
        "src/agent_environment_lab/ai_native/resource_allocator.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/security_audit.py",
    ],
    18: [
        "src/agent_environment_lab/ai_native/daemon.py",
        "src/agent_environment_lab/ai_native/daemon_http.py",
        "src/agent_environment_lab/ai_native/migrations.py",
        "src/agent_environment_lab/ai_native/schemas.py",
    ],
    19: [
        "src/agent_environment_lab/ai_native/schemas.py",
        "src/agent_environment_lab/ai_native/protocol_envelope.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/reliable_agent_port.py",
        "src/agent_environment_lab/ai_native/conformance_runner.py",
    ],
    20: [
        "src/agent_environment_lab/ai_native/intent_scheduler.py",
        "src/agent_environment_lab/ai_native/agent_execution_actor.py",
        "src/agent_environment_lab/ai_native/resource_allocator.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/conformance_runner.py",
    ],
    21: [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/replay_protection.py",
        "src/agent_environment_lab/ai_native/revocation.py",
        "src/agent_environment_lab/ai_native/prompt_injection_boundary.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
    ],
    22: [
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
        "src/agent_environment_lab/ai_native/command_sandbox.py",
        "src/agent_environment_lab/ai_native/oldworld_filesystem.py",
        "src/agent_environment_lab/ai_native/oldworld_git.py",
        "src/agent_environment_lab/ai_native/shadow_commit.py",
        "src/agent_environment_lab/ai_native/commit_graph.py",
    ],
    23: [
        "src/agent_environment_lab/ai_native/signed_identity.py",
        "src/agent_environment_lab/ai_native/peer_discovery.py",
        "src/agent_environment_lab/ai_native/reliable_agent_port.py",
        "src/agent_environment_lab/ai_native/encrypted_capsule_sync.py",
        "src/agent_environment_lab/ai_native/route_planner.py",
        "src/agent_environment_lab/ai_native/event_reconciliation.py",
        "src/agent_environment_lab/ai_native/mesh_observability.py",
    ],
    24: [
        "src/agent_environment_lab/ai_native/schemas.py",
        "src/agent_environment_lab/ai_native/object_ref.py",
        "src/agent_environment_lab/ai_native/protocol_envelope.py",
        "src/agent_environment_lab/ai_native/bundle.py",
        "src/agent_environment_lab/ai_native/schema_conformance.py",
        "src/agent_environment_lab/ai_native/conformance_runner.py",
        "src/agent_environment_lab/ai_native/public_protocol_specs.py",
        "src/agent_environment_lab/ai_native/python_sdk.py",
    ],
    25: [
        "src/agent_environment_lab/ai_native/performance_benchmarks.py",
        "src/agent_environment_lab/ai_native/resource_allocator.py",
        "src/agent_environment_lab/ai_native/intent_scheduler.py",
        "src/agent_environment_lab/ai_native/cost_model.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/route_planner.py",
    ],
    26: [
        "src/agent_environment_lab/ai_native/command_model.py",
        "src/agent_environment_lab/ai_native/approval_queue.py",
        "src/agent_environment_lab/ai_native/authority_dashboard.py",
        "src/agent_environment_lab/ai_native/proof_risk_review.py",
        "src/agent_environment_lab/ai_native/resource_dashboard.py",
        "src/agent_environment_lab/ai_native/market_dashboard.py",
        "src/agent_environment_lab/ai_native/memory_review.py",
        "src/agent_environment_lab/ai_native/emergency_stop.py",
    ],
    27: [
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/memory_write_policy.py",
        "src/agent_environment_lab/ai_native/memory_query_planner.py",
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
        "src/agent_environment_lab/ai_native/instrument_rollback.py",
        "src/agent_environment_lab/ai_native/self_improvement_sandbox.py",
        "src/agent_environment_lab/ai_native/self_improvement_governance.py",
    ],
    28: [
        "src/agent_environment_lab/ai_native/package_layout.py",
        "src/agent_environment_lab/ai_native/service_management.py",
        "src/agent_environment_lab/ai_native/backup_restore.py",
        "src/agent_environment_lab/ai_native/upgrade_safety.py",
        "src/agent_environment_lab/ai_native/key_management.py",
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
    ],
    29: [
        "src/agent_environment_lab/ai_native/conformance_runner.py",
        "src/agent_environment_lab/ai_native/command_model.py",
        "src/agent_environment_lab/ai_native/mission_acceptance.py",
        "src/agent_environment_lab/ai_native/reputation_graph.py",
        "src/agent_environment_lab/ai_native/mesh_observability.py",
        "src/agent_environment_lab/ai_native/security_scorecard.py",
    ],
    30: [
        "src/agent_environment_lab/ai_native/schemas.py",
        "src/agent_environment_lab/ai_native/object_ref.py",
        "src/agent_environment_lab/ai_native/event_envelope.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/daemon.py",
        "src/agent_environment_lab/ai_native/package_layout.py",
    ],
    31: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_scheduler.py",
        "src/agent_environment_lab/ai_native/mission_command_api.py",
        "src/agent_environment_lab/ai_native/resource_allocator.py",
        "src/agent_environment_lab/ai_native/approval_queue.py",
    ],
    32: [
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/memory_write_policy.py",
        "src/agent_environment_lab/ai_native/memory_query_planner.py",
        "src/agent_environment_lab/ai_native/memory_poisoning_detector.py",
        "src/agent_environment_lab/ai_native/privacy_and_forgetting_enforcement.py",
    ],
    33: [
        "src/agent_environment_lab/ai_native/instrument.py",
        "src/agent_environment_lab/ai_native/instrument_forge.py",
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
        "src/agent_environment_lab/ai_native/reference_instrument_pack.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
    ],
    34: [
        "src/agent_environment_lab/ai_native/agent_port.py",
        "src/agent_environment_lab/ai_native/reliable_agent_port.py",
        "src/agent_environment_lab/ai_native/route_planner.py",
        "src/agent_environment_lab/ai_native/contract_lifecycle.py",
        "src/agent_environment_lab/ai_native/reputation_graph.py",
    ],
    35: [
        "src/agent_environment_lab/ai_native/state_capsule.py",
        "src/agent_environment_lab/ai_native/capsule_sync.py",
        "src/agent_environment_lab/ai_native/capsule_transfer.py",
        "src/agent_environment_lab/ai_native/encrypted_capsule_sync.py",
        "src/agent_environment_lab/ai_native/state_teleportation_hardening.py",
    ],
    36: [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/revocation.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
        "src/agent_environment_lab/ai_native/security_conformance.py",
    ],
    37: [
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/verifier_attestation.py",
        "src/agent_environment_lab/ai_native/proof_review_queue.py",
        "src/agent_environment_lab/ai_native/reproducible_shadow_run.py",
    ],
    38: [
        "src/agent_environment_lab/ai_native/cost_model.py",
        "src/agent_environment_lab/ai_native/budget_planner.py",
        "src/agent_environment_lab/ai_native/market.py",
        "src/agent_environment_lab/ai_native/market_clearing.py",
        "src/agent_environment_lab/ai_native/reputation_graph.py",
        "src/agent_environment_lab/ai_native/market_liquidity_simulator.py",
    ],
    39: [
        "src/agent_environment_lab/ai_native/command_model.py",
        "src/agent_environment_lab/ai_native/mission_command_api.py",
        "src/agent_environment_lab/ai_native/approval_consequence_compiler.py",
        "src/agent_environment_lab/ai_native/authority_and_risk_narrative_model.py",
        "src/agent_environment_lab/ai_native/local_command_surface_service.py",
    ],
    40: [
        "src/agent_environment_lab/ai_native/oldworld_filesystem.py",
        "src/agent_environment_lab/ai_native/oldworld_git.py",
        "src/agent_environment_lab/ai_native/device_bus.py",
        "src/agent_environment_lab/ai_native/command_sandbox.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
    ],
    41: [
        "src/agent_environment_lab/ai_native/multi_peer_mesh_simulator.py",
        "src/agent_environment_lab/ai_native/trust_domain_topology.py",
        "src/agent_environment_lab/ai_native/partition_and_rejoin_protocol.py",
        "src/agent_environment_lab/ai_native/quorum_revocation.py",
        "src/agent_environment_lab/ai_native/private_mesh_chaos_suite.py",
    ],
    42: [
        "src/agent_environment_lab/ai_native/proof_outcome_ingestion.py",
        "src/agent_environment_lab/ai_native/learning_hypothesis_model.py",
        "src/agent_environment_lab/ai_native/instrument_candidate_interface.py",
        "src/agent_environment_lab/ai_native/regression_promotion_gates.py",
        "src/agent_environment_lab/ai_native/self_improvement_governance.py",
    ],
    43: [
        "src/agent_environment_lab/ai_native/public_protocol_specs.py",
        "src/agent_environment_lab/ai_native/schema_conformance.py",
        "src/agent_environment_lab/ai_native/conformance_runner.py",
        "src/agent_environment_lab/ai_native/sdk_interop_vectors.py",
        "src/agent_environment_lab/ai_native/reference_adapter_interface.py",
    ],
    44: [
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/security_audit.py",
    ],
    45: [
        "src/agent_environment_lab/ai_native/performance_benchmarks.py",
        "src/agent_environment_lab/ai_native/performance_regression_gates.py",
        "src/agent_environment_lab/ai_native/benchmark_registry.py",
        "src/agent_environment_lab/ai_native/high_scale_synthetic_workload.py",
        "src/agent_environment_lab/ai_native/ledger_and_event_compaction.py",
    ],
    46: [
        "src/agent_environment_lab/ai_native/work_intent_templates.py",
        "src/agent_environment_lab/ai_native/real_work_benchmark_suite.py",
        "src/agent_environment_lab/ai_native/git_change_instrument.py",
        "src/agent_environment_lab/ai_native/test_runner_verifier_instrument.py",
        "src/agent_environment_lab/ai_native/data_transformation_instrument.py",
    ],
    47: [
        "src/agent_environment_lab/ai_native/install_profile_validator.py",
        "src/agent_environment_lab/ai_native/service_management.py",
        "src/agent_environment_lab/ai_native/key_management.py",
        "src/agent_environment_lab/ai_native/backup_restore.py",
        "src/agent_environment_lab/ai_native/upgrade_safety.py",
        "src/agent_environment_lab/ai_native/operator_acceptance_suite.py",
    ],
    48: [
        "src/agent_environment_lab/ai_native/moat_metrics_dashboard_model.py",
        "src/agent_environment_lab/ai_native/reputation_and_network_effects_simulator.py",
        "src/agent_environment_lab/ai_native/third_party_interop_acceptance.py",
        "src/agent_environment_lab/ai_native/private_enterprise_mesh_scenario.py",
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
    ],
    49: [
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
        "src/agent_environment_lab/ai_native/end_to_end_mission_suite.py",
        "src/agent_environment_lab/ai_native/m1_grand_demo_and_failure_report.py",
        "src/agent_environment_lab/ai_native/moat_metrics_dashboard_model.py",
        "src/agent_environment_lab/ai_native/security_scorecard.py",
    ],
    50: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/state_capsule.py",
        "src/agent_environment_lab/ai_native/oldworld_filesystem.py",
        "src/agent_environment_lab/ai_native/agent_port_http.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/instrument_forge.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
    ],
    51: [
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/causal.py",
        "src/agent_environment_lab/ai_native/agent_port.py",
        "src/agent_environment_lab/ai_native/auction.py",
        "src/agent_environment_lab/ai_native/contract.py",
    ],
    52: [
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/ai_native/constraint_field.py",
        "src/agent_environment_lab/ai_native/authority_audit.py",
        "src/agent_environment_lab/ai_native/side_effect_gateway.py",
        "src/agent_environment_lab/ai_native/commit_protocol.py",
    ],
    53: [
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/shadow_world.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
    ],
    54: [
        "src/agent_environment_lab/ai_native/attention_scheduler.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/ai_native/memory_query_planner.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
    ],
    55: [
        "src/agent_environment_lab/ai_native/meta_cognitive.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
    ],
    56: [
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/causal_memory_miner.py",
        "src/agent_environment_lab/ai_native/instrument_evolution.py",
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
        "src/agent_environment_lab/ai_native/learning_hypothesis_model.py",
    ],
    57: [
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/causal.py",
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/meta_cognitive.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
    ],
    58: [
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
    ],
    59: [
        "src/agent_environment_lab/ai_native/end_to_end_mission_suite.py",
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
        "src/agent_environment_lab/ai_native/eval_harness.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
    ],
    60: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_compiler.py",
        "src/agent_environment_lab/ai_native/intent_dependency_graph.py",
        "src/agent_environment_lab/ai_native/intent_state_machine.py",
        "src/agent_environment_lab/ai_native/schemas.py",
    ],
    61: [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
    ],
    62: [
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
        "src/agent_environment_lab/ai_native/auction.py",
        "src/agent_environment_lab/ai_native/listing_schema.py",
        "src/agent_environment_lab/ai_native/instrument.py",
        "src/agent_environment_lab/ai_native/verifier_marketplace.py",
        "src/agent_environment_lab/ai_native/reputation.py",
    ],
    63: [
        "src/agent_environment_lab/ai_native/reputation.py",
        "src/agent_environment_lab/ai_native/reputation_graph.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/verifier_attestation.py",
    ],
    64: [
        "src/agent_environment_lab/ai_native/public_protocol_specs.py",
        "src/agent_environment_lab/ai_native/schema_conformance.py",
        "src/agent_environment_lab/ai_native/protocol_envelope.py",
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
    ],
    65: [
        "src/agent_environment_lab/ai_native/conformance_runner.py",
        "src/agent_environment_lab/ai_native/black_box_conformance_runner.py",
        "src/agent_environment_lab/ai_native/migration_conformance_gate.py",
        "src/agent_environment_lab/ai_native/security_conformance.py",
    ],
    66: [
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/unified_memory_record_schema.py",
        "src/agent_environment_lab/ai_native/causal_memory_provenance_chain.py",
        "src/agent_environment_lab/ai_native/memory_query_planner.py",
        "src/agent_environment_lab/memory_vector.py",
    ],
    67: [
        "src/agent_environment_lab/ai_native/oldworld_filesystem.py",
        "src/agent_environment_lab/ai_native/work_intent_templates.py",
        "src/agent_environment_lab/ai_native/real_work_benchmark_suite.py",
        "src/agent_environment_lab/ai_native/git_change_instrument.py",
    ],
    68: [
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/proof_model.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
        "src/agent_environment_lab/ai_native/adversarial_verifier.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
    ],
    69: [
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/shadow_world.py",
        "src/agent_environment_lab/ai_native/commit_protocol.py",
        "src/agent_environment_lab/ai_native/eval_harness.py",
    ],
    70: [
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/compliance_exports.py",
    ],
    71: [
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
        "src/agent_environment_lab/ai_native/budget_planner.py",
        "src/agent_environment_lab/ai_native/cost_model.py",
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
    ],
    72: [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/privacy_and_forgetting_enforcement.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
    ],
    73: [
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/observability.py",
        "src/agent_environment_lab/ai_native/eval_harness.py",
    ],
    74: [
        "src/agent_environment_lab/ai_native/eval_harness.py",
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
        "src/agent_environment_lab/ai_native/end_to_end_mission_suite.py",
        "src/agent_environment_lab/ai_native/real_work_benchmark_suite.py",
    ],
    75: [
        "src/agent_environment_lab/ai_native/instrument.py",
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
    ],
    76: [
        "src/agent_environment_lab/ai_native/instrument_promotion.py",
        "src/agent_environment_lab/ai_native/instrument_rollback.py",
        "src/agent_environment_lab/ai_native/agent_execution_actor.py",
        "src/agent_environment_lab/ai_native/end_to_end_mission_suite.py",
    ],
    77: [
        "src/agent_environment_lab/ai_native/trust_domain_topology.py",
        "src/agent_environment_lab/ai_native/mesh_policy_zones.py",
        "src/agent_environment_lab/ai_native/private_enterprise_mesh_scenario.py",
        "src/agent_environment_lab/ai_native/key_management.py",
    ],
    78: [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/contract.py",
        "src/agent_environment_lab/ai_native/contract_lifecycle.py",
        "src/agent_environment_lab/ai_native/agent_port.py",
        "src/agent_environment_lab/ai_native/agent_port_http.py",
    ],
    79: [
        "src/agent_environment_lab/ai_native/escrow.py",
        "src/agent_environment_lab/ai_native/escrow_policy.py",
        "src/agent_environment_lab/ai_native/dispute.py",
        "src/agent_environment_lab/ai_native/dispute_process.py",
        "src/agent_environment_lab/ai_native/contract.py",
    ],
    80: [
        "src/agent_environment_lab/ai_native/compliance_exports.py",
        "src/agent_environment_lab/ai_native/privacy_policy.py",
        "src/agent_environment_lab/ai_native/privacy_and_forgetting_enforcement.py",
        "src/agent_environment_lab/ai_native/enterprise_policy_pack.py",
        "src/agent_environment_lab/ai_native/policy_engine.py",
    ],
    81: [
        "src/agent_environment_lab/ai_native/cross_machine_work_market_scenario.py",
        "src/agent_environment_lab/ai_native/cross_peer_proof_and_settlement_bundle.py",
        "src/agent_environment_lab/ai_native/contract.py",
        "src/agent_environment_lab/ai_native/escrow.py",
    ],
    82: [
        "src/agent_environment_lab/ai_native/agent_port.py",
        "src/agent_environment_lab/ai_native/agent_port_http.py",
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/capsule_transfer.py",
    ],
    83: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_compiler.py",
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
        "src/agent_environment_lab/ai_native/instrument.py",
    ],
    84: [
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/causal_memory_provenance_chain.py",
        "src/agent_environment_lab/ai_native/unified_memory_record_schema.py",
    ],
    85: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/shadow_world.py",
    ],
    86: [
        "src/agent_environment_lab/ai_native/marketplace_publishing.py",
        "src/agent_environment_lab/ai_native/verifier_marketplace.py",
        "src/agent_environment_lab/ai_native/reputation_graph.py",
        "src/agent_environment_lab/ai_native/listing_schema.py",
    ],
    87: [
        "src/agent_environment_lab/ai_native/capability_token.py",
        "src/agent_environment_lab/ai_native/performance_benchmarks.py",
    ],
    88: [
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/shadow_world.py",
        "src/agent_environment_lab/ai_native/performance_benchmarks.py",
    ],
    89: [
        "src/agent_environment_lab/ai_native/memory_query_planner.py",
        "src/agent_environment_lab/ai_native/memory_routing_index.py",
        "src/agent_environment_lab/memory_vector.py",
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
    ],
    90: [
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
        "src/agent_environment_lab/ai_native/end_to_end_mission_suite.py",
        "src/agent_environment_lab/ai_native/moat_metrics_dashboard_model.py",
        "src/agent_environment_lab/ai_native/security_scorecard.py",
    ],
    91: [
        "src/agent_environment_lab/ai_native/daemon.py",
        "src/agent_environment_lab/ai_native/daemon_http.py",
        "src/agent_environment_lab/ai_native/observability_export_api.py",
        "src/agent_environment_lab/ai_native/agent_port_http.py",
    ],
    92: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_compiler.py",
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/capability_wallet.py",
        "src/agent_environment_lab/ai_native/belief.py",
        "src/agent_environment_lab/ai_native/goal.py",
        "src/agent_environment_lab/ai_native/meta_cognitive.py",
    ],
    93: [
        "src/agent_environment_lab/ai_native/intent_cell.py",
        "src/agent_environment_lab/ai_native/intent_compiler.py",
        "src/agent_environment_lab/ai_native/counterfactual.py",
        "src/agent_environment_lab/ai_native/verifier_mesh.py",
        "src/agent_environment_lab/ai_native/causal_ledger.py",
        "src/agent_environment_lab/ai_native/causal_memory_graph.py",
        "src/agent_environment_lab/ai_native/instrument.py",
        "src/agent_environment_lab/ai_native/instrument_capability_binding.py",
    ],
    94: [
        "src/agent_environment_lab/ai_native/end_to_end_mission_suite.py",
        "src/agent_environment_lab/ai_native/m1_acceptance_criteria.py",
        "src/agent_environment_lab/ai_native/eval_harness.py",
    ],
}

SLUG_OVERRIDES = {
    "DS-066": "shadow_commit",
    "DS-068": "daemon_inspection",
    "DS-071": "capability_token",
    "DS-074": "data_flow_labels",
    "DS-075": "prompt_injection_boundary",
    "DS-076": "privacy_policy",
    "DS-077": "delegation_ceremony",
    "DS-078": "security_audit",
    "DS-080": "security_conformance",
    "DS-081": "signed_identity",
    "DS-083": "reliable_agent_port",
    "DS-084": "encrypted_capsule_sync",
    "DS-085": "route_planner",
    "DS-086": "event_reconciliation",
    "DS-087": "mesh_observability",
    "DS-088": "contract_lifecycle",
    "DS-089": "mesh_policy_zones",
    "DS-090": "distributed_mesh_integration",
    "DS-091": "proof_model",
    "DS-092": "verifier_attestation",
    "DS-093": "reproducible_shadow_run",
    "DS-094": "commit_graph",
    "DS-095": "verifier_marketplace",
    "DS-096": "policy_simulation",
    "DS-097": "rollback_compensation",
    "DS-098": "proof_review_queue",
    "DS-099": "adversarial_verifier",
    "DS-101": "listing_schema",
    "DS-102": "auction",
    "DS-103": "escrow_policy",
    "DS-104": "reputation_graph",
    "DS-105": "market_risk",
    "DS-106": "dispute_process",
    "DS-107": "pricing_history",
    "DS-108": "budget_planner",
    "DS-109": "economy_stress",
    "DS-110": "economy_cli",
    "DS-111": "causal_memory_graph",
    "DS-112": "memory_write_policy",
    "DS-113": "memory_query_planner",
    "DS-114": "instrument_promotion",
    "DS-115": "instrument_rollback",
    "DS-116": "skill_lineage",
    "DS-117": "self_improvement_sandbox",
    "DS-118": "forgetting_privacy",
    "DS-119": "learning_benchmarks",
    "DS-120": "self_improvement_governance",
    "DS-121": "command_model",
    "DS-122": "approval_queue",
    "DS-123": "authority_dashboard",
    "DS-124": "proof_risk_review",
    "DS-125": "resource_dashboard",
    "DS-126": "market_dashboard",
    "DS-127": "memory_review",
    "DS-128": "emergency_stop",
    "DS-129": "human_preferences",
    "DS-130": "command_surface_ui",
    "DS-131": "package_layout",
    "DS-132": "service_management",
    "DS-133": "backup_restore",
    "DS-134": "upgrade_safety",
    "DS-135": "key_management",
    "DS-136": "observability",
    "DS-137": "enterprise_policy_pack",
    "DS-138": "compliance_exports",
    "DS-139": "performance_benchmarks",
    "DS-140": "production_runbook",
    "DS-141": "public_protocol_specs",
    "DS-142": "python_sdk",
    "DS-143": "typescript_sdk",
    "DS-144": "conformance_runner",
    "DS-145": "reference_agent",
    "DS-146": "reference_verifier",
    "DS-147": "reference_instrument_pack",
    "DS-148": "marketplace_publishing",
    "DS-149": "third_party_simulation",
    "DS-150": "ecosystem_docs",
}

OUTPUT_OVERRIDES = {
    "DS-060": ["docs/AI_NATIVE_PROTOCOL_OBJECTS.md", "tests/test_ai_native_protocol_docs.py"],
    "DS-079": ["docs/AI_NATIVE_THREAT_MODEL_V1.md", "tests/test_ai_native_threat_model_v1.py"],
    "DS-100": ["docs/AI_NATIVE_VERIFICATION_SPEC.md", "tests/test_ai_native_verification_spec_docs.py"],
    "DS-110": [
        "src/agent_environment_lab/ai_native/economy_cli.py",
        "docs/AI_NATIVE_ECONOMY_CLI.md",
        "tests/test_ai_native_economy_cli.py",
    ],
    "DS-120": [
        "src/agent_environment_lab/ai_native/self_improvement_governance.py",
        "docs/AI_NATIVE_SELF_IMPROVEMENT_GOVERNANCE.md",
        "tests/test_ai_native_self_improvement_governance.py",
    ],
    "DS-130": [
        "src/agent_environment_lab/ai_native/command_surface_ui.py",
        "tests/test_ai_native_command_surface_ui.py",
    ],
    "DS-140": ["docs/AI_NATIVE_PRODUCTION_RUNBOOK.md", "tests/test_ai_native_production_runbook.py"],
    "DS-141": ["docs/AI_NATIVE_PUBLIC_PROTOCOLS.md", "tests/test_ai_native_public_protocol_specs.py"],
    "DS-143": [
        "typescript/src/aiNativeSdk.ts",
        "typescript/test/aiNativeSdk.test.ts",
        "typescript/src/index.ts",
    ],
    "DS-150": ["docs/AI_NATIVE_ECOSYSTEM_GUIDE.md", "tests/test_ai_native_ecosystem_docs.py"],
    "DS-160": ["docs/reviews/WAVE_20_RALPH_REVIEW.md", "tests/test_ai_native_wave20_review.py"],
    "DS-170": ["docs/reviews/WAVE_21_RALPH_REVIEW.md", "tests/test_ai_native_wave21_review.py"],
    "DS-180": ["docs/reviews/WAVE_22_RALPH_REVIEW.md", "tests/test_ai_native_wave22_review.py"],
    "DS-190": ["docs/reviews/WAVE_23_RALPH_REVIEW.md", "tests/test_ai_native_wave23_review.py"],
    "DS-200": ["docs/reviews/WAVE_24_RALPH_REVIEW.md", "tests/test_ai_native_wave24_review.py"],
    "DS-210": ["docs/reviews/WAVE_25_RALPH_REVIEW.md", "tests/test_ai_native_wave25_review.py"],
    "DS-220": ["docs/reviews/WAVE_26_RALPH_REVIEW.md", "tests/test_ai_native_wave26_review.py"],
    "DS-230": ["docs/reviews/WAVE_27_RALPH_REVIEW.md", "tests/test_ai_native_wave27_review.py"],
    "DS-240": ["docs/reviews/WAVE_28_RALPH_REVIEW.md", "tests/test_ai_native_wave28_review.py"],
    "DS-250": ["docs/reviews/WAVE_29_RALPH_REVIEW.md", "tests/test_ai_native_wave29_review.py"],
    "DS-260": ["docs/reviews/WAVE_30_RALPH_REVIEW.md", "tests/test_ai_native_wave30_review.py"],
    "DS-270": ["docs/reviews/WAVE_31_RALPH_REVIEW.md", "tests/test_ai_native_wave31_review.py"],
    "DS-280": ["docs/reviews/WAVE_32_RALPH_REVIEW.md", "tests/test_ai_native_wave32_review.py"],
    "DS-290": ["docs/reviews/WAVE_33_RALPH_REVIEW.md", "tests/test_ai_native_wave33_review.py"],
    "DS-300": ["docs/reviews/WAVE_34_RALPH_REVIEW.md", "tests/test_ai_native_wave34_review.py"],
    "DS-310": ["docs/reviews/WAVE_35_RALPH_REVIEW.md", "tests/test_ai_native_wave35_review.py"],
    "DS-320": ["docs/reviews/WAVE_36_RALPH_REVIEW.md", "tests/test_ai_native_wave36_review.py"],
    "DS-330": ["docs/reviews/WAVE_37_RALPH_REVIEW.md", "tests/test_ai_native_wave37_review.py"],
    "DS-340": ["docs/reviews/WAVE_38_RALPH_REVIEW.md", "tests/test_ai_native_wave38_review.py"],
    "DS-350": ["docs/reviews/WAVE_39_RALPH_REVIEW.md", "tests/test_ai_native_wave39_review.py"],
    "DS-360": ["docs/reviews/WAVE_40_RALPH_REVIEW.md", "tests/test_ai_native_wave40_review.py"],
    "DS-370": ["docs/reviews/WAVE_41_RALPH_REVIEW.md", "tests/test_ai_native_wave41_review.py"],
    "DS-380": ["docs/reviews/WAVE_42_RALPH_REVIEW.md", "tests/test_ai_native_wave42_review.py"],
    "DS-390": ["docs/reviews/WAVE_43_RALPH_REVIEW.md", "tests/test_ai_native_wave43_review.py"],
    "DS-400": ["docs/reviews/WAVE_44_RALPH_REVIEW.md", "tests/test_ai_native_wave44_review.py"],
    "DS-410": ["docs/reviews/WAVE_45_RALPH_REVIEW.md", "tests/test_ai_native_wave45_review.py"],
    "DS-420": ["docs/reviews/WAVE_46_RALPH_REVIEW.md", "tests/test_ai_native_wave46_review.py"],
    "DS-430": ["docs/reviews/WAVE_47_RALPH_REVIEW.md", "tests/test_ai_native_wave47_review.py"],
    "DS-440": ["docs/reviews/WAVE_48_RALPH_REVIEW.md", "tests/test_ai_native_wave48_review.py"],
    "DS-450": ["docs/reviews/M2_ACCEPTANCE_RALPH_REVIEW.md", "tests/test_ai_native_m2_acceptance_review.py"],
    "DS-460": [
        "docs/reviews/WAVE_50_RALPH_REVIEW.md",
        "docs/reviews/WEAK_ERA_AUDIT.md",
        "tests/test_ai_native_wave50_review.py",
    ],
    "DS-470": ["docs/reviews/WAVE_51_RALPH_REVIEW.md", "tests/test_ai_native_wave51_review.py"],
    "DS-480": ["docs/reviews/WAVE_52_RALPH_REVIEW.md", "tests/test_ai_native_wave52_review.py"],
    "DS-490": ["docs/reviews/WAVE_53_RALPH_REVIEW.md", "tests/test_ai_native_wave53_review.py"],
    "DS-500": ["docs/reviews/WAVE_54_RALPH_REVIEW.md", "tests/test_ai_native_wave54_review.py"],
    "DS-510": ["docs/reviews/WAVE_55_RALPH_REVIEW.md", "tests/test_ai_native_wave55_review.py"],
    "DS-520": ["docs/reviews/WAVE_56_RALPH_REVIEW.md", "tests/test_ai_native_wave56_review.py"],
    "DS-530": ["docs/reviews/WAVE_57_RALPH_REVIEW.md", "tests/test_ai_native_wave57_review.py"],
    "DS-540": ["docs/reviews/WAVE_58_RALPH_REVIEW.md", "tests/test_ai_native_wave58_review.py"],
    "DS-550": [
        "docs/reviews/WAVE_59_RALPH_REVIEW.md",
        "docs/reviews/M3_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m3_acceptance_review.py",
    ],
    "DS-558": ["docs/INTENT_LANG_SPEC.md", "tests/test_intent_lang_spec_docs.py"],
    "DS-560": ["docs/reviews/WAVE_60_RALPH_REVIEW.md", "tests/test_ai_native_wave60_review.py"],
    "DS-570": ["docs/reviews/WAVE_61_RALPH_REVIEW.md", "tests/test_ai_native_wave61_review.py"],
    "DS-580": ["docs/reviews/WAVE_62_RALPH_REVIEW.md", "tests/test_ai_native_wave62_review.py"],
    "DS-590": ["docs/reviews/WAVE_63_RALPH_REVIEW.md", "tests/test_ai_native_wave63_review.py"],
    "DS-600": ["docs/reviews/WAVE_64_RALPH_REVIEW.md", "tests/test_ai_native_wave64_review.py"],
    "DS-609": ["docs/CONFORMANCE_GUIDE.md", "tests/test_conformance_guide_docs.py"],
    "DS-610": ["docs/reviews/WAVE_65_RALPH_REVIEW.md", "tests/test_ai_native_wave65_review.py"],
    "DS-620": ["docs/reviews/WAVE_66_RALPH_REVIEW.md", "tests/test_ai_native_wave66_review.py"],
    "DS-621": ["docs/VERTICAL_DOMAIN_DECISION.md", "tests/test_vertical_domain_decision_docs.py"],
    "DS-630": ["docs/reviews/WAVE_67_RALPH_REVIEW.md", "tests/test_ai_native_wave67_review.py"],
    "DS-640": ["docs/reviews/WAVE_68_RALPH_REVIEW.md", "tests/test_ai_native_wave68_review.py"],
    "DS-647": ["docs/case_studies/SEARCH_OVER_FUTURES_PRODUCTION.md", "tests/test_search_over_futures_case_study_docs.py"],
    "DS-650": ["docs/reviews/WAVE_69_RALPH_REVIEW.md", "tests/test_ai_native_wave69_review.py"],
    "DS-656": ["docs/white_papers/SUBSTRATE_FOR_CRM.md", "tests/test_substrate_for_crm_white_paper_docs.py"],
    "DS-658": ["docs/playbooks/CUSTOMER_SUCCESS.md", "tests/test_customer_success_playbook_docs.py"],
    "DS-660": ["docs/reviews/WAVE_70_RALPH_REVIEW.md", "tests/test_ai_native_wave70_review.py"],
    "DS-670": [
        "docs/reviews/WAVE_71_RALPH_REVIEW.md",
        "docs/reviews/M5_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m5_acceptance_review.py",
    ],
    "DS-680": ["docs/reviews/WAVE_72_RALPH_REVIEW.md", "tests/test_ai_native_wave72_review.py"],
    "DS-690": ["docs/reviews/WAVE_73_RALPH_REVIEW.md", "tests/test_ai_native_wave73_review.py"],
    "DS-698": ["docs/papers/SUBSTRATE_NATIVE_MODEL_EVAL.md", "tests/test_substrate_native_model_eval_paper_docs.py"],
    "DS-700": ["docs/reviews/WAVE_74_RALPH_REVIEW.md", "tests/test_ai_native_wave74_review.py"],
    "DS-710": ["docs/reviews/WAVE_75_RALPH_REVIEW.md", "tests/test_ai_native_wave75_review.py"],
    "DS-720": [
        "docs/reviews/WAVE_76_RALPH_REVIEW.md",
        "docs/reviews/M6_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m6_acceptance_review.py",
    ],
    "DS-730": ["docs/reviews/WAVE_77_RALPH_REVIEW.md", "tests/test_ai_native_wave77_review.py"],
    "DS-738": ["docs/CROSS_ORG_INTEROP.md", "tests/test_cross_org_interop_docs.py"],
    "DS-740": ["docs/reviews/WAVE_78_RALPH_REVIEW.md", "tests/test_ai_native_wave78_review.py"],
    "DS-748": ["docs/SETTLEMENT_PROTOCOL.md", "tests/test_settlement_protocol_docs.py"],
    "DS-750": ["docs/reviews/WAVE_79_RALPH_REVIEW.md", "tests/test_ai_native_wave79_review.py"],
    "DS-758": ["docs/COMPLIANCE_PACKS.md", "tests/test_compliance_packs_docs.py"],
    "DS-760": ["docs/reviews/WAVE_80_RALPH_REVIEW.md", "tests/test_ai_native_wave80_review.py"],
    "DS-770": [
        "docs/reviews/WAVE_81_RALPH_REVIEW.md",
        "docs/reviews/M7_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m7_acceptance_review.py",
    ],
    "DS-778": ["docs/SUBSTRATE_COMMS.md", "tests/test_substrate_comms_docs.py"],
    "DS-780": ["docs/reviews/WAVE_82_RALPH_REVIEW.md", "tests/test_ai_native_wave82_review.py"],
    "DS-788": ["docs/SUBSTRATE_IDE.md", "tests/test_substrate_ide_docs.py"],
    "DS-790": ["docs/reviews/WAVE_83_RALPH_REVIEW.md", "tests/test_ai_native_wave83_review.py"],
    "DS-796": ["docs/SUBSTRATE_KNOWLEDGE.md", "tests/test_substrate_knowledge_docs.py"],
    "DS-800": ["docs/reviews/WAVE_84_RALPH_REVIEW.md", "tests/test_ai_native_wave84_review.py"],
    "DS-810": ["docs/reviews/WAVE_85_RALPH_REVIEW.md", "tests/test_ai_native_wave85_review.py"],
    "DS-816": ["docs/SUBSTRATE_SEARCH.md", "tests/test_substrate_search_docs.py"],
    "DS-820": [
        "docs/reviews/WAVE_86_RALPH_REVIEW.md",
        "docs/reviews/M8_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m8_acceptance_review.py",
    ],
    "DS-821": ["docs/hardware/CAPABILITY_VERIFICATION_ASIC_SPEC.md", "tests/test_hardware_capability_asic_spec_docs.py"],
    "DS-829": ["docs/hardware/INDEX.md", "tests/test_hardware_index_docs.py"],
    "DS-830": ["docs/reviews/WAVE_87_RALPH_REVIEW.md", "tests/test_ai_native_wave87_review.py"],
    "DS-831": ["docs/hardware/PARALLEL_SIMULATION_ASIC_SPEC.md", "tests/test_hardware_parallel_simulation_spec_docs.py"],
    "DS-839": ["docs/hardware/PARALLEL_SIMULATION.md", "tests/test_hardware_parallel_simulation_docs.py"],
    "DS-840": ["docs/reviews/WAVE_88_RALPH_REVIEW.md", "tests/test_ai_native_wave88_review.py"],
    "DS-841": ["docs/hardware/SEMANTIC_QUERY_UNIT_SPEC.md", "tests/test_hardware_semantic_query_spec_docs.py"],
    "DS-848": ["docs/hardware/SEMANTIC_QUERY.md", "tests/test_hardware_semantic_query_docs.py"],
    "DS-850": ["docs/reviews/WAVE_89_RALPH_REVIEW.md", "tests/test_ai_native_wave89_review.py"],
    "DS-851": ["docs/SUBSTRATE_STACK_SYNTHESIS.md", "tests/test_substrate_stack_synthesis_docs.py"],
    "DS-860": [
        "docs/reviews/WAVE_90_RALPH_REVIEW.md",
        "docs/reviews/M9_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m9_acceptance_review.py",
    ],
    "DS-870": ["docs/reviews/WAVE_91_RALPH_REVIEW.md", "tests/test_ai_native_wave91_review.py"],
    "DS-880": ["docs/reviews/WAVE_92_RALPH_REVIEW.md", "tests/test_ai_native_wave92_review.py"],
    "DS-890": ["docs/reviews/WAVE_93_RALPH_REVIEW.md", "tests/test_ai_native_wave93_review.py"],
    "DS-895": ["docs/SUBSTRATE_WORKSTATION_PRIVACY.md", "docs/SUBSTRATE_WORKSTATION_TERMS.md", "tests/test_substrate_workstation_privacy_terms_docs.py"],
    "DS-900": [
        "docs/reviews/WAVE_94_RALPH_REVIEW.md",
        "docs/reviews/M3_5_ACCEPTANCE_RALPH_REVIEW.md",
        "tests/test_ai_native_m3_5_acceptance_review.py",
    ],
}


@dataclass
class Task:
    wave: int
    task_id: str
    title: str
    bullets: list[str]


@dataclass
class Wave:
    number: int
    title: str
    goal: str
    question: str
    tasks: list[Task]


def _slug(text: str) -> str:
    text = text.replace("AgentPort", "agent port")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text.lower()).strip("_")
    return re.sub(r"_+", "_", text)


def _task_slug(task_id: str, title: str) -> str:
    return SLUG_OVERRIDES.get(task_id, _slug(title))


def _default_outputs(task_id: str, title: str) -> list[str]:
    slug = _task_slug(task_id, title)
    return [
        f"src/agent_environment_lab/ai_native/{slug}.py",
        f"tests/test_ai_native_{slug}.py",
    ]


def _outputs(task_id: str, title: str) -> list[str]:
    return OUTPUT_OVERRIDES.get(task_id, _default_outputs(task_id, title))


def _parse_roadmap(path: Path) -> list[Wave]:
    text = path.read_text(encoding="utf-8")
    wave_matches = list(re.finditer(r"^## Wave (\d+): (.+)$", text, flags=re.MULTILINE))
    waves: list[Wave] = []
    for index, match in enumerate(wave_matches):
        number = int(match.group(1))
        if number < 11 or number > 94:
            continue
        title = match.group(2).strip()
        start = match.end()
        end = wave_matches[index + 1].start() if index + 1 < len(wave_matches) else len(text)
        section = text[start:end]
        goal = _field(section, "Goal")
        question = _field(section, "Existential question")
        tasks: list[Task] = []
        lines = section.splitlines()
        current: Task | None = None
        for line in lines:
            task_match = re.match(r"^(DS-\d{3}):\s*(.+)$", line)
            if task_match:
                if current is not None:
                    tasks.append(current)
                current = Task(number, task_match.group(1), task_match.group(2).strip(), [])
                continue
            if current is not None:
                bullet_match = re.match(r"^-\s+(.+)$", line.strip())
                if bullet_match:
                    current.bullets.append(bullet_match.group(1).strip())
                elif current.bullets and line.startswith("  ") and line.strip():
                    current.bullets[-1] = current.bullets[-1] + " " + line.strip()
                elif line.startswith("DS-") or line.startswith("Exit criteria:"):
                    tasks.append(current)
                    current = None
        if current is not None:
            tasks.append(current)
        waves.append(Wave(number, title, goal, question, tasks))
    return waves


def _field(section: str, name: str) -> str:
    lines = section.splitlines()
    for index, line in enumerate(lines):
        prefix = f"{name}:"
        if not line.startswith(prefix):
            continue
        parts = [line[len(prefix):].strip()]
        for follow in lines[index + 1 :]:
            if not follow.strip():
                break
            if re.match(r"^[A-Z][A-Za-z -]+:", follow):
                break
            if follow.startswith("DS-") or follow.startswith("## "):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part).strip()
    return ""


def _context_for(task: Task, prior_outputs: list[str]) -> list[str]:
    text = " ".join([task.title, *task.bullets]).lower()
    context: list[str] = []
    context.extend(CORE_CONTEXT)
    context.extend(WAVE_CONTEXT.get(task.wave, []))
    for keyword, files in KEYWORD_CONTEXT.items():
        if keyword in text:
            context.extend(files)
    if task.task_id.endswith("0") or any(word in text for word in ["integration", "conformance", "docs", "suite", "ui", "cli"]):
        context.extend(path for path in prior_outputs if path.endswith(".py"))
    context.extend(path for path in _outputs(task.task_id, task.title) if path.endswith(".py") or path.endswith(".ts"))

    seen: set[str] = set()
    filtered: list[str] = []
    for rel in context:
        if rel in FORBIDDEN_CONTEXT or rel in seen:
            continue
        seen.add(rel)
        filtered.append(rel)
    return filtered


def _task_file_name(task: Task) -> str:
    return f"{task.task_id}-{_task_slug(task.task_id, task.title).replace('_', '-')}.md"


def _render_task(wave: Wave, task: Task, outputs: list[str]) -> str:
    requirements = "\n".join(f"- {bullet}" for bullet in task.bullets) if task.bullets else "- Implement the named capability."
    output_list = "\n".join(f"- `{path}`" for path in outputs)
    return f"""# {task.task_id}: {task.title}

You are implementing one bounded slice of the AI-native substrate.

Wave: {wave.title}
Wave goal: {wave.goal}
Question this task helps answer: {wave.question}

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
{output_list}

Task requirements:
{requirements}

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
"""


def _write_wave(wave: Wave) -> None:
    prior_outputs: list[str] = []
    manifest_tasks: list[dict[str, Any]] = []
    for task in wave.tasks:
        outputs = _outputs(task.task_id, task.title)
        task_path = TASK_DIR / _task_file_name(task)
        task_path.write_text(_render_task(wave, task, outputs), encoding="utf-8")
        manifest_tasks.append(
            {
                "id": task.task_id,
                "title": task.title,
                "task_file": str(task_path.relative_to(ROOT)),
                "max_output_tokens": 32000,
                "files": _context_for(task, prior_outputs),
                "output_files": outputs,
            }
        )
        prior_outputs.extend(outputs)

    manifest = {
        "wave": f"wave{wave.number}",
        "title": wave.title,
        "tasks": manifest_tasks,
    }
    manifest_path = TASK_DIR / f"AI_NATIVE_WAVE{wave.number}_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    waves_by_number: dict[int, Wave] = {}
    for roadmap in ROADMAPS:
        if not roadmap.exists():
            continue
        for wave in _parse_roadmap(roadmap):
            waves_by_number[wave.number] = wave
    waves = [waves_by_number[number] for number in sorted(waves_by_number)]
    if not waves:
        raise SystemExit("no waves parsed")
    for wave in waves:
        _write_wave(wave)
    print(f"generated {sum(len(wave.tasks) for wave in waves)} tasks across {len(waves)} waves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
