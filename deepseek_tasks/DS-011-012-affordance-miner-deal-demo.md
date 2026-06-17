id: DS-011-012
title: VM affordance miner and Two Computers Make A Deal demo

Implement the first VM-facing capability discovery and the first integrated
AI-native demo.

Modify ONLY these files:

- src/agent_environment_lab/ai_native/affordance_miner.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_affordance_miner.py
- run_ai_native_deal_demo.py
- tests/test_ai_native_deal_demo.py

Do not modify any other file.
Do not add dependencies.
Use only Python stdlib and existing ai_native modules.

Affordance Miner requirements:

- Classes:
  - Affordance
  - AffordanceMiner
- Affordance fields:
  - affordance_id
  - name
  - kind
  - command
  - input_schema
  - output_schema
  - reliability
  - cost
  - risk
  - required_capabilities
  - discovered_at
  - metadata
- Miner should discover:
  - python executable
  - git executable if available
  - unittest support
  - node/npm if available
  - repo test affordance when pyproject.toml or tests/ exists
- Use shutil.which and pathlib. No network.
- Methods:
  - discover(root: str | Path | None = None) -> list[Affordance]
  - to_manifest(affordances) -> dict

Deal demo requirements:

Create run_ai_native_deal_demo.py that demonstrates:

1. Create requester and provider agents using AgentPort.
2. Create an IntentCell.
3. Create a StateCapsule attached to that intent.
4. Issue a bounded CapabilityWallet grant for branch execution.
5. Create a Contract for provider work.
6. Send contract.proposed over AgentPort.
7. Provider accepts.
8. ShadowWorld creates a branch and runs a tiny verifier.
9. Contract proof is submitted and verified.
10. Contract settles fake credits.
11. StateCapsule is exported.

The demo should print clear PASS lines and exit 0.
No real money, no network, no external side effects outside temp dirs.

Tests:

- Miner discovers at least python and unittest.
- Manifest is deterministic enough for assertions.
- Deal demo main function returns/prints success without raising.
- Contract reaches settled state.
- Capsule export contains intent_id and provenance or artifact proving the deal.

Output format:

Reply ONLY with full file blocks in the exact format required by the runner:

=== FILE: relative/path.ext ===
<full file contents>
=== END FILE ===

After the final file block, append exactly:
=== DONE ===
