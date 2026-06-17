id: DS-039
title: Legacy command sandbox adapter

Implement a capability-gated command sandbox wrapper.

Modify ONLY:
- src/agent_environment_lab/ai_native/command_sandbox.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_command_sandbox.py

Use stdlib only.

Requirements:
- Dataclasses: CommandResult, CommandPolicy.
- Allows argv-list commands in working dir, shell=False.
- Deny blocked commands: rm, shutdown, reboot, curl, wget by default.
- Timeout support, env allowlist.
- Optional CapabilityWallet grant check for action "execute".
- Tests: allowed echo/python, blocked rm, timeout, env allowlist.

Output full file blocks only, then === DONE ===
