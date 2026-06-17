id: DS-038
title: Local device affordance bus

Implement a local device/resource affordance bus for VM resources.

Modify ONLY:
- src/agent_environment_lab/ai_native/device_bus.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_device_bus.py

Use stdlib only.

Requirements:
- Dataclasses: DeviceAffordance, ResourceSnapshot.
- Discover CPU count, memory if available from /proc/meminfo, disk usage, network hostname, python executable.
- Expose semantic affordances: compute_cpu, store_bytes, run_python, read_clock.
- Tests assert stable fields and no network dependency.

Output full file blocks only, then === DONE ===
