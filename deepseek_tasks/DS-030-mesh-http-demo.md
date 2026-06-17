id: DS-030
title: HTTP mesh demo

Build a demo using HTTP Agent Port and AIDaemon HTTP.

Modify ONLY:
- run_ai_native_http_mesh_demo.py
- tests/test_ai_native_http_mesh_demo.py

Use stdlib only and existing ai_native modules.

Requirements:
- main() -> int and run_demo() -> dict summary.
- Start two local HTTP AgentPort servers on 127.0.0.1:0.
- Register agents, send contract.proposed, receive verified.
- Start AIDaemonHTTPServer, create intent/capsule/grant/tick over HTTP.
- Print PASS lines and final JSON.
- Tests assert run_demo succeeds and no server thread leaks by stop().

Output full file blocks only, then === DONE ===
