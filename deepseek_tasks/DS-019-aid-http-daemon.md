id: DS-019
title: AIDaemon HTTP governance API

Expose the AIDaemon through a local HTTP API for machine-native control.

Modify ONLY:
- src/agent_environment_lab/ai_native/daemon_http.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_daemon_http.py

Use stdlib only.

Requirements:
- Classes:
  - AIDaemonHTTPServer
  - AIDaemonHTTPClient
- Server wraps AIDaemon.
- Endpoints:
  - GET /health
  - GET /status
  - POST /intent/create
  - GET /intent/list
  - POST /capsule/create
  - POST /grant/issue
  - POST /affordances/discover
  - POST /tick
  - GET /namespace/list?prefix=...
  - GET /ledger/replay
- JSON only.
- start()/stop()/server_url.
- Tests:
  - server health/status
  - create intent through HTTP and see it in status/namespace
  - create capsule through HTTP
  - issue grant through HTTP
  - tick through HTTP
  - ledger replay returns events

Output full file blocks only.
=== DONE ===
