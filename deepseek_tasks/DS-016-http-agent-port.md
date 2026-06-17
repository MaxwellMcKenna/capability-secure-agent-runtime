id: DS-016
title: HTTP Agent Port server and client

Implement a networkable Agent Port v0 over HTTP so one machine can talk to
another without browser/email/SaaS.

Modify ONLY:
- src/agent_environment_lab/ai_native/agent_port_http.py
- src/agent_environment_lab/ai_native/__init__.py
- tests/test_ai_native_agent_port_http.py

Use stdlib only. No third-party deps.

Requirements:
- Use http.server, threading, urllib.request.
- Classes:
  - AgentPortHTTPServer
  - AgentPortHTTPClient
- Server wraps existing AgentPort/InProcessAgentTransport.
- Endpoints:
  - GET /health -> JSON {"ok": true}
  - POST /agents/register {"agent_id": "...", "secret": "hex-or-text"}
  - POST /messages/send {"sender_id","recipient_id","message_type","payload"}
  - GET /messages/receive?agent_id=... -> verified envelopes JSON
- Keep it local-test friendly:
  - bind to 127.0.0.1 by default
  - choose port 0 in tests
  - start() and stop()
  - server_url property
- Client methods:
  - health()
  - register_agent(agent_id, secret)
  - send(...)
  - receive(agent_id)
- Preserve signature verification semantics from AgentPort.
- Tests:
  - health works
  - register two agents
  - send contract.proposed from one to another over HTTP
  - receive verified envelope
  - tampered/raw invalid message path if you expose one, otherwise test unknown agent fails cleanly

Output full file blocks only.
=== DONE ===
