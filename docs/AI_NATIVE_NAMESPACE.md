# AI-Native Namespace

This document defines the logical namespace for AI-native computer primitives in the agent-environment-lab. The namespace replaces human-centered abstractions (files, folders, processes, apps) with intent- and state-oriented objects that are directly meaningful to autonomous agents.

## Namespace Paths

All paths are relative to the root of the AI-native namespace, which is backed by SQLite storage and a CLI interface. In the future, this may be exposed via FUSE or 9P for direct filesystem access.

### `/intent`
Contains `IntentCell` objects. Each intent represents a persistent goal or task that an agent is working toward. Intents replace the concept of "processes" or "apps" — they are long-lived, stateful, and have a lifecycle (active, paused, completed, failed, revoked). Agents create intents to declare what they want to achieve, and the system tracks progress and history.

### `/state`
Contains `StateCapsule` objects. Each capsule is a transferable snapshot of live work state, including artifacts, entities, beliefs, and provenance. Capsules replace "files" and "folders" — they are self-contained units of context that can be exported, imported, and shared between agents or sessions.

### `/cap`
Short for "capabilities". This path holds capability records that define what actions an agent is authorized to perform. Capabilities replace traditional permission systems (ACLs, capabilities lists) with structured, auditable grants.

### `/agents`
Contains agent identity and configuration records. Each agent has a unique ID, metadata, and references to its active intents and state capsules. This replaces the concept of "user accounts" with agent-centric identity.

### `/affordances`
Lists available actions or tools that agents can invoke. Affordances are the interface between the agent and the environment — they replace system calls, APIs, and command-line tools with a unified, discoverable set of operations.

### `/instruments`
Contains executable instruments: reusable capabilities with manifests, input/output schemas, tests, verifier hooks, cost/risk metadata, and provenance. Instruments replace manually installed apps and opaque scripts with inspectable powers that agents can call, test, improve, and publish as affordances.

### `/contracts`
Holds agreement records between agents or between an agent and the system. Contracts replace configuration files, policy documents, and service-level agreements with machine-readable, enforceable terms.

### `/branches`
Contains versioned snapshots of state capsules or intents. Branches replace version control systems (git) with lightweight, intent-aware branching that preserves provenance and history.

### `/verifiers`
Contains verification rules and checkers. Verifiers replace testing frameworks, linters, and validators with declarative assertions that can be applied to intents, capsules, or contracts.

### `/events`
The global event log. Every state change across the namespace is recorded as an append-only event. This replaces traditional audit logs, syslog, and application logs with a unified, replayable event stream.

### `/oldworld`
A compatibility bridge to legacy human-centered abstractions. This path provides read-only access to traditional files, processes, and system state for migration and debugging purposes.

## Design Principles

- **Intent-first**: Agents declare what they want, not how to do it.
- **State as capsule**: Work state is portable, versioned, and self-describing.
- **Events as truth**: All state changes are recorded in an append-only log.
- **Replace, not wrap**: Each path replaces a human-centered concept with an AI-native equivalent.
- **Backend-agnostic**: The logical namespace is defined independently of storage; SQLite is the initial implementation, but FUSE/9P can be added later.

## Future Directions

- FUSE mount for direct filesystem access to the namespace.
- 9P protocol export for networked agent communication.
- Distributed namespace with replication and conflict resolution.
- Namespace-level access control and encryption.
