# AI-Native Conformance Suite

This document defines the conformance specification for external implementations
of the AI-native primitives. Implementations must satisfy all required
`ConformanceCase` entries to be considered compliant.

## Primitives

The following primitives are required:

| Primitive    | Description                                      |
|--------------|--------------------------------------------------|
| intent       | Persistent goal actor (replaces "app/process")   |
| capsule      | Transferable live work state (replaces "file/folder") |
| capability   | Intent-bound capability wallet bridge            |
| contract     | Work between agents as a first-class state machine |
| branch       | Branch-before-commit execution environment       |
| verifier     | Test/proof/check units                           |
| market       | Fake-credit market for AI-native capabilities    |
| ledger       | Causal event log (replaces ordinary logs)        |

## Expected Behaviors

Each primitive must expose the following behaviors:

### intent
- `create_intent` — Create a new intent with a goal and optional parameters.
- `cancel_intent` — Cancel an existing intent by ID.
- `query_intent_status` — Query the current status of an intent.

### capsule
- `create_capsule` — Create a new state capsule with initial data.
- `read_capsule` — Read the current state of a capsule.
- `update_capsule` — Update the data in a capsule, incrementing version.
- `delete_capsule` — Delete a capsule by ID.
- `transfer_capsule` — Transfer ownership of a capsule to another agent.

### capability
- `grant_capability` — Grant a capability to an agent.
- `revoke_capability` — Revoke a previously granted capability.
- `verify_capability` — Verify whether an agent holds a specific capability.

### contract
- `create_contract` — Create a new contract between two agents.
- `fulfill_contract` — Mark a contract as fulfilled by the responsible party.
- `dispute_contract` — Raise a dispute on a contract.
- `query_contract` — Query the current state of a contract.

### branch
- `create_branch` — Create a new branch from a base state.
- `commit_branch` — Commit changes on a branch.
- `merge_branch` — Merge a branch into its base.
- `list_branches` — List all branches.

### verifier
- `register_verifier` — Register a new verifier function.
- `run_verification` — Run a registered verifier against data.
- `list_verifiers` — List all registered verifiers.

### market
- `list_asset` — List an asset on the market.
- `place_bid` — Place a bid on a listed asset.
- `accept_bid` — Accept a bid on a listing.
- `query_market` — Query active listings and bids.

### ledger
- `append_event` — Append a new event to the causal ledger.
- `query_events` — Query events from the ledger by filter.
- `verify_chain` — Verify the integrity of the event chain.

## ConformanceCase Dataclass

Each conformance case is defined by the `ConformanceCase` dataclass:

- `primitive` — The primitive name (must be one of the eight above).
- `behavior` — The behavior being tested (must be in the expected behaviors list for that primitive).
- `description` — Human-readable description of the test.
- `input_example` — Example input (JSON-serializable).
- `expected_output_example` — Example expected output (JSON-serializable).
- `required` — If True, this case is mandatory for conformance.

## Export Functions

The `conformance.py` module provides:

- `export_primitive_list()` — Returns the list of required primitive names.
- `export_expected_behaviors()` — Returns the dict of primitive -> expected behaviors.
- `export_cases_as_dicts()` — Returns all default conformance cases as JSON-serializable dicts.
- `export_cases_as_json()` — Returns all default conformance cases as a JSON string.
- `validate_conformance_spec(spec)` — Validates a conformance spec dict and returns a list of error messages.

## Usage

```python
from agent_environment_lab.ai_native.conformance import (
    export_primitive_list,
    export_expected_behaviors,
    export_cases_as_json,
    validate_conformance_spec,
)

# Get the list of required primitives
primitives = export_primitive_list()

# Get expected behaviors
behaviors = export_expected_behaviors()

# Export all cases as JSON
json_str = export_cases_as_json()

# Validate an external implementation spec
errors = validate_conformance_spec(my_spec)
if errors:
    print("Conformance errors:", errors)
else:
    print("Spec is conformant")
```
