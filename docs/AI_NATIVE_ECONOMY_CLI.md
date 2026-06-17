# AI-Native Economy CLI

## Overview

The Economy CLI provides inspectable views into the AI-native economy primitives: market listings and bids, contracts, escrow accounts, dispute cases, and reputation scores. It is a read-only interface designed for debugging, auditing, and monitoring the state of the agent economy.

## Usage

```
python -m agent_environment_lab.ai_native.economy_cli --root <data_dir> <domain> <command> [options]
```

All commands output JSON to stdout. Exit code 0 indicates success; exit code 1 indicates an error.

## Global Options

| Option | Default | Description |
|--------|---------|-------------|
| `--root` | `./aid_data` | Root directory for daemon data (contains `market.db`, `contracts.db`, `escrow.db`, `disputes.db`, `reputation.db`) |

## Domains and Commands

### Market

#### `market listings`

List market listings with optional filters.

```
economy_cli --root ./aid_data market listings [--status STATUS] [--seller SELLER_ID]
```

**Options:**
- `--status`: Filter by listing status (e.g., `active`, `completed`, `in_progress`)
- `--seller`: Filter by seller agent ID

**Example output:**
```json
{
  "listings": [
    {
      "listing_id": "abc-123",
      "seller_id": "agent-1",
      "affordance_name": "code_review",
      "description": "Review Python code for bugs",
      "price": 50.0,
      "currency": "FCT",
      "required_capabilities": ["code_review", "python"],
      "verifier": "verifier-1",
      "status": "active",
      "created_at": "2024-01-01T00:00:00.000000Z"
    }
  ],
  "count": 1
}
```

#### `market bids`

List bids for a specific listing.

```
economy_cli --root ./aid_data market bids --listing-id LISTING_ID
```

**Options:**
- `--listing-id` (required): The listing ID to query bids for

#### `market events`

List lifecycle events for a market listing.

```
economy_cli --root ./aid_data market events --listing-id LISTING_ID
```

**Options:**
- `--listing-id` (required): The listing ID to query events for

### Contract

#### `contract list`

List contracts with optional state filter.

```
economy_cli --root ./aid_data contract list [--state STATE]
```

**Options:**
- `--state`: Filter by contract state (e.g., `draft`, `offered`, `accepted`, `running`, `settled`, `disputed`)

#### `contract get`

Get a single contract by ID.

```
economy_cli --root ./aid_data contract get --contract-id CONTRACT_ID
```

**Options:**
- `--contract-id` (required): The contract ID

#### `contract events`

List lifecycle events for a contract.

```
economy_cli --root ./aid_data contract events --contract-id CONTRACT_ID
```

**Options:**
- `--contract-id` (required): The contract ID

#### `contract proofs`

List proofs submitted for a contract.

```
economy_cli --root ./aid_data contract proofs --contract-id CONTRACT_ID
```

**Options:**
- `--contract-id` (required): The contract ID

### Escrow

#### `escrow account`

Get the escrow account balance for an agent.

```
economy_cli --root ./aid_data escrow account --agent-id AGENT_ID
```

**Options:**
- `--agent-id` (required): The agent ID

#### `escrow holds`

List escrow holds (placeholder - requires EscrowLedger extension).

```
economy_cli --root ./aid_data escrow holds
```

### Dispute

#### `dispute list`

List dispute cases (placeholder - requires DisputeResolver extension).

```
economy_cli --root ./aid_data dispute list
```

#### `dispute get`

Get a single dispute case by ID, including resolution if resolved.

```
economy_cli --root ./aid_data dispute get --case-id CASE_ID
```

**Options:**
- `--case-id` (required): The dispute case ID

### Reputation

#### `reputation score`

Get the reputation score and summary for an agent.

```
economy_cli --root ./aid_data reputation score --agent-id AGENT_ID
```

**Options:**
- `--agent-id` (required): The agent ID

**Example output:**
```json
{
  "agent_id": "agent-1",
  "score": 15.5,
  "summary": {
    "score": 15.5,
    "successes": 10,
    "failures": 2,
    "total_events": 12
  }
}
```

#### `reputation history`

Get the full reputation event history for an agent.

```
economy_cli --root ./aid_data reputation history --agent-id AGENT_ID
```

**Options:**
- `--agent-id` (required): The agent ID

## Error Handling

All commands return JSON with an `error` key on failure:

```json
{
  "error": "Contract 'nonexistent-id' not found"
}
```

Exit code 1 indicates an error condition.

## Data Directory Structure

The CLI expects the following SQLite database files in the `--root` directory:

| File | Backend | Created By |
|------|---------|------------|
| `market.db` | `AgentMarket` | Market operations |
| `contracts.db` | `ContractStore` | Contract operations |
| `escrow.db` | `EscrowLedger` | Escrow operations |
| `disputes.db` | `DisputeResolver` | Dispute operations |
| `reputation.db` | `ReputationLedger` | Reputation operations |

If a database file does not exist, the corresponding backend will create it on first access.

## Implementation Notes

- All views are read-only; no mutation commands are exposed.
- The CLI uses the same backend classes as the rest of the AI-native substrate (`AgentMarket`, `ContractStore`, `EscrowLedger`, `DisputeResolver`, `ReputationLedger`).
- Some commands (market bids, escrow holds, dispute list) return placeholder responses because the underlying backends do not yet expose the required query methods. These will be implemented in future waves.
- Output is always valid JSON with `indent=2` for readability.
