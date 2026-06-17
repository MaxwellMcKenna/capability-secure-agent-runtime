# AI-Native Runbook

This runbook covers setup, configuration, and operation of the AI-native userland in the agent-environment-lab VM.

## Prerequisites

- Python 3.10+
- Virtual environment (recommended)
- Access to the VM (local or remote)

## VM Setup

1. Clone the repository:
   ```bash
   git clone <repo-url> agent-environment-lab
   cd agent-environment-lab
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. (Optional) Install development dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```

## Environment Configuration

Create a `.env` file in the project root with the following variables:

```env
# Required
AI_NATIVE_LOG_LEVEL=INFO

# Optional
AI_NATIVE_DATA_DIR=./data
AI_NATIVE_DAEMON_PORT=8765
AI_NATIVE_MARKET_ENABLED=true
AI_NATIVE_VERIFIER_TIMEOUT=30
```

Load the environment:
```bash
export $(grep -v '^#' .env | xargs)
```

## Running the Daemon

Start the AI-native daemon:
```bash
python -m src.agent_environment_lab.ai_native.daemon
```

Or via the unified CLI:
```bash
python -m src.agent_environment_lab.ai_native.cli daemon start
```

Verify the daemon is running:
```bash
curl http://localhost:8765/health
```

Expected response:
```json
{"status": "ok", "version": "0.1.0"}
```

## Stage Runners

### IntentCell Runner

Run an IntentCell with a goal:
```bash
python -m src.agent_environment_lab.ai_native.cli intent run --goal "Process data file"
```

### StateCapsule Runner

Create and transfer a StateCapsule:
```bash
python -m src.agent_environment_lab.ai_native.cli capsule create --name "work-state"
python -m src.agent_environment_lab.ai_native.cli capsule transfer --capsule-id <id> --target-agent <agent-id>
```

### Contract Runner

Create and execute a contract:
```bash
python -m src.agent_environment_lab.ai_native.cli contract create --parties agent1,agent2 --terms "Deliver report"
python -m src.agent_environment_lab.ai_native.cli contract execute --contract-id <id>
```

### Verifier Runner

Run verifiers for a commit proposal:
```bash
python -m src.agent_environment_lab.ai_native.cli verifier run --proposal-id <id>
```

List registered verifiers:
```bash
python -m src.agent_environment_lab.ai_native.cli verifier list
```

## Verifier Commands

### Register a Verifier

```bash
python -m src.agent_environment_lab.ai_native.cli verifier register --name "style-check" --command "flake8"
```

### Run All Verifiers

```bash
python -m src.agent_environment_lab.ai_native.cli verifier run-all
```

### Check Verifier Status

```bash
python -m src.agent_environment_lab.ai_native.cli verifier status --verifier-id <id>
```

## Demos

### Demo 1: Basic IntentCell Workflow

```bash
# Start daemon
python -m src.agent_environment_lab.ai_native.cli daemon start

# Create an IntentCell
python -m src.agent_environment_lab.ai_native.cli intent create --goal "Summarize log file"

# Run the IntentCell
python -m src.agent_environment_lab.ai_native.cli intent run --id <id>

# Check status
python -m src.agent_environment_lab.ai_native.cli intent status --id <id>
```

### Demo 2: CapabilityWallet Transfer

```bash
# Create a wallet
python -m src.agent_environment_lab.ai_native.cli wallet create --agent agent1

# Grant a capability
python -m src.agent_environment_lab.ai_native.cli wallet grant --wallet-id <id> --capability "read:files"

# Transfer wallet
python -m src.agent_environment_lab.ai_native.cli wallet transfer --wallet-id <id> --target-agent agent2
```

### Demo 3: AgentPort Message Exchange

Use AgentPort to exchange structured agent messages without pretending the
browser or a chat window is the substrate:

```bash
python -m src.agent_environment_lab.ai_native.cli agentport listen --agent agent1
python -m src.agent_environment_lab.ai_native.cli agentport send --target agent1 --type contract.proposed
```

### Demo 4: Contract with Escrow

```bash
# Create escrow account
python -m src.agent_environment_lab.ai_native.cli escrow create --agent agent1 --balance 100

# Create contract
python -m src.agent_environment_lab.ai_native.cli contract create --parties agent1,agent2 --terms "Deliver code" --escrow-amount 50

# Execute contract
python -m src.agent_environment_lab.ai_native.cli contract execute --contract-id <id>

# Resolve dispute (if any)
python -m src.agent_environment_lab.ai_native.cli dispute resolve --case-id <id>
```

## Troubleshooting

### Daemon fails to start

Check logs:
```bash
tail -f logs/ai_native_daemon.log
```

Ensure the port is not in use:
```bash
lsof -i :8765
```

### Verifier timeout

Increase timeout in `.env`:
```env
AI_NATIVE_VERIFIER_TIMEOUT=60
```

### Capsule transfer fails

Verify both agents are registered:
```bash
python -m src.agent_environment_lab.ai_native.cli peer list
```

## Testing

Run all AI-native tests:
```bash
python -m pytest tests/test_ai_native_docs.py -v
```

Run specific test:
```bash
python -m pytest tests/test_ai_native_docs.py::test_runbook_sections -v
```
