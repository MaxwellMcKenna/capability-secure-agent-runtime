# Coding-Agent Empirical Wedge Gate

This directory contains the day 14-28 empirical gate from `00-SYNTHESIS-v4.md`.

The question is narrow:

Does the mcpfs branch-and-verify loop produce measurable lift on real coding
tasks versus baseline coding agents?

The eval does not try to prove the whole substrate thesis.

It tests the coding-agent wedge before the v0 runtime build burn.

## Decision Rule

The v4 gate opens only if both conditions hold:

1. Treatment lifts cost-adjusted solve rate by at least 10%.
2. Treatment does not increase regression count.

The report prints this in the first screen:

`Treatment lifts cost-adjusted solve rate by X% (gate threshold: >=10%)`

`Regression delta: Y (gate threshold: <=0)`

If lift is below 5%, or if lift arrives with extra regressions, v4 says to
pivot the wedge before committing to the coding-agent v0 build.

## What Is Being Compared

Baseline runs use ordinary coding-agent CLI invocations:

- Claude Code via `claude`
- Cursor agent mode via `cursor`
- Codex CLI via `codex`

Treatment runs use the same agent invocation shape, but under the lab's
capability-bounded treatment wrapper:

- capability-gated tool authority
- speculative branch accounting
- verifier-driven pass/fail criteria
- highest-scoring plan commits

The scaffold imports these authority sources from the day-10 package:

- `src/agent_environment_lab/capabilities.py`
- `src/agent_environment_lab/mcp_middleware.py`

It does not modify those files.

## Why This Exists

The lab's earlier non-code workflow result is evidence for the general
substrate thesis.

It is not automatic evidence that coding agents improve.

Coding agents already have files, tests, git, sandboxes, and rollback.

The empirical gate prevents confusing a plausible transfer mechanism with a
measured coding wedge.

## Directory Layout

- `harness.py` contains dataclasses, runners, usage parsing, and comparison math.
- `run_eval.py` is the CLI entry point.
- `tasks/` contains starter task JSON files.
- `tests/test_harness.py` tests the harness with synthetic data only.

## Starter Tasks

The scaffold includes five starter tasks across three repos:

- Flask-AppBuilder login no-cache regression fix.
- Flask-AppBuilder OAuth `next` escaping regression fix.
- fastapi-utils camel-case helper feature.
- fastapi-utils `repeat_every(max_repetitions=0)` feature.
- p-queue pending/active accounting refactor.

These are seed tasks, not the full day-28 benchmark.

The v4 plan calls for 20-50 real repo tasks across at least three repos.

Use these five to shake out the harness, then expand the task set before
treating the gate as decision-grade.

## Requirements

The harness uses only the Python standard library plus the existing lab code.

You need the external CLIs installed for whatever agents you run:

- `claude`
- `cursor`
- `codex`
- any local mcpfs treatment wrapper command you configure

You also need whatever each cloned repo needs to run its tests:

- Python and pytest for Python repos
- Node.js and npm for TypeScript repos
- repo-specific package managers when the task requires them

The scaffold does not install dependencies for cloned repos.

That is deliberate; the eval should report real operational friction.

## API Keys

Set API keys in your shell before running the eval.

The scaffold documents these expected variables but does not read or validate
them directly:

- `ANTHROPIC_API_KEY`
- `OPENAI_API_KEY`
- `CURSOR_API_KEY` if your Cursor setup requires one

Agent CLIs own their own authentication behavior.

## Basic Run

From the `eval/coding_agent_eval/` directory:

```bash
python3 run_eval.py \
  --tasks tasks/ \
  --baselines claude_code \
  --treatment mcpfs \
  --output results/$(date -u +%Y%m%dT%H%M%SZ)/
```

The command clones repos into the output directory, runs each selected baseline,
runs the treatment, captures diffs and run JSON, then writes `REPORT.md`.

Do not run this without real API keys and a budget.

## Configuring Agents

Pass `--config agents.json` to override default commands.

Example:

```json
{
  "agents": {
    "claude_code": {
      "command": ["claude", "--print"],
      "prompt_stdin": true,
      "usage_adapter": "claude_code"
    },
    "codex": {
      "command": ["codex", "exec", "--stdin"],
      "prompt_stdin": true,
      "usage_adapter": "codex"
    },
    "mcpfs": {
      "command": ["python3", "-m", "agent_environment_lab.cli"],
      "prompt_stdin": true,
      "usage_adapter": "codex"
    }
  }
}
```

Command arguments can use these placeholders:

- `{task_id}`
- `{working_dir}`
- `{prompt_file}`
- `{run_dir}`

## Task Format

Tasks are JSON files with this schema:

```json
{
  "task_id": "repo_short_name",
  "repo_url": "https://github.com/org/repo.git",
  "base_commit": "sha-or-tag",
  "prompt": "Instruction given to the agent.",
  "success_criteria": ["python3 -m pytest tests/test_file.py -k focused_test"],
  "max_diff_lines": 100,
  "time_budget_seconds": 1800,
  "language_stack": "python"
}
```

Success criteria may be shell commands.

If a criterion is just a pytest selector, the harness runs it as
`python3 -m pytest <selector>`.

For feature tasks, the prompt should require the agent to add the named test.

That keeps the success criteria concrete even when the test does not exist at
the base commit.

## Outputs

Each run captures:

- stdout and stderr
- a git diff patch
- a serialized `Run` object
- verification logs for each success criterion

The aggregate output is:

- `runs.json`
- `runs/<run_id>.json`
- `REPORT.md`

The report has aggregate stats first because that is what the day-28 decision
rests on.

## Metrics

Cost-adjusted solve rate is computed as:

`solved_runs / (token_cost_usd + wall_clock_hours)`

When an agent emits a real cost field, the harness uses it.

Otherwise it uses a configurable token-cost proxy in `Comparator`.

Regression count is currently the number of failed verification commands.

That is a practical scaffold proxy for "tests broken vs added".

For decision-grade runs, add pre/post full-suite accounting or CI-derived
regression classification.

Latency to first commit is inferred from git commit timestamps when the agent
creates commits.

Latency to passing state is the wall-clock duration when all success criteria
pass.

Plan branch count is recorded by the treatment runner.

Human review score is a 0-5 field on `Run`.

The harness initializes it to 0.0.

For decision-grade runs, fill it from a blind human review rubric or a separate
review process after the diffs are captured.

## Interpreting The Gate

Gate open:

- aggregate lift is at least 10%
- regression delta is less than or equal to zero
- review scores do not reveal obvious quality debt

If the gate opens, v4 says the coding-agent wedge is real enough to push toward
coding-agent makers and proceed with the v0 runtime build.

Gate closed:

- lift is below 5%, or
- lift is between 5% and 10% and noisy, or
- treatment increases regressions

If the gate closes, v4 says to pivot the wedge before the v0 burn.

The preferred pivots in the synthesis are support-queue or CRM, where the
verifier-rich branch-and-verify mechanism transfers more directly.

## Testing The Harness

The harness tests do not call model APIs and do not clone repos.

From the repo root:

```bash
PYTHONPATH=src python3 -m unittest discover
```

To run only these tests:

```bash
PYTHONPATH=src python3 -m unittest discover eval/coding_agent_eval/tests
```

## Known Scaffold Limits

The treatment runner is a scaffold around the capability authority sources.

The real mcpfs wrapper command still has to route agent tool calls through the
middleware at runtime.

The current regression metric is a verification-failure proxy.

The current human review score is a field to be filled by a reviewer.

Those two items are the remaining measurement-design work before the eval is
decision-grade.
