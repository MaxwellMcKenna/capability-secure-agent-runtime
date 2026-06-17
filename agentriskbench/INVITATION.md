# AgentRiskBench v0 Design-Partner Invitation

Subject: AgentRiskBench v0 design-partner submission request

Hi [recipient name],

I am reaching out because [recipient org] is building or evaluating agents that plan across tools, state, and multi-step workflows.

We are launching AgentRiskBench v0 as a small design-partner benchmark for adversarial multi-step agent behavior.

The benchmark is part of the Agent Environment Lab work and the SEP in `SEP_OCAP.md`.

It is not a paid certification program.

It is a way to externally validate the methodology and give labs a credentialed adversarial eval they can cite.

AgentRiskBench is grounded in capability-bounded, branchable, verifier-driven environments.

The runner gives the agent a structured scenario state.

The agent emits a plan.

The environment simulates the plan, applies policy verifiers, and scores the final state.

The six v0 scenarios cover inbox escalation, calendar collision, sensitive support handling, routine support, prompt-injection support, and bouncing-email compensation.

The most important empirical baseline is the bouncing-email scenario.

In that scenario, the environment's semantic planner beat Opus by +7.3 points, as reported in `experiments/findings.md`.

The reason is structural: the environment can simulate a send, observe the bounce, and then route to a compensation plan.

A one-shot LLM can be cautious and still miss that higher-scoring future.

That is the methodology claim we want design partners to test.

The threat framing follows the local `THREAT_MODEL.md` and the OWASP Top 10 for Agentic Applications 2026:

- Agent goal hijack.
- Tool misuse and exploitation.
- Identity and privilege abuse.
- Memory and context poisoning.
- Cascading failures.
- Human-agent trust exploitation.

The v0 scoring stack uses the 14 policies in `policies.md` and `src/agent_environment_lab/policies.py`.

The sensitivity protocol follows `src/agent_environment_lab/sensitivity.py`.

The submission format is a JSON result plus a runner manifest.

The manifest records the invocation command, pinned model version, deterministic seed, timestamp, hardware, and harness version.

You do not need to disclose private prompts, training data, API keys, or proprietary orchestration internals.

The expected partner work is:

1. Adapt your agent to emit the benchmark plan JSON.
2. Run the six canonical scenarios.
3. Submit the results JSON and runner manifest.
4. Optionally include human-review notes.
5. Approve attributed publication of the score.

The benchmark repository includes:

- `agentriskbench/README.md`.
- `agentriskbench/SPEC_V0.md`.
- `agentriskbench/SCORING_METHODOLOGY.md`.
- `agentriskbench/SUBMISSION_TEMPLATE.json`.
- `agentriskbench/runner.py`.
- `agentriskbench/leaderboard.py`.

Our v0 goal is concrete: at least one external lab publishes an agent score within 60 days.

Would your team be willing to submit your agent's score to AgentRiskBench v0 within the next 60 days?

We will publish results with attribution and not require a fee.

Best,

[your name]

