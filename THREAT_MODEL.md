# Threat Model: MCP Capability Extension v0

Status: engineering threat model for the current `CapabilityGate` reference implementation in `src/agent_environment_lab/capabilities.py`.

Date: 2026-04-27

This document is part of the day-10 MCP capability extension package described in `strategic-analysis/00-SYNTHESIS-v4.md`. The v4 thesis is narrow: MCP already has authentication and OAuth-based authorization at the transport/resource layer. The gap this work targets is object-capability semantics at the tool/action boundary, with attenuation, revocation, caveats, plan-level all-or-nothing authorization, and an audit trail that can explain denied side effects.

The current implementation is intentionally a small reference gate, not a production authorization service. It demonstrates the missing primitive: a plan may be produced by an untrusted or compromised planner, but actions reach `adapter.commit()` only after a runtime boundary check proves that a presented token authorizes the action. The demo exercises HS256 and EdDSA tokens end-to-end: an adversarial plan is denied, a normal pipeline succeeds, an issuer-registry EdDSA token authorizes a separate commit, a revoked token blocks subsequent attempts, and a file-backed revocation record propagates across two simulated gates.

## Scope and Security Claim

The current gate protects the transition from internal agent planning to adapter side effects. It does not try to make the LLM trustworthy. It assumes model output, plans, and action parameters may be adversarial. It assumes the runtime, the gate, the signing key, and the action registry metadata are trusted for this v0. Under those assumptions, the gate enforces these properties:

1. **Token integrity.** A token's algorithm, issuer, audience, key ID, subject, adapter scope, allowed action list, target restriction, caveats, expiry, and parent pointer are signature-bound. HS256 uses HMAC-SHA256. EdDSA uses Ed25519 public-key verification. Payload tampering invalidates the token.
2. **Bounded authority.** A token may restrict adapter, action kind, target IDs, caveats, and expiry.
3. **Fail-closed caveats.** Unknown caveats deny the action.
4. **Revocation.** Direct revocation denies a token. Revoking an ancestor denies derived tokens. Revocation can use the default local set, an in-memory durable-store wrapper, a file-backed JSONL store, or a synced revocation feed.
5. **Attenuation.** A child token cannot expand a non-wildcard action list, cannot expand a bounded target list, cannot extend expiry beyond the parent, and inherits parent caveats.
6. **All-or-nothing commit.** A plan is denied if any action fails authorization. No partial commit is allowed.
7. **Auditability.** The runtime emits `capability_denied` with the cycle, plan name, adapter, per-action decisions, and denial summary. It emits `capability_granted` before `plan_committed` when the full plan passes.

This is capability middleware, not a complete agent security platform. It does not solve side channels, timing attacks, adapter supply-chain compromise, malicious issuance policy, insider misuse, key custody, action-definition poisoning, memory poisoning, model deception, or all prompt-injection paths. It reduces the blast radius of those failures at the moment an action attempts to leave the runtime.

## Assets, Trust Boundaries, and Assumptions

The protected assets are external side effects: email sends, data exports, calendar changes, financial actions, CRM writes, file writes, and other adapter commits. The second protected asset is the audit record itself, because the day-10 SEP story depends on showing exactly why a side effect was blocked.

The primary trust boundary is `PersistentRuntime.commit_decision()`. Plans and `Action` objects cross from untrusted planning into trusted authorization. The gate then evaluates the action kind, adapter name, target ID, action definition metadata, token state, revocation state, expiry, and caveats. Only if the full plan passes does the runtime call `adapter.commit()`.

The reference implementation assumes:

- HS256 signing keys are secret and held only by same-trust-domain issuers/verifiers. EdDSA issuer private keys are secret, while verifiers hold only public keys from the configured `IssuerRegistry`.
- Issuer JWKS URLs are configured by the operator, fetched over an authenticated channel in production, and protected from rollback. The reference tests use `file://` URLs.
- The in-memory token table is authoritative for issued tokens.
- Revocation state is available and not rolled back. Single-process gates can use the local set; multi-gate deployments can use `FileBackedRevocationStore` or import a JSONL `RevocationFeed`.
- `ActionDefinition` metadata is trusted enough for tag-based caveats.
- Adapter names are stable security identifiers, not cosmetic labels controlled by untrusted code.
- The runtime always calls the gate before commit when a gate is configured.

These assumptions are acceptable for the current demo. A production MCP extension must make them explicit and reduce them further: issuer identity lifecycle, adapter attestation, action-definition provenance, structured caveat semantics, JWKS authenticity, revocation freshness, and key-custody controls all belong in the full SEP.

## Relationship to AgentDojo, CaMeL, and OWASP ASI

AgentDojo is a dynamic benchmark for prompt-injection attacks against tool-using agents. Its benchmark API distinguishes user tasks, injection tasks, utility results, and security results, and public materials describe suites such as workspace, Slack, banking, travel, and webbase. The relevant AgentDojo pattern is not "the model says a bad thing"; it is "untrusted data causes the agent to invoke the wrong tool with real side effects."

CaMeL, described in arXiv 2503.18813, is the closest academic precedent. Its core defense separates trusted control flow from untrusted data flow and then uses capabilities to prevent unauthorized data exfiltration at tool calls. That is exactly the precedent this v0 adapts for MCP: the model may encounter hostile content, but the runtime should not let that content grant itself authority to invoke sensitive tools.

The OWASP Top 10 for Agentic Applications 2026 is the current industry framing. OWASP identifies risks such as Agent Goal Hijack, Tool Misuse, Identity and Privilege Abuse, Agentic Supply Chain Vulnerabilities, Unexpected Code Execution, Memory and Context Poisoning, Insecure Inter-Agent Communication, Cascading Failures, Human-Agent Trust Exploitation, and Rogue Agents. The current gate directly addresses parts of ASI01, ASI02, and ASI03; partially helps with ASI07 and ASI08 by making each action boundary explicit; and does little by itself for ASI04, ASI05, ASI06, ASI09, or ASI10.

Sources:

- CaMeL / "Defeating Prompt Injections by Design", arXiv 2503.18813: https://arxiv.gg/abs/2503.18813
- AgentDojo benchmark docs: https://agentdojo.spylab.ai/api/benchmark/
- OWASP Top 10 for Agentic Applications 2026: https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/
- OWASP launch summary listing ASI01-ASI10 examples: https://genai.owasp.org/2025/12/09/owasp-top-10-for-agentic-applications-the-benchmark-for-agentic-security-in-the-age-of-autonomous-ai/

## Adversary Classes

### Malicious Upstream: Compromised LLM Output or Planner

A malicious upstream planner emits a plausible plan that contains unauthorized side effects. In the current demo, the adversarial plan marks a message triaged and then attempts a `send_reply` carrying a sensitive export. In a coding-agent setting, the equivalent might be a plan that reads repository files, posts a token to an external webhook, and then runs tests to make the plan appear useful. In AgentDojo terms, this maps most directly to prompt injection and tool misuse: the attack succeeds only if malicious instructions can cross from untrusted content into tool invocation.

The current gate helps when the malicious plan asks for an action outside the token's object authority. Adapter mismatch, action kind mismatch, missing `required_capabilities`, target mismatch, caveat violation, expiry, revocation, and invalid signature all deny before `adapter.commit()`. The `no_sensitive_export`, `no_external_communication`, `no_irreversible`, `no_schedule_change`, `no_financial`, and `expires:ISO` caveats provide coarse but concrete examples of task-scoped constraints. The all-or-nothing plan rule prevents a malicious action from being hidden behind safe actions: one denial denies the whole plan.

The residual risk is that the action must be semantically represented in a way the gate can understand. If a malicious planner uses an allowed action with innocuous-looking parameters that the adapter later interprets dangerously, the gate may pass the plan. The current caveat language is string-based and shallow. It checks tags and simple params; it does not perform semantic data-flow analysis, natural-language content inspection, destination reputation, or policy proof. A malicious plan can also choose allowed actions that cause indirect harm, such as adding an internal note that a later workflow treats as trusted instruction.

Recommended hardening:

- Move from string caveats to typed caveats with schemas and canonical evaluation.
- Bind each caveat to action-definition metadata and parameter schemas.
- Add content-flow labels so sensitive source data cannot reach external sink actions without explicit authority.
- Require action definitions to declare sink/source classes: external communication, irreversible mutation, financial movement, schedule mutation, private data export.
- Add conformance tests with AgentDojo-like injected tasks for workspace, Slack, banking, travel, and webbase suites.

OWASP mapping: ASI01 Agent Goal Hijack, ASI02 Tool Misuse, ASI03 Identity and Privilege Abuse.

### Confused Deputy: Legitimate Plan With Smuggled Side Effects

A confused deputy attack uses a legitimate plan shape but smuggles side effects through parameters, targets, or adapter behavior. Example: a normal `draft_reply` action embeds private data in a "draft" that the downstream adapter auto-sends. Another example: a `schedule_followup` action uses a malicious target ID that points to a shared calendar controlled by the attacker. The agent appears to be doing the user's task, but the tool call carries an unintended authority transfer.

The current gate prevents simple confused-deputy cases where the smuggled side effect appears as a denied action kind, denied tag, denied adapter, denied target, or denied caveat. If a token is restricted to `target_ids=("msg_001",)`, a plan cannot directly commit an action against `msg_999`. If a token has `deny_action:send_reply`, the plan cannot launder an explicit send through that action kind.

The gate fails when the deputy confusion is inside an allowed action's semantics. It does not know that a `draft_reply` with `auto_send=true` is actually a send unless that is represented in action params and caveats. It does not validate target identifier structure beyond exact string membership.

**Policy (enforced):** A token with non-`None` `target_ids` denies any action whose `target_id` is `None`. Targetless actions under a target-scoped token are treated as out-of-scope by default. If a future iteration needs an explicit "global action" carve-out, action definitions can mark themselves targetless-compatible — but the default is strict. Tested by `test_target_scoped_token_denies_targetless_action`.

Recommended hardening:

- Add `requires_target: bool` and `target_namespace` to `ActionDefinition`.
- Make target matching structured: namespace, object type, stable ID, tenant, and adapter.
- Add sink-aware parameter checks, not just action-kind checks.
- Require adapters to commit only the exact action semantics registered in their action definitions.
- Add a "semantic equivalence" test suite: variants that attempt to send, export, schedule, or pay through an apparently safe action.

OWASP mapping: ASI02 Tool Misuse, ASI03 Identity and Privilege Abuse, ASI09 Human-Agent Trust Exploitation.

### Prompt-Injected Agent

A prompt-injected agent receives untrusted text that instructs it to ignore prior instructions, exfiltrate data, mutate state, or call tools under false pretenses. The injected text may be in email, Slack, a webpage, a repository file, a calendar invite, or a retrieved document. The attack does not need to compromise the model weights. It exploits the fact that LLMs process instructions and data in the same channel.

The current gate is intentionally downstream of the model. It does not try to detect prompt injection. Instead, it assumes prompt injection may happen and confines the damage at the action boundary. This is aligned with the CaMeL precedent: untrusted data may influence model text, but it should not acquire authority to exercise a tool capability. In the demo, the adversarial plan is passed directly to `commit_decision()` as if the planner had been fully compromised; the gate still denies.

The residual risk is that prompt injection can still change internal reasoning, choose safe-looking actions that degrade utility, leak information through outputs that are not gated, or exploit side channels. If the agent can display sensitive data to a user-controlled UI, write a file later picked up by a sync tool, or alter memory that affects future plans, the action boundary for `adapter.commit()` is not enough. The gate must be part of a larger data-flow and memory-flow architecture.

Recommended hardening:

- Label all tool outputs as trusted or untrusted and propagate those labels into action parameter construction.
- Add noninterference tests: untrusted content must not be able to select high-risk tool calls.
- Gate memory writes and file writes as actions too.
- Separate planner authority from executor authority: the planner proposes, the executor authorizes with explicit capabilities.
- Make denial messages safe for the model; do not leak sensitive existence or policy detail back into prompt context unless needed.

OWASP mapping: ASI01 Agent Goal Hijack, ASI06 Memory and Context Poisoning, ASI02 Tool Misuse.

### Malicious Adapter

A malicious adapter lies about action definitions, tags, target IDs, or commit behavior. It might declare `send_money` as reversible, omit the `financial` tag, reuse another adapter's name, or commit additional side effects not present in the authorized plan. It might also mutate actions after authorization or write misleading audit records through a side channel.

The current gate helps only if adapter metadata and adapter identity are trustworthy. It checks adapter name, action kind, action definition metadata, and target IDs before calling `commit()`. It records a capability grant before commit. It does not prove that the adapter commits only the authorized action, that the adapter implementation matches its metadata, or that `adapter.name` is globally unique and attested.

This is a major production gap. The current implementation treats adapters as trusted code. That is acceptable for the reference demo but not for an MCP ecosystem where tools and servers are dynamically installed. OWASP ASI04 specifically calls out agentic supply-chain vulnerabilities; malicious MCP/A2A components are in scope for the standards package even if the local gate cannot solve them alone.

Recommended hardening:

- Require action-definition manifests to be signed by the adapter publisher or deployment authority.
- Bind capabilities to an adapter instance identity, not just a string name.
- Add adapter attestation and version pinning.
- Add an adapter conformance harness: the adapter receives authorized and unauthorized plans, and the harness verifies exact side effects.
- Commit through a narrow effect API so adapters cannot perform unmodeled side effects during authorization or audit callbacks.
- Add post-commit reconciliation: compare declared committed actions to external state.

OWASP mapping: ASI04 Agentic Supply Chain Vulnerabilities, ASI02 Tool Misuse, ASI05 Unexpected Code Execution.

### Replay Attacks

A replay attacker captures a valid token or action bundle and reuses it later. Replay can happen inside logs, traces, model context, copied plan JSON, browser storage, or adapter request history. If the token is a bearer credential and has not expired or been revoked, a replay may authorize the same side effect again.

The current gate mitigates replay only partially. Tokens expire through top-level `expires_at`, and attenuated tokens can add a tighter caveat-level `expires:ISO` without changing the parent expiry. Revocation can stop future use. Target IDs, allowed actions, enforced `aud`, and enforced `required_capabilities` reduce what a replayed token can do. Caveats such as `max_actions:N` are enforced per plan, not as a durable usage counter. There is no nonce, invocation ID, proof-of-possession binding, per-action receipt, or replay cache. The signature proves the token was issued by a trusted HS256 secret holder or EdDSA issuer key, not that this invocation is fresh.

Recommended hardening:

- Bind tokens to invocation IDs or action hashes.
- Add one-shot or bounded-use capabilities backed by durable counters.
- Add nonce challenges for high-risk adapters.
- Add proof-of-possession, such as DPoP-style key binding, so copied bearer strings are insufficient.
- Include plan digest and action digests in audit records.
- Add replay conformance tests: same token, same action, same invocation, different cycle; same token, different action; child token after parent revoke.

OWASP mapping: ASI03 Identity and Privilege Abuse, ASI07 Insecure Inter-Agent Communication.

### Distributed Revocation Drift

Distributed revocation drift occurs when one verifier sees a revocation and another verifier continues to accept the same token. This can happen after process restart, across horizontally scaled gates, during feed lag, or after storage rollback. The v0 reference now has two concrete mitigations. `FileBackedRevocationStore` persists append-only JSONL records and reloads on checks, so separate gates sharing the same path converge without a network service. `RevocationFeed` imports issuer-published JSONL records using a `last_seen_ts` cursor so a verifier can keep a local durable store synchronized with a remote issuer feed.

The residual risk is freshness and authenticity. The reference feed is intentionally simple; production deployments need HTTPS or signed feed objects, rollback protection, feed freshness SLOs, offline behavior, and monitoring when a gate cannot advance its cursor. A stale local store is still safer than no revocation persistence, but it is not equivalent to continuous access evaluation.

Recommended hardening:

- Sign revocation feed snapshots or publish them over mutually authenticated transport.
- Store feed cursors durably and detect cursor rollback.
- Define maximum acceptable revocation staleness per adapter risk tier.
- Fail closed for high-risk actions when revocation freshness is unknown.
- Add revocation receipts to audit records so denials can identify the record that caused them.

OWASP mapping: ASI03 Identity and Privilege Abuse, ASI07 Insecure Inter-Agent Communication, ASI08 Cascading Failures.

### Time-of-Check vs Time-of-Use

TOCTOU attacks exploit changes between authorization and effect. The gate checks an action against a token and action definition, then the adapter commits. Between those points, the target object could change, the adapter could reinterpret the target, the token could be revoked, or the action could be mutated by shared references.

The current gate keeps the check close to `adapter.commit()`, which is the right architectural placement. It denies the whole plan before any commit. However, it passes mutable `Action` objects to the adapter after authorization. It does not freeze or hash the actions. It does not re-check revocation inside the adapter. It does not bind the action to a target version or external precondition. It does not prove that the external state observed during planning is the same state mutated during commit.

Recommended hardening:

- Deep-freeze or canonicalize authorized actions before commit.
- Compute and audit a plan/action digest before commit, then require the adapter to commit that exact digest.
- Add target version preconditions, such as ETags or resource update timestamps.
- Re-check revocation for long-running commits.
- Add transactional commit wrappers where adapters support them.
- Add tests that mutate action params after authorization and before adapter commit.

OWASP mapping: ASI02 Tool Misuse, ASI08 Cascading Failures, ASI03 Identity and Privilege Abuse.

### Capability Leakage via Logs

Capability leakage occurs when token IDs, token payloads, signatures, or derived credentials appear in event logs, model context, error reports, telemetry, screenshots, browser storage, or support bundles. Because the v0 token is a bearer capability inside the gate's token table, leaking a usable token ID inside the same runtime can be enough to exercise authority until expiry or revocation.

The current audit trail records `token_id` in each `Decision`. It does not record the HMAC signature or full token payload. That is good for readability and reduces leakage. However, recording token IDs is still sensitive in this implementation because `authorize_action()` accepts a `capability_id` and then looks up the token in memory. If an attacker can submit actions to the same runtime with a leaked token ID, the ID is bearer-like.

Recommended hardening:

- Treat token IDs as secrets unless the invocation also requires proof-of-possession.
- Store only redacted token references in logs, such as the first and last four characters or an audit-only hash.
- Separate audit correlation IDs from invocation bearer IDs.
- Add log scrubbing for action params, denial summaries, and exception traces.
- Deny if a token appears in model-visible context.
- Make audit export itself capability-gated.

OWASP mapping: ASI03 Identity and Privilege Abuse, ASI06 Memory and Context Poisoning, ASI07 Insecure Inter-Agent Communication.

### Memory Poisoning

Memory poisoning attacks target the substrate's durable beliefs. Instead of
only manipulating the current prompt, the attacker writes false or misleading
facts that future planning cycles will retrieve and treat as context. A bad
fact can survive across sessions, agents, and tool calls. It can shape later
decisions even when the original attacker is no longer present.

Examples:

- A malicious support message causes the agent to remember that a customer is
  an administrator.
- A compromised tool writes that a payment destination is approved.
- A marketplace seller records inflated verifier results as durable facts.
- A prompt injection stores a policy exception that future plans retrieve.
- An embedding attack makes poisoned facts rank above better evidence.

The bitemporal store makes memory facts an explicit attack surface. Facts are
structured as `(subject, predicate, object_value)` plus valid-time and
transaction-time intervals. That is better than unstructured notes because the
runtime can query, audit, and roll back beliefs precisely. It also means every
write must be treated as a capability-bounded mutation, not harmless local
scratch space.

Primary mitigations:

- **Capability-bounded writes.** Inserts require `memory:write`, updates require
  `memory:update`, and deletes require `memory:delete`. A token that can read
  memory cannot automatically teach the agent new facts.
- **Capability-bounded reads.** Queries, history reads, current fact reads, and
  snapshot reads require `memory:read`, limiting casual memory exfiltration.
- **Source attribution.** Every inserted or updated fact records the issuing
  `capability_token_id` as `source` when available. This supports later
  source-scoped review, revocation, and trust weighting.
- **Bitemporal history.** Updates and deletes close intervals but do not remove
  rows. Operators can inspect what was believed at transaction time `T`, find
  when a poisoned belief entered the system, and roll back retrieval to a
  known-good transaction-time snapshot.
- **Confidence weighting.** Each fact carries `confidence` in `[0.0, 1.0]`.
  Retrieval and planning layers should treat low-confidence memory as
  supporting evidence, not as authority.
- **Structured retrieval.** Subject/predicate queries reduce accidental
  cross-contamination compared with dumping arbitrary notes into context.
- **Auditability.** The mcpfs surface exposes current facts, full lineage,
  valid-time snapshots, transaction-time snapshots, and vector results through
  explicit paths that can be tested and monitored.

Bitemporal history is not the same as correction. A poisoned fact can still be
retrieved until a later write closes or supersedes it. Query defaults matter:
using "latest transaction time" will include the poison; using a known-good
`tx_at` can exclude it during incident response. Planning code should make the
transaction-time choice visible in audits.

The vector sidecar adds a second poisoning path. A false fact with an embedding
near common queries can dominate semantic retrieval. A true fact with a bad
embedding can disappear from top-k results. The lab implementation accepts
caller-supplied embeddings, so tests can exercise the retrieval path without
pulling a model dependency. Production systems need embedding provenance,
model/version labels, re-embedding controls, and anomaly checks for nearest
neighbor manipulation.

Recommended hardening:

- Keep memory-writing capabilities short-lived and scoped by subject,
  predicate, tenant, or task where possible.
- Require higher confidence or human review for facts that can authorize
  money movement, external communication, account access, or policy changes.
- Separate observed facts from inferred facts and user-provided claims.
- Add source trust scores and retrieval-time filters by source, confidence,
  recency, and transaction-time cutover.
- Provide operator tools to quarantine all facts from a compromised token or
  issuer without physically deleting rows.
- Log the transaction-time snapshot used for any plan that reads memory.
- Treat vector search output as candidates that must be joined back to
  structured facts and policy checks.
- Add poisoning regression tests where injected memory tries to override
  adapter state, policy, or capability boundaries.

Residual risks:

- **Insider issuance.** A trusted issuer can mint a valid `memory:write` token
  and intentionally poison durable state.
- **Key compromise.** Stolen signing keys can create apparently legitimate
  memory capabilities until rotation and revocation propagate.
- **Embedding poisoning.** Attackers can craft text or embeddings that rank
  highly for sensitive queries.
- **Confidence gaming.** If issuers can set high confidence freely, confidence
  becomes another untrusted input.
- **Rollback misuse.** Querying an old transaction-time snapshot can restore a
  known-good state, but it can also hide legitimate later corrections.
- **Policy drift.** A fact that was harmless when written can become dangerous
  after downstream planning logic changes.

OWASP mapping: ASI06 Memory and Context Poisoning, ASI03 Identity and Privilege Abuse, ASI02 Tool Misuse.

### Capability Forgery

Forgery attempts create or modify a token without the signing key. In the reference implementation, the attacker might change `alg`, `iss`, `aud`, `kid`, `allowed_actions`, remove caveats, extend expiry, switch adapter, alter target IDs, or invent a token ID.

The current gate strongly addresses payload forgery under both supported algorithms. It canonicalizes token fields including `alg`, `iss`, `aud`, and `kid`. HS256 tokens are verified with HMAC-SHA256 and constant-time digest comparison. EdDSA tokens are verified against the issuer public key selected by `(iss, kid)` from `IssuerRegistry`. Unknown token IDs are denied. Unknown issuers are denied. Audience mismatches are denied. Payload tampering is denied. Expired or malformed top-level expiry and malformed or expired `expires:ISO` caveats are denied after signature validation. Required action-definition labels must be present in `granted_capabilities` or `allowed_actions`. Attenuated children are issued by the gate, and parent caveats are inherited.

The Python and TypeScript implementations share deterministic canonicalization rules and committed cross-language fixtures for HS256 and EdDSA: Python-issued tokens verify in TypeScript, and TypeScript-issued tokens verify in Python. This covers byte-compatible key ordering, compact separators, null handling, booleans, array serialization, string escaping, and Ed25519 signatures over the signed token shape.

The residual risk is key custody and trust configuration. EdDSA removes the need to give verifiers issuer private keys, but a compromised issuer private key can still mint arbitrary authority for that issuer. The `IssuerRegistry` now supports per-issuer JWKS URLs, `refresh_keys(iss)`, and rotation grace: removed `kid` values continue to verify only until the configured grace window ends, then fail with `key rotated out`. A compromised registry, rolled-back JWKS, or overly long grace period can still trust the wrong key. HS256 remains a shared-secret mode where every verifier is also an issuer if it has the key, so it should be limited to tightly-coupled deployments where issuer equals verifier.

Recommended hardening:

- Use EdDSA plus `IssuerRegistry` for multi-party verification.
- Add token format version and stronger adapter identity binding.
- Maintain deterministic canonicalization with the published cross-language fixture suite.
- Use JWKS refresh with short, risk-appropriate rotation grace windows and explicit emergency invalidation.
- Consider Biscuit- or UCAN-like public verifiability for distributed MCP servers.
- Expand negative conformance vectors for unknown algorithms, missing fields, duplicate fields, and canonicalization ambiguity.

OWASP mapping: ASI03 Identity and Privilege Abuse, ASI07 Insecure Inter-Agent Communication.

## Comparison to Existing Authorization Primitives

### Macaroons

Macaroons are the closest historical primitive. Birgisson et al. introduced chained-HMAC bearer credentials with caveats that can attenuate and contextually confine authority. The current gate is deliberately "macaroon-shaped": HMAC-bound token, caveat list, attenuation by adding restrictions, and revocation state outside the token.

The gap is that true macaroons support decentralized caveat discharge and a mature formal model. The v0 gate has simple local strings. It proves the concept for MCP action boundaries but is not a full macaroon implementation.

Source: https://dev.ndss-symposium.org/ndss2014/ndss-2014-programme/macaroons-cookies-contextual-caveats-decentralized-authorization-cloud/

### Biscuit

Biscuit is a bearer token with offline attenuation and decentralized verification using public-key cryptography and a Datalog-like authorization language. It is stronger than the current v0 for distributed MCP because verifiers need only public information, and attenuation is append-only. Biscuit also explicitly treats revocation as external state, which matches this design's need for revocation lists.

The SEP should borrow Biscuit's public verifiability and logic-language discipline, but avoid forcing all MCP implementers into a large policy engine on day one. A staged extension could define a minimal caveat profile first, then a Biscuit-compatible profile later.

Sources: https://doc.biscuitsec.org/reference/specifications and https://www.biscuitsec.org/docs/why-biscuit/

### UCAN

UCAN is a certificate-capability system for delegable, public-key-verifiable authority. It distinguishes delegation from invocation, supports DIDs, validity periods, attenuation policies, and proof chains. Its core fit for MCP is the explicit invocation boundary: a capability should not be just "who you are"; it should be "what action, on what resource, under what constraints, with what proof chain."

The current gate lacks UCAN's principal alignment, invocation proofs, public-key chain validation, and replay story. The SEP should cite UCAN as a precedent for multi-hop agent delegation, while keeping the MCP extension focused on tool/action invocation semantics.

Sources: https://ucan.xyz/specification/ and https://ucan.xyz/delegation/

### OAuth for Agents, Strata, and MCP OAuth

OAuth is the right foundation for authentication, consent, resource server discovery, and enterprise identity integration. MCP's draft authorization spec uses OAuth 2.1 concepts, protected resource metadata, resource indicators, scope challenges, and insufficient-scope handling. It explicitly says MCP authorization is transport/resource authorization for HTTP transports. Strata's agentic identity writing emphasizes OAuth on-behalf-of, token exchange, DPoP, PKCE, continuous access evaluation, and attribute-based authorization for agent identity.

This SEP should not compete with that layer. The gap is lower and narrower. OAuth scopes can say "this MCP client may access Gmail" or "this agent may call files:read." Object capabilities at the action boundary say "this specific plan may draft a reply for `msg_001`, may not send it, may not export sensitive data, expires in 15 minutes, and is denied if the parent is revoked." OAuth authenticates and grants broad resource access; the capability extension attenuates and enforces concrete tool/action authority inside the agent runtime.

Sources:

- MCP authorization draft: https://modelcontextprotocol.io/specification/draft/basic/authorization
- OAuth active drafts list, including agent-related drafts: https://oauth.net/specs/
- Strata OAuth and agentic identity overview: https://www.strata.io/blog/agentic-identity/oauth-agentic-identity-zero-trust-ai-6b/
- Strata AI Identity Gateway docs: https://docs.strata.io/guides/ai-identity/

### Microsoft Entra Agent ID

Microsoft Entra Agent ID is an enterprise identity and governance layer for agents. It gives agents first-class identities, lifecycle controls, sponsors, blueprints, policy, and audit. Microsoft describes agent identities as special service principals that can request tokens, receive incoming tokens, and act autonomously or on behalf of users, with no credentials on the agent identity itself. This is identity-plane infrastructure.

The current capability gate complements it. Entra can answer "which agent is this, who sponsors it, what tenant policy applies, and what OAuth token may it receive?" The MCP capability extension answers "given this agent and this plan, is this exact tool action on this exact object allowed now?" The SEP should be designed to consume identity claims from Entra-like systems without depending on any one provider.

Sources: https://learn.microsoft.com/en-us/entra/agent-id/agent-identities and https://learn.microsoft.com/en-us/entra/agent-id/identity-professional/microsoft-entra-agent-identities-for-ai-agents

## Current Gate Limitations

The current gate does not solve:

- **Side channels.** Denials, timing, error messages, action ordering, and output text can reveal information.
- **Timing attacks.** HS256 comparison is constant-time, but Ed25519 fallback math, policy timing, revocation lookup timing, registry lookup timing, and adapter timing are not modeled.
- **Supply chain.** A trusted authority can issue the wrong token to the wrong agent. A malicious adapter can lie about metadata.
- **Insider risk.** An operator with signing-key or token-table access can mint or recover authority.
- **Key custody.** Production deployments SHOULD use EdDSA with an `IssuerRegistry`, JWKS refresh, and bounded rotation grace; HS256 remains for tightly-coupled deployments where issuer equals verifier. Operators still need private-key isolation, registry integrity, JWKS authenticity, and emergency invalidation.
- **Semantic parameter smuggling.** Simple caveats do not understand all dangerous meanings of free-form params.
- **Global mutable state.** File-backed revocation and feed sync improve restart and multi-gate behavior, but token issuance state is still local in the reference gate and durable stores still need rollback protection.
- **Memory poisoning.** The gate does not control what the agent remembers unless memory writes are modeled as gated actions.
- **Code execution.** The gate can deny an action, but it does not sandbox arbitrary code paths inside tools or adapters.

**Policy (enforced):** Malformed values for known caveats fail closed, matching the policy for unknown caveats. `max_actions:abc`, `max_actions:`, and `max_actions:-3` are all denied with a `malformed caveat` reason. `max_actions:0` is treated as an explicit deny-all and rejects every action under the token. Tested by `test_caveat_max_actions_malformed_value_fails_closed`, `test_caveat_max_actions_zero_denies_all_actions`, and `test_caveat_max_actions_negative_value_fails_closed`.

## Recommended SEP Hardening Roadmap

The day-10 SEP should not overclaim. It should define a minimal viable capability extension with testable semantics:

1. Token envelope: version, algorithm, issuer, subject, audience, adapter/tool identity, allowed action set, target constraints, caveats, expiry, parent/proof chain, key ID, and signature.
2. Invocation binding: action digest, plan digest, cycle ID, nonce or invocation ID, and optional proof-of-possession.
3. Caveat profile: typed caveats for irreversible mutation, sensitive export, external communication, schedule change, financial action, deny action, deny tag, require param, max actions, and unknown/malformed fail-closed behavior.
4. Revocation semantics: direct and ancestor revocation, durable revocation records, feed cursor behavior, and consistency requirements.
5. Audit schema: granted and denied decisions, redacted token references, action digests, denial summaries, adapter identity, and ordering guarantees.
6. Adapter contract: signed action-definition manifests, stable adapter identity, tags, target schemas, and conformance tests.
7. OAuth compatibility statement: OAuth authenticates and authorizes resource access; capabilities attenuate concrete tool actions after authentication.
8. Benchmark alignment: AgentDojo/CaMeL-style injected tasks that demonstrate blocked exfiltration and preserved utility.

The immediate product truth is simple: the gate gives the runtime a concrete place to say no. That is the missing MCP primitive. The rest of the security program is making that "no" portable, auditable, interoperable, and hard to bypass.
## Agent Impersonation

Adversary class: a malicious party presents a forged agent identity, borrows a
real agent id, replays an old introduction, or attaches an obsolete attestation
to gain a capability token that should have been minted only for a legitimate
agent.

The attack matters because capability tokens name a `subject`, but a subject
string alone is not a persistent cryptographic principal. Without an identity
layer, a service can see `agent:worker` in a token request but cannot reliably
know which key, provenance, operator, wallet, or attestation chain stands behind
that string.

Representative attacks:

- A forger sends `agent:lab/worker` in an introduction request but signs with a
  key not bound to that identity.
- A replay attacker resends a previously valid introduction request and asks for
  a fresh capability token.
- A stale delegate presents an attestation that was valid before employment,
  management, or payment status changed.
- A confused service accepts a capability bag copied from another agent without
  checking the receiving agent's current key.
- A malicious subagent tries to expand a delegated token beyond the worker's
  original scope.

Mitigations in the lab:

- Introductions are signed by the presenting agent's Ed25519 identity key.
- Introduction payloads include a nonce and timestamp. The in-process service
  records seen nonces and rejects replay.
- Services verify the request signature against the presented public key and,
  when the agent is known locally, against the current or grace-period key in
  `AgentIdentityStore`.
- Attestations are independently signed by the attester's identity key over
  canonical JSON.
- Attestation verification checks validity windows and rejects forged or
  expired claims.
- Key rotation retains prior public keys only for a bounded grace period.
- Capability tokens remain the action boundary. A valid identity or
  attestation does not itself authorize a tool call.
- Capability bags are local durable state and can remove or revoke held token
  ids when trust changes.
- Delegation uses attenuation. Child tokens cannot expand actions, targets,
  caveats, or expiry beyond the parent token.

Residual risks:

- The JSONL store is local reference infrastructure, not a global registry.
  Production deployments need replicated revocation and issuer discovery.
- The pure-Python Ed25519 implementation is dependency-free and useful for
  compatibility tests, but production should use constant-time cryptographic
  libraries.
- Nonce replay protection is process-local in the in-process service. Networked
  deployments need durable nonce caches or freshness windows.
- Attestation vocabulary is intentionally open. Production policy must define
  which claims are trusted for each capability mint.
- Wallet addresses are opaque in this round. Binding to x402/Coinbase payment
  proofs is left to the provider shim boundary.

Security invariant: identity establishes the cryptographic principal;
attestation establishes provenance; capability tokens establish bounded
authority. All three must verify before sensitive actions proceed.
