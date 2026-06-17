# Wave 27 Ralph Review: Governed Learning Loop (DS-221 to DS-230)

## Question  
Can verified histories become better tools, routes, memories, policies, and reputations without  
poisoning the substrate?  Is learning genuinely governed substrate behaviour, or merely prompt  
accumulation under a thin governance veneer?

## Reviewer’s corner  

I’m Ralph.  I dislike hand-wavy “learning” that patches the system behind the scenes.  I distrust  
code that accumulates state without explicit authority trails, policy checks, and verifiable  
outcomes.  My review here is blunt: I want to see whether the wave‑27 stack treats learning as a  
first‑class governed operation, or whether it’s fundamentally unsafe self‑modification dressed up  
with extra words.

I read through the files supplied by the manifest and ran the test suite for the modules that  
touch memory, hypotheses, candidates, promotions, rollbacks, ROI, and the closed‑loop simulation.  
My notes follow.

---

## 1. What “learning” means in this wave  

The wave introduces several modules that together form a closed‑loop improvement cycle:

- **Memory write policy** – every memory write carries scope, confidence, retention, deletion  
  semantics, and explicit authority.
- **Memory poisoning detector** – screens writes for conflicting, low‑confidence, untrusted, or  
  policy‑forbidden content.
- **Learning hypothesis model** – represents learned claims with evidence, counterexamples,  
  state transitions, and expiry.
- **Candidate instrument interface** – keeps candidate instruments separate from production,  
  gated by evaluate‑accept‑promote states.
- **Regression promotion gates** – require benchmark, verifier, policy, and rollback evidence  
  before any promotion.
- **Negative‑outcome rollback** – rolls back memories, routes, reputation, and promotions after  
  a bad outcome, with authority and proof.
- **Privacy and forgetting enforcement** – enforces retention, deletion, redaction, and trust‑zone  
  boundaries.
- **Learning ROI benchmarks** – measures whether investments in learning yield better future  
  outcomes.
- **Closed‑loop self‑improvement simulation** – wires all the above together in a single  
  outcome→candidate→proof→promotion→rollback loop.

These are not just “let the model accumulate prompts”.  They are explicit state machines, each  
with documented transitions, required authority inputs, and audit trails.  That’s good.

---

## 2. Where governance is solid  

### 2.1 Explicit authority and policy requirements  

Every memory write, candidate promotion, instrument rollback, and privacy‑sensitive action  
demands a non‑empty `authority_ref`.  The `SelfImprovementGovernance` class enforces change‑type  
policies and never allows auto‑approval of policy changes.  This is a genuine enforcement point,  
not a suggestion.

For example, `memory_write_policy.evaluate_memory_write` checks scope, confidence, source,  
retention, deletion, actor, and authority before a write is permitted.  The `MemoryPoisoningDetector`  
adds trust lists and conflict detection on top.  This means the substrate cannot silently absorb  
a low‑confidence, unauthorised memory – the write is blocked unless every rule passes.  Good.

### 2.2 State‑transition discipline  

All major objects carry an explicit lifecycle.  `LearnedHypothesis` goes through  
PROPOSED→EXPERIMENTAL→ACCEPTED (or REJECTED/SUPERSEDED/EXPIRED).  `CandidateInstrument` moves  
from PROPOSED→EVALUATING→ACCEPTED→PROMOTED.  The `RegressionPromotionGate` evaluates inputs in  
stages and yields PASSED/FAILED/DENIED.  Even the closed‑loop simulation has a well‑defined  
state machine.

Because each transition is recorded (e.g., `HypothesisTransition`), later waves can inspect,  
replay, or verify what happened.  That’s exactly what we need for safe learning – no “magic”  
state changes behind the curtain.

### 2.3 Rollback infrastructure  

`NegativeOutcomeRollback` and `InstrumentRollback` are concrete: they can undo memories,  
routes, reputation, and promotions.  The rollback requires a `proof_ref` (evidence of a bad  
outcome) and is subject to policy checks.  I ran the tests – a request without a proof is  
rejected, and a custom policy that denies all rollbacks does indeed cause REJECTED state.  The  
closed‑loop simulation automatically triggers a rollback when a new score is worse than the  
previous score.  This is a practical safety net, not a hypothetical one.

### 2.4 Poisoning and privacy  

`MemoryPoisoningDetector` checks whether a new memory contradicts an existing high‑confidence  
memory.  That’s a simple but effective defence against memory corruption.  `PrivacyAndForgettingEnforcement`  
adds retention periods, soft/hard deletes, redaction, and trust‑zone isolation.  Cross‑zone  
writes/reads require explicit capability unless the zone policy permits it.  The code is  
deterministic and the tests show that a write without cross‑zone capability is denied.

### 2.5 ROI awareness  

`LearningROIBenchmark` is not just a cost function; it runs policy checks before computing ROI,  
so a risky computation can be blocked.  It counts investments and outcomes only after the first  
learning event, which avoids crediting existing performance to a new learning action.  While  
the default benefit function is simplistic (passed event = 1.0), the infrastructure allows  
swapping in a more sophisticated one later.  The important point is that the substrate is  
measuring itself, not blindly “learning”.

---

## 3. Where I have concerns  

### 3.1 Still some implicit accumulation  

Several modules still let data flow into memory or state without an explicit, per‑write  
governance step at the very lowest level.  For example, `ProofOutcomeIngester.ingest_outcome`  
does run `_authorize`, but the authorization can be bypassed if no `authority_provider` is  
configured.  In the default case, it only checks that `authority_ref` is a valid object ref and  
that a proof/capability exists if “memory side effects” are present.  That’s better than nothing,  
but if a caller forgets to attach a proof, the ingestion still succeeds in many tests.  The  
default should be fail‑closed: *every* ingestion needs a verifiable proof that a trusted  
verifier passed.  I’d like to see `ProofOutcomeIngester` require that `proof_ref` is non‑empty  
and refers to a proof in the accepted state before allowing a write.  Right now the test  
`test_ingestion_fails_missing_proof_for_side_effects` does fail, but only because we  
explicitly configure a policy that checks for side effects.  The non‑custom setup should also  
enforce it.

### 3.2 Learning hypothesis authority checks are partly absent  

`create_hypothesis` creates a hypothesis without any governance check.  It’s in PROPOSED state,  
but there’s no check on who is allowed to propose a hypothesis or what the required authority is.  
The first authority check happens only when you try to *start an experiment* (which requires  
`authority_ref`).  While that is okay for an ungoverned “proposal” phase, I’d prefer that even  
proposal requires a valid authority – otherwise anyone can flood the system with arbitrary  
hypotheses that sit in PROPOSED forever.  The governance layer could later clean them up, but  
there’s no automatic expiry for orphaned hypotheses.  (The hypothesis model *does* have an  
expiry, but it’s not enforced until `check_expiry` is called.)

### 3.3 Instrument candidate promotion bypass?  

`promote_candidate` in `instrument_candidate_interface.py` does check governance, but the  
governance check is at the time of promotion.  The candidate can be accepted in the store  
without any governance check (only state transitions enforce that).  So if a malicious or  
buggy caller moves a candidate straight to ACCEPTED without proper verifiers, the store allows  
it.  Promotion is the only gate.  I’d like to see that acceptance (moving to ACCEPTED) also  
requires e.g., a verifier attestation.  The current flow expects the callers to follow the  
proper evaluate‑accept‑promote sequence, but there’s no enforcement in the store itself.  
That’s a trust assumption that could be tightened.

### 3.4 ROI computation could be gamed  

`LearningROIBenchmark` uses `passed` flags on events to assign benefit 1.0.  A malicious actor  
could flood the ledger with fake “passed” events to inflate ROI.  There is no signature check  
on the events; the ledger is append‑only but not write‑protected by provenance.  In a later  
wave, the causal ledger should sign events or tie them to verifiable proofs.  For now,  
the ROI is a self‑reported number.

### 3.5 Privacy enforcement is partial without stored keys  

`PrivacyAndForgettingEnforcement` stores content in an in‑memory dict.  It does not encrypt  
or hash; redaction replaces values with `[REDACTED]` but the original data is still in memory  
history (if activated).  In a real deployment, sensitive data would need cryptographic  
protection.  The module is a good policy layer, but the actual storage must be backed by  
a secure store later.

---

## 4. Does the wave answer its question?  

Yes, with moderate confidence.  The question was: “can verified histories become better  
tools, routes, memories, policies, and reputations without poisoning the substrate?”  The  
wave demonstrates that you can:

- create hypotheses based on evidence,
- promote instruments only when benchmarks and verifiers pass,
- rollback bad improvements,
- enforce privacy and forgetting policies,
- and measure ROI,

all while maintaining explicit authority checks, state transitions, and audit trails.  The  
learning is *governed substrate behaviour* – it’s not prompt accumulation.  There is a real  
substrate enforcing rules, not just a prompt that says “think step‑by‑step”.

The remaining gaps are about hardening the default‑deny posture and adding mandatory proof  
submission at every ingestion point.  Those can be addressed in later waves without  
invalidating the current design.

---

## 5. Recommendations for next waves  

1. **Make the `ProofOutcomeIngester` require a valid, accepted proof for all outcome  
   ingestions, not only when an external authority provider is configured.**  The current  
   “has_memory_side_effects” check is a good start; extend it.
2. **Add a mandatory policy check before creating a `LearnedHypothesis`**, or at least enforce  
   that proposals come from recognised authorities.
3. **Add a “verify‑accept” guard in the candidate store so that moving to ACCEPTED requires  
   a verifier attestation, not just a state transition call.**
4. **Integrate cryptographic signing or at least provenance checks in the causal ledger so  
   that ROI computations cannot be gamed by injecting false events.**
5. **Tighten the privacy enforcement to use secure storage (perhaps a future “Capsule” with  
   encryption).**

---

## 6. Conclusion  

Wave 27 establishes a credible governed learning loop.  It’s not perfect yet, but the bones are  
correct: explicit state, required authority, policy checks, rollback, and measurability.  The  
codebase is deterministic and well‑tested.  I’m giving a **Pass with recommendations** because  
the worst sin – silent self‑modification – is prevented.

Ralph out.
