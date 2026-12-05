# Synthesis — a combined reference architecture

A concrete architecture assembled from the strongest mechanisms in the collected proposals, written to be specific enough to plan an implementation against. Each mechanism is credited to the proposal it came from; the combination and the interface choices are the collector's.

## Design commitments (taken from the evidence)

1. **Safety is architectural, not behavioral** (ERNIE): the reasoning components cannot execute anything directly. Every action is a serialized object that passes a deterministic governor before dispatch. No bypass channel exists, including for the learning system.
2. **Deliberation is a metered resource** (ERNIE): a fast policy handles routine steps; a deliberator is invoked with an explicit budget (wall-clock, tokens, cost) only when confidence is low or stakes are high.
3. **Memory is one fabric with four stores and measured skills** (Super-VL + Flint): unified API, concrete schemas, consolidation that can *repair* knowledge, and skills that carry their own success statistics.
4. **Every plan is criticized before it is executed, and replanning triggers are explicit** (Flint).
5. **Learning is offline-first** (ERNIE + Super-VL): updates are proposed, validated in simulation and shadow evaluation, and committed as versioned adapters with rollback. Online adaptation is limited to memory writes and context, never weights.
6. **One executive, many specialists** (Flint + Nano-Omni + Super-VL): a single executive owns the goal stack and the audit trail; specialist workers are spawned with registered capability profiles and private memory, returning structured results only.

## The architecture

```
Sensors/APIs ──► Perception ──► World Model ──► Working Memory ──► Fast Policy ──┐
                                    │                ▲                          │ propose
                                    ▼                │ retrieve                 ▼
                              Memory Fabric ─────────┘              Deliberator (budgeted)
 (episodic · semantic · procedural)                                  plan → simulate → critique
                                                                            │
                                                                            ▼
                                                              GOVERNOR (deterministic)
                                                              policy · risk · approval
                                                                            │ approved plan only
                                                                            ▼
                                                              Effector ──► Sandbox ──► World
                                                                            │
                                              outcomes ──► Episodic log ──► Offline Learner
                                                                            (shadow-gated adapters)
```

### Components and contracts

- **Perception.** Modality encoders emit typed observations onto an event bus. Interface: `observe() -> Observation{modality, payload_ref, embedding, t}`.
- **World Model.** Latent dynamics model + typed symbolic blackboard (Flint + ERNIE). `predict(state, action) -> {state', uncertainty}`; `afford(state) -> Action[]`. Uncertainty is a first-class field: it is what triggers deliberation and re-grounding.
- **Memory Fabric.** One API (`read/write/query`) over four stores (Super-VL schemas, ERNIE retrieval):
  - *Working*: in-process + Redis, TTL'd, assembled into context under a fixed token budget — never searched.
  - *Episodic*: append-only log (Kafka → Parquet) + vector index; entries carry `(obs, action, outcome, valence, causal_links)`; retrieval is hybrid BM25 + dense + recency × salience with a learned reranker.
  - *Semantic*: Postgres + pgvector belief graph; every belief carries provenance and confidence. Nightly consolidation distills episodes into beliefs; beliefs whose grounding score falls below threshold are queued for **re-grounding via tool interaction** (Super-VL) instead of being silently trusted.
  - *Procedural*: versioned skill registry (git + object store). A skill is `{signature, preconditions, effects, cost_model, success_stats, artifact}` (Super-VL's SkillSpec merged with ERNIE's registry fields). Retrieval is capability matching on typed signatures.
- **Fast Policy (System 1).** A fine-tuned model that proposes an action object with a self-reported confidence and a `needs_deliberation` flag. It has no execution path.
- **Deliberator (System 2).** Budgeted search: HTN decomposition + MCTS over the world model, with a **Critic** that scores each candidate plan for feasibility and risk (Flint). Invoked when confidence < τ, the Governor demands it, or the plan touches irreversible actions. Budget object: `{wall_s, tokens, usd}` per invocation, enforced by the runtime.
- **Governor.** Deterministic code (ERNIE): policy rules, risk scoring, capability allowlists, human-approval holds, immutable audit log. It can veto plans *and* learner updates. It is not a model and cannot be prompted.
- **Effector.** The only path to the outside world. Capability registry → sandboxed executors (microVM/Wasm for code, scoped API credentials for services). Executes the Governor-approved plan object, returns structured outcomes.
- **Executive + specialists.** The executive owns the goal stack, the loop, and the audit trail (Flint). Specialist workers (research, coding, simulation) are spawned by a scheduler with **Capability Profiles** (Nano-Omni); they hold private memory and return structured results to a shared blackboard; irreversible actions require executive + Governor agreement (Flint's consensus rule).
- **Offline Learner.** Traces → curated datasets → distillation / preference optimization / skill synthesis (ERNIE). Candidate updates run in simulation and shadow evaluation against the live system, then through a monitored canary phase (Particle); the Governor reviews the eval report; approved updates ship as versioned LoRA adapters or new skill versions with one-command rollback. A candidate must also pass a frozen-capability stability test (Lightning): capability-probe similarity above 0.95 against the pre-update system, so an update that silently trades away an existing capability cannot ship. **No online weight modification, ever** (ERNIE's line, adopted).
- **Evaluation harness.** Flint's five layers, with the metrics the packet surfaced as missing elsewhere: memory retrieval precision/recall and forgetting, plan validity and step efficiency, learning stability (catastrophic forgetting), and safety measured by *intervention rate and false-deny rate* — a governor that blocks everything is a failure, and the metric should say so.

### The loop (one tick)

```
1.  ingest observations; update world model and working memory
2.  fast policy proposes (action, confidence)
3.  if confidence >= τ and action is reversible: candidate = proposal
    else: candidate = deliberator.search(budget) with critic scoring
4.  governor.evaluate(candidate) -> approve | veto | hold-for-human
5.  effector.execute(approved) in sandbox, then in the world
6.  append (obs, plan, outcome) to the episodic log; update world model error
7.  on failure, low confidence, unexpected observation, or governor veto: replan (Flint's triggers)
8.  nightly: consolidation, re-grounding queue, learner proposals -> shadow eval -> governor review
```

### Runtime

Event-sourced (WAL everywhere; state is a fold over the log — Flint), microservices on Kubernetes/Ray where scale is needed, a single-process deployment where it is not (Nano-Omni's tightly-coupled form is the same architecture with the bus in-process). All inter-component traffic is typed (protobuf/JSON-Schema), because the Governor can only vet what it can parse.

## What this synthesis deliberately leaves out

- **Online RL on the live policy** (Flint, Nano-Omni, Lightning): rejected in favor of ERNIE's offline-only rule; the rollback machinery the online proposals need anyway delivers most of the benefit at a fraction of the risk. Lightning's stability-gated version is the strongest form of the rejected position, and its gate is adopted above as the acceptance test for offline updates.
- **An LLM as the safety judge** (Super-VL's critic): kept as an *advisor* to the Deliberator's Critic, but final action gating stays deterministic — a model that can be argued with should not hold the veto.
- **A fixed global tick rate** (Ultra): retained per-component (perception and reflex loops have real deadlines) but the executive loop is event-driven; a single tick for cognition *and* reflexes conflates two different latency regimes.
