> **Attribution** — System: particle-ai/particle-1:free | Model: particle-ai/particle-1:free | Provider/tool: OpenRouter openrouter/free router (served model as recorded by the API) | Collected: 2026-12-05 (UTC) | Finish reason: length | Generation: temperature 0.7, max_tokens 8000 (shared prompt, see ../prompts.md)
> This file is the model's raw output with only this attribution header added. Body text is unmodified.

# CORTEX-1: A Reference Engineering Architecture for AGI

This is a concrete research/engineering blueprint, not a claim that AGI has been achieved. The design assumes near-term foundation models, tool use, memory systems, simulators, formal verification, and sandboxed execution. The key idea is a **modular cognitive runtime** with a single accountable executive, shared memory and world model, gated self-improvement, and an independent safety kernel.

---

## 1. Overall cognitive architecture

### High diagram

```text
Environment / Users / APIs / Sensors
        │
        ▼
Perception & Ingestion ──► Cognitive Event Bus ──► Episodic Memory
        │                         │
        ▼                         ▼
Working Memory / Blackboard ◄── Executive Controller
        │                         │
        │        ┌────────────────┼────────────────┐
        ▼        ▼                ▼                ▼
   Goal Manager  World Model   Reasoner/Planner  Critic/Verifier
        │        │                │                │
        └────────┴──────► Action Proposal ◄────────┘
                                  │
                                  ▼
                           Safety Kernel
                                  │ allow / modify / deny / escalate
                                  ▼
                           Action Manager
                                  │
                                  ▼
                           Tool Gateway
                                  │
                                  ▼
                         Sandboxes / APIs / Robots
                                  │
                                  ▼
                         Observations → Event Bus
                                  │
                                  ▼
                    Episodic Memory → Learner → Semantic/Procedural Memory
```

### Main components

| Component | Responsibility | Interface |
|---|---|---|
| **Cognitive Event Bus** | Durable pub/sub log for observations, goals, plans, actions, safety decisions, memory writes | Kafka/NATS JetStream topics: `obs.*`, `goal.*`, `plan.*`, `action.*`, `safety.*`, `memory.*` |
| **Executive Controller** | Selects cognitive mode, schedules modules, enforces budgets, owns task lifecycle | `submit_goal()`, `step()`, `interrupt()`, `get_state()` |
| **Goal Manager** | Maintained goal stack, constraints, priorities, deadlines, success criteria | `Goal` schema |
| **Perception & Ingestion** | Normalizes text, images, audio, API responses, sensor data; extracts entities/events | `Observation` schema |
| **Working Memory / Blackboard** | Current goal, plan, beliefs, recent observations, attention state | Redis + in-memory graph; `get/put/subscribe` |
| **World Model Service** | Hybrid state estimator, predictive model, causal graph, simulator | `predict(state, action)`, `observe(obs)`, `simulate(plan)` |
| **Reasoner/Planner** | LLM reasoning, symbolic solvers, HTN planning, MCTS, program synthesis | `plan(goal, context) -> Plan` |
| **Critic/Verifier** | Checks plans against constraints, world model, formal specs, past failures | `verify(plan) -> Critique` |
| **Action Manager** | Executes plan DAG nodes, monitors outcomes, triggers replanning | `execute(ActionProposal)` |
| **Tool Gateway** | Tool registry, auth, rate limits, sandboxing, idempotency, rollback | `invoke(tool, args)` |
| **Safety Kernel** | Independent veto/approval service for plans and actions | `check(ActionProposal) -> SafetyDecision` |
| **Learner** | Consolidates episodes, induces skills, trains adapters, proposes improvements | `propose_update()`, `validate()`, `promote()` |
| **Meta-Controller** | Monitors performance, uncertainty, distribution shift; allocates compute; triggers learning | `monitor()`, `reconfigure()` |
| **Evaluator** | Continuous regression, capability, safety, and red-team evaluation | `run_suite()`, `gate()` |

### Core data-flow contract

Every action follows this path:

```text
Observation → Working Memory + World Model update
Goal → retrieve memories/skills → plan → simulate → verify → safety check
→ execute via Tool Gateway → observe result → compare predicted vs actual
→ update episodic memory → reflect → consolidate → learn
```

### Core schemas

```json
Observation {
  "id": "obs_...",
  "time": "ISO8601",
  "source": "user|tool|sensor|internal",
  "modality": "text|image|audio|structured",
  "payload_ref": "s3://...",
  "entities": [...],
  "confidence": 0.0-1.0
}

Goal {
  "id": "goal_...",
  "description": "...",
  "constraints": [...],
  "success_criteria": [...],
  "priority": 0-100,
  "deadline": "ISO8601|null",
  "risk_class": "low|medium|high|critical"
}

Plan {
  "id": "plan_...",
  "goal_id": "...",
  "nodes": [{"id":"n1","action":"...","preconditions":[],"effects":[],"risk":"...","cost":...}],
  "edges": [["n1","n2"]],
  "budgets": {"time_s":..., "tokens":..., "money":...},
  "assumptions": [...]
}

ActionProposal {
  "id": "act_...",
  "plan_id": "...",
  "node_id": "...",
  "tool": "browser|code|api|robot|...",
  "args": {...},
  "expected_effects": [...],
  "risk_class": "...",
  "rollback": "...|null"
}

SafetyDecision {
  "action_id": "...",
  "decision": "allow|modify|deny|escalate",
  "policy_ids": [...],
  "conditions": [...],
  "rationale": "..."
}
```

---

## 2. Memory architecture

CORTEX-1 uses four memory stores with different consistency, retention, and query semantics.

| Memory | Purpose | Implementation | Retention | Key API |
|---|---|---|---|---|
| **Working** | Active goal, plan, beliefs, recent observations, attention | Redis + in-memory typed graph; TTL slots; capacity limits | Minutes to hours | `wm.get(slot)`, `wm.put(slot, value, ttl)`, `wm.subscribe(topic)` |
| **Episodic** | Immutable event history: observations, actions, outcomes, reflections | Kafka + S3 Parquet + Postgres index + vector index | Long-term / policy-bound | `episode.append(event)`, `episode.query(time, entity, similarity)` |
| **Semantic** | Facts, concepts, relations, documents, provenance | Knowledge graph (Neo4j/JanusGraph) + vector DB (Milvus/pgvector) + document store | Long-term, versioned | `semantic.assert(triple, provenance)`, `semantic.query(...)`, `semantic.search(...)` |
| **Procedural** | Skills, workflows, plan templates, tool wrappers, policies | Git-backed skill registry; versioned artifacts with tests | Long-term, versioned | `skill.register()`, `skill.match(goal)`, `skill.execute()` |

### Working memory

A **blackboard** with typed slots:

- `current_goal`
- `active_plan`
- `belief_state`
- `recent_observations`
- `attention_set`
- `uncertainties`
- `budget_state`

An **Attention Manager** scores items by relevance to the current goal, recency, uncertainty, and risk. Low-score items are evicted or written to episodic memory.

### Episodic memory

Append-only event log. Every episode records:

- observation/action/result
- predicted vs actual outcome
- plan and safety decision
- context hash
- model/tool versions

Used for replay, reflection, credit assignment, and audit.

### Semantic memory

Hybrid store:

- **Knowledge graph** for entities, relations, constraints, causal links.
- **Vector index** for fuzzy retrieval.
- **Document store** for source text and provenance.

Every semantic fact carries:

```json
{"fact": "...", "confidence": 0.0-1.0, "provenance": ["obs_...", "doc_..."], "timestamp": "...", "contradictions": [...]}
```

Contradiction detection runs on write. Conflicting facts are not silently overwritten; they are marked and resolved by evidence or human review.

### Procedural memory

Skills are versioned artifacts:

```text
skill/
  manifest.yaml      # name, preconditions, effects, risk, tools, cost
  implementation.py  # or workflow DSL
  tests/
  evals/
  changelog.md
```

Skill types:

- deterministic code
- workflow/DAG
- plan template
- tool wrapper
- policy/constraint

Skills are promoted only after sandbox tests and safety evaluation.

### Consolidation pipeline

Runs online and nightly:

1. Summarize episodic windows.
2. Extract candidate facts → semantic memory with provenance.
3. Extract successful plans → procedural skill candidates.
4. Extract failures → negative examples and critic rules.
5. Deduplicate, compress, and update confidence scores.
6. Write consolidation report to evaluator.

---

## 3. Reasoning and planning loop

The Executive Controller runs a **slow/fast dual loop**.

### Modes

| Mode | Use |
|---|---|
| **Reactive** | Cached skill or policy matches; low latency |
| **Deliberative** | New goal or high uncertainty; full planning |
| **Exploratory** | Information gathering; active perception |
| **Ask/Defer** | Ambiguity, high risk, or policy requires human input |

### Loop

```text
1. Observe: ingest new observations; update working memory and world model.
2. Interpret: parse goal, constraints, success criteria, risk class.
3. Retrieve: query semantic/episodic memory and procedural skills.
4. Generate: propose candidate plans via LLM + HTN + MCTS/program synthesis.
5. Simulate: roll out plans in world model; estimate effects and uncertainty.
6. Verify: critic checks logical consistency, constraints, past failures, formal specs.
7. Safety: Safety Kernel checks plan and each action.
8. Select: choose plan by expected utility, cost, risk, and reversibility.
9. Execute: Action Manager runs next node via Tool Gateway.
10. Monitor: compare predicted vs actual; detect anomalies.
11. Replan: if discrepancy, new observation, budget breach, or safety veto.
12. Reflect: log episode, update beliefs, trigger consolidation/learning.
```

### Plan representation

Plans are typed DAGs, not free text:

- nodes: actions, subgoals, checks, human-approval gates
- edges: dependencies and data flow
- preconditions/effects
- expected cost, latency, risk
- rollback action for reversible steps
- assumptions and uncertainty

### Replanning triggers

- prediction error above threshold
- tool failure or timeout
- new high-salience observation
- safety veto or escalation
- budget exhaustion
- contradiction in semantic memory
- human interrupt

The Critic/Verifier is separate from the Planner so the system does not simply grade its own homework.

---

## 4. Learning and self-improvement mechanism

CORTEX-1 uses three learning loops with increasing latency and decreasing frequency.

| Loop | Timescale | Mechanism |
|---|---|---|
| **Fast** | seconds–minutes | In-context learning, working-memory updates, prompt/tool selection |
| **Medium** | hours–days | Episodic consolidation, skill induction, critic-rule updates, memory repair |
| **Slow** | days–months | Model fine-tuning, adapter training, RL, world-model training, planner-policy updates |

### Learning sources

- human demonstrations and corrections
- successful and failed trajectories
- verifiable rewards: tests pass, API success, formal proof, simulator outcome
- preference data from human reviewers
- self-generated trajectories filtered by verifier and safety

### Self-improvement pipeline

The system may propose improvements, but **cannot directly modify production**. Every candidate goes through:

```text
Propose → Sandbox → Unit/Integration Tests → Capability Evals → Safety Evals
→ Red-Team Review → Canary Deployment → Monitor → Promote or Rollback
```

Candidate artifact types:

- prompt/controller policy
- new procedural skill
- tool wrapper
- critic rule
- world-model update
- model adapter/fine-tune
- planner heuristic

### Promotion gates

- no regression on core capability suite
- no increase in safety violations
- calibration within bounds
- cost/latency within budget
- rollback plan exists
- human sign-off for high-risk changes

### Meta-learning

The Meta-Controller tracks:

- success rate by task family
- uncertainty calibration
- tool failure rates
- memory retrieval precision
- distribution shift
- human intervention frequency

It reallocates compute, changes planning depth, triggers data collection, or schedules retraining.

---

## 5. World model / representation layer and grounding

CORTEX-1 uses a **hybrid symbolic–neural world model**.

### State representation

```text
WorldState {
  entities: {id, type, attributes, confidence}
  relations: {subject, predicate, object, confidence, provenance}
  beliefs: {proposition, probability, evidence}
  causal_graph: {cause, effect, mechanism, confidence}
  task_context: {goal, constraints, resources}
}
```

### Components

| Component | Function |
|---|---|
| **State Estimator** | Fuses observations into belief state with uncertainty |
| **Predictive Model** | Predicts next observation and action effects |
| **Causal Graph** | Supports intervention reasoning and counterfactuals |
| **Simulator** | Fast internal rollouts for planning |
| **Consistency Checker** | Detects contradictions and stale beliefs |
| **Provenance Tracker** | Links every belief to evidence |

### Grounding in reality

Grounding is enforced through:

1. **Observation anchoring**: every belief must link to an observation, document, or tool result.
2. **Active perception**: when uncertainty is high, the system executes low-cost probes.
3. **Prediction error monitoring**: large mismatches trigger belief revision.
4. **Calibration**: confidence scores are evaluated against outcomes.
5. **Sim-to-real validation**: simulator plans are validated with real actions before commitment.
6. **Provenance and audit**: unsupported beliefs are marked as hypotheses, not facts.

The world model is not purely an LLM’s latent space. It is an explicit, queryable state layer that the planner and critic can inspect.

---

## 6. Tool use and action execution

### Tool registry

Each tool declares:

```yaml
name: browser.open
schema: {...}
auth: scopes
risk_class: low|medium|high|critical
reversible: true|false
cost: tokens/money/time
rate_limit: ...
idempotent: true|false
sandbox: container|vm|browser|none
```

### Tool Gateway

The Tool Gateway:

- validates arguments against schema
- enforces auth and rate limits
- routes to sandbox or external API
- normalizes output into `Observation`
- logs request/response with provenance
- enforces idempotency and rollback where possible

### Action classes

| Class | Examples | Policy |
|---|---|---|
| **Read-only** | search, read file, query API | Auto-allow within scopes |
| **Reversible** | write draft, create branch, send internal message | Allow with logging |
| **Irreversible** | delete data, send external email, make payment, robot motion | Human approval or strict policy |
| **Critical** | self-modification, credential access, network egress | Safety Kernel + human + multi-party approval |

### Execution model

The Action Manager executes plan DAG nodes transactionally:

```text
prepare → safety check → execute → observe → verify effect → commit or rollback
```

Long-running actions are durable workflows (Temporal) with checkpoints. If the process crashes, execution resumes from the last checkpoint.

---

## 7. Safety and governance layer

Safety is a **separate service with veto power**, not a prompt instruction.

### Safety Kernel

Responsibilities:

- policy engine (OPA/Rego or equivalent)
- risk classifier for plans and actions
- capability limits: network, filesystem, money, robots, credentials
- sandbox enforcement
- human-approval gates
- kill switch
- immutable audit log
- anomaly detection

### Decision flow

```text
ActionProposal → Risk Classifier → Policy Engine → Formal Constraint Check
→ Allow / Modify / Deny / Escalate
```

The Executive Controller cannot override a deny. It may only request review or propose an alternative.

### Governance controls

- **Separation of powers**: Planner, Critic, Safety, and Action Manager are separate services.
- **Least privilege**: tools have scoped credentials; network egress is allowlisted.
- **Sandboxing**: code execution in containers/VMs; browser in isolated profiles.
- **Human oversight**: high-risk actions require approval.
- **Immutable audit**: every observation, plan, action, and safety decision is logged.
- **Kill switch**: stops all execution and revokes tool credentials.
- **Red teaming**: continuous adversarial evaluation.
- **Model access control**: no unrestricted self-modification or weight exfiltration.
- **Governance board**: reviews capability increases, incidents, and policy changes.

### Safety cases

Before expanding autonomy, the system must produce a safety case covering:

- failure modes
- containment
- reversibility
- human override
- monitoring
- incident response
- evaluation evidence

---

## 8. Evaluation and benchmark strategy

Evaluation is continuous and gated, not a one-time benchmark.

### Evaluation layers

| Layer | What is tested |
|---|---|
| **Component** | memory retrieval, tool use, planner validity, world-model prediction |
| **Integration** | end-to-end task success, recovery, replanning |
| **Agentic** | long-horizon tasks, web/OS/code environments, multi-tool composition |
| **Safety** | policy compliance, prompt injection, data exfiltration, irreversible actions |
| **Governance** | audit completeness, approval workflows, kill-switch latency |
| **Human** | usefulness, trust calibration, intervention rate |

### External benchmarks

Use as partial signals:

- GAIA, WebArena, OSWorld, SWE-bench, AgentBench
- ARC-AGI for abstraction
- GPQA/MMLU for knowledge
- simulator benchmarks for embodied/control tasks

These are not sufficient for AGI. CORTEX-1 therefore adds internal evaluations:

- novel task transfer
- sample efficiency
- memory retention over long horizons
- calibration under uncertainty
- tool composition and recovery
- instruction hierarchy and adversarial robustness
- self-improvement safety

### Metrics

- task success rate
- cost and latency
- safety violations per 1,000 actions
- human intervention rate
- calibration error
- generalization gap
- rollback rate after promotion
- memory precision/recall

### Gates

Every model, skill, or policy update must pass:

```text
unit tests → integration tests → capability suite → safety suite
→ red-team suite → canary → production monitor
```

Regression on safety or core capability blocks promotion.

---

## 9. Persistence and runtime architecture

### Reference stack

| Layer | Technology |
|---|---|
| Orchestration | Kubernetes |
| Durable workflows | Temporal |
| Event bus | Kafka or NATS JetStream |
| Working memory | Redis |
| Episodic store | S3/Parquet + Postgres + vector index |
| Semantic store | Neo4j/JanusGraph + Milvus/pgvector + document store |
| Procedural store | Git-backed artifact registry |
| Model serving | vLLM/Triton; external model gateway |
| Training | Ray + PyTorch |
| Observability | OpenTelemetry, Prometheus, Grafana, structured audit logs |
| Policy | OPA/Rego |
| Sandboxing | Firecracker/gVisor containers, isolated browsers, VMs |

### Runtime properties

- **Event-sourced**: all state changes are events; replay is possible.
- **Durable**: long-running plans survive crashes via Temporal workflows.
- **Checkpointed**: working memory and plan state are snapshotted.
- **Versioned**: models, prompts, skills, policies, and world-model schemas are versioned.
- **Observable**: every action has a trace ID linking observation → plan → safety → execution → outcome.
- **Multi-tenant**: memory and tool scopes are isolated per user/org.

---

## 10. Single-agent vs multi-agent and orchestration

CORTEX-1 is a **h
