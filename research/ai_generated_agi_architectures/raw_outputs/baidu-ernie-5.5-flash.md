> **Attribution** — System: Baidu ERNIE 5.5 Flash (preview) | Model: baidu/ernie-5.5-flash-preview:free | Provider/tool: OpenRouter (free tier) | Collected: 2026-12-01 (UTC) | Finish reason: length | Generation: temperature 0.7, max_tokens 4000 (shared prompt, see ../prompts.md)
> This file is the model's raw output with only this attribution header added. Body text is unmodified.

# An Engineering Architecture for AGI

**Name:** `cog` — a *bounded deliberation loop* wrapped around a learned fast policy, with explicit external memory, a dual-representation world model, a mediated effector path, and a governance layer that is deterministic code rather than another model call.

The central bet: general intelligence is not one model doing everything. It is a **runtime** that allocates a bounded reasoning budget over an explicitly represented state, grounded by an effector loop with real error feedback, and improved by a closed data flywheel. The LLM is a component, not the system.

---

## 1. Overall cognitive architecture

Eight planes, each with a narrow contract. Data flows upward as *observations/claims*, downward as *intentions/actions*.

```
┌──────────────────────────────────────────────────────────────────────┐
│ PLANE 0  Substrate        microVM/container per episode, GPU pool,   │
│                           WAL event log, secrets broker, egress proxy │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 1  Fast Policy      Policy π_θ(a | context) — 100–400ms,       │
│ (System 1)                proposes, never executes.                   │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 2  Deliberator      budgeted search: plan → simulate → critique │
│ (System 2)                → commit. Owns the reasoning budget.        │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 3  Memory           Working / Episodic / Semantic / Procedural   │
│                           behind one MemoryBus.                       │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 4  World Model      Latent dynamics net + typed symbolic state  │
│                           (blackboard) + physics/geometry sim.        │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 5  Effector         CapabilityRegistry → Sandboxed Executors.   │
│                           The ONLY path to the outside world.         │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 6  GOVERNOR         deterministic policy engine + risk scorer  │
│ (orthogonal)              + human approval + immutable audit. Veto    │
│                           power over Plane 5 and Plane 7.             │
├──────────────────────────────────────────────────────────────────────┤
│ PLANE 7  Learner          offline: traces → datasets → distillation / │
│                           preference opt / skill synthesis. Shadow    │
│                           eval gates. Never online self-modification. │
└──────────────────────────────────────────────────────────────────────┘
```

**Main loop (the whole system in 12 lines):**

```python
def tick(obs):
    ctx = wm.assemble(obs, budget_tokens=50_000)          # Plane 3
    state = worldmodel.update(obs)                         # Plane 4
    proposal = policy.propose(ctx, state)                  # Plane 1
    if proposal.confidence > τ and not proposal.needs_deliberation:
        plan = proposal                        # fast path
    else:
        plan = deliberator.search(state, ctx,
                                  budget=Budget(wall_s=30, tokens=40_000,
                                                usd=0.50))   # Plane 2
    decision = governor.evaluate(plan, state)              # Plane 6 — may VETO
    if decision.holds_for_human: plan = human_approval(plan)
    result = effector.execute(decision.approved_plan)       # Plane 5
    wm.record(episode_step(obs, plan, result))
    worldmodel.observe(result)                             # error signal → update
    return result
```

Key property: **the policy cannot touch Plane 5 directly.** Every action is an object that must serialize, pass the Governor, and be dispatched by the Effector. There is no bypass channel, no "reasoning out loud" that is itself an action.

---

## 2. Memory architecture

One `MemoryBus` with four backing stores and a single typed query interface.

| Store | Backing tech | Contents | Retrieval |
|---|---|---|---|
| **Working** | Redis / in-process, TTL'd | last ~200 steps of obs, subgoals, active plan, open questions | always in context (assembled, not searched) |
| **Episodic** | Append-only WAL (Kafka→Parquet) + vector index | `(episode, t, obs, action, outcome, valence, causal_links)` | hybrid: BM25 + dense + recency × salience; learned reranker |
| **Semantic** | Postgres + pgvector, typed graph edges | belief triples with provenance & confidence, ontology | typed SPARQL-ish queries + graph expansion |
| **Procedural** | Artifact registry (git + object store) | skills: signature, preconditions, effects, cost model, success stats, version | capability matching on typed signature |

**Schemas.**

```protobuf
message MemoryItem {
  bytes  id;                  // content hash → dedup, immutability
  string store;               // working|episodic|semantic|procedural
  int64  t_created, t_last_access;
  float  salience;            // [0,1], learned
  float  decay;               // half-life in seconds
  string provenance;          // {source, trusted:bool, chain:[ids]}
  oneof payload {
    Belief     belief;        // subject, predicate, object, confidence, supports:[obs_id]
    Episode    episode;
    SkillRef   skill;
  }
}
```

**Consolidation** is a nightly offline job, not an online process:
- Episodic → semantic
