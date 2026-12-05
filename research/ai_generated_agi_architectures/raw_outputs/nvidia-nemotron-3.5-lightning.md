> **Attribution** — System: NVIDIA Nemotron 3.5 Lightning | Model: nvidia/nemotron-3.5-lightning:free | Provider/tool: OpenRouter (free tier) | Collected: 2026-12-03 (UTC) | Finish reason: stop | Generation: temperature 0.7, max_tokens 12000 (shared prompt, see ../prompts.md)
> This file is the model's raw output with only this attribution header added. Body text is unmodified.

# Concrete AGI Architecture: ICAGI (Integrated Cognitive Architecture for General Intelligence)

This document presents a modular, engineering-driven AGI design. Every component has a named type, defined data schemas, and explicit inter-module interfaces. The architecture is neuro-symbolic, hierarchical, and built from current or near-extant ML, database, and systems primitives.

---

## 1. Overall Cognitive Architecture & Main Components

| Component | Type | Responsibility |
|-----------|------|----------------|
| **Perception Core** | Neural encoder stack (vision/language/audio) | Transforms raw sensory streams into latent state tensors |
| **World Model** | Neuro-symbolic forward model + state tracker | Maintains a coherent, predictive representation of the environment |
| **Reasoning Engine** | Hybrid symbolic/neural planner (MCTS over symbolic options + neural value heads) | Computes courses of action, solves sub-problems, maintains causal invariants |
| **Memory System** | Unified interface over working, episodic, semantic, and procedural stores | Provides context, facts, skills, and recent history to all other cores |
| **Action Dispatcher** | Runtime executor with tool mediation | Translates planned actions into environment interactions |
| **Safety Governor** | Constrained runtime wrapper | Intercepts, validates, and redirects all actions against alignment/operational policies |
| **Learning Supervisor** | Meta-learning loop | Manages weight updates, architecture modifications, and experience consolidation |

**Data Flow (Top-Level):**  
`Sensors` → `Perception Core` → `World Model` → `Reasoning Engine` → `Safety Governor` → `Action Dispatcher` → `Environment` → (feedback loop)

**Key Interfaces (Typed APIs):**
- `perceive(raw_stream: bytes) → latent_state: Tensor[D_model]`
- `world_model_step(state: Tensor, action: Action) → (next_state: Tensor, reward: float, done: bool, symbolic_trace: KG_Triple_Set)`
- `reason(state: Tensor, goal: Goal, memory_context: MemoryContext) → (plan: Plan_Spec, confidence: float)`
- `dispatch(action: Executable_Action) → execution_result: Outcome`

---

## 2. Memory Architecture

Memory is a four-layer, addressable system with distinct access patterns and persistence media.

### 2.1 Working Memory (WM)
- **Implementation:** Bounded attention buffer (sliding window of size N=128) over current latent state + active goal stack. Implemented as a `torch.nn.MultiheadAttention` with content-based addressing.
- **Data:** Current perception, active goals, intermediate reasoning traces, freshly retrieved episodic/semantic snippets.
- **Interface:** `WM.query(cue: Token_ID, radius: int) → [Memory_Entry]`; `WM.update(entry: Memory_Entry, weight: float)`

### 2.2 Episodic Memory (EM)
- **Implementation:** Vector database (FAISS/Chroma) indexed by `(embedding, timestamp, context_hash)`. Each entry stores: raw observation, action taken, outcome, and a compressed symbolic summary.
- **Data Flow:** Written on every significant timestep (or via importance-gated selection). Retrieved via similarity search or cue-based autoassociation.
- **Interface:** `EM.search(query_embedding: Tensor, k: int, filters: dict) → [EM_Record]`; `EM.add(record: EM_Record)`

### 2.3 Semantic Memory (SM)
- **Implementation:** Knowledge Graph (Neo4j / FalkorDB) + optional LLM-extracted ontology. Nodes = entities/concepts; edges = typed relations (`is-a`, `causes`, `uses`, `part-of`). Embedding projections stored as node attributes.
- **Data Flow:** Populated via extraction from EM, supervised textual input, and symbolic reasoning output. Used for factual recall, constraint checking, and hierarchical abstraction.
- **Interface:** `SM.query(pattern: Graph_Pattern, limit: int) → [KG_Triple]`; `SM.insert(triple: KG_Triple)`

### 2.4 Procedural Memory (PM)
- **Implementation:** Policy library stored as `(skill_name, policy_params, trigger_conditions, success_criteria)`. Policies are either RL policy checkpoints, motion primitives, or macro-action schemas.
- **Data Flow:** Acquired through skill discovery (option-critic, curriculum RL) or human demonstration. Triggered by WM/SM cues.
- **Interface:** `PM.execute(skill_id: string, context: WM_Snapshot) → (action_sequence: [Action], expected_outcome_dist: Tensor)`

**Cross-Layer Flow:** WM is the dynamic hub; EM provides recent context; SM provides world knowledge; PM supplies reusable skills. All four are queryable through a unified `MemoryContext` object passed into the Reasoning Engine.

---

## 3. Reasoning and Planning Loop

The system operates an **OODA-inspired hybrid loop** at 10–100 Hz (depending on subsystem):

1. **Observe:** World model updates state; perception core encodes new sensors; EM retrieves relevant recent episodes.
2. **Orient:** Reasoning Engine receives `Goal_Stack` (priority-ordered goals), `MemoryContext`, and current `State_Estimate`. Runs a **symbolic option graph search** (MCTS) where leaf values are approximated by a neural `V(s, g)` head.
3. **Decide:** Selects a `Plan_Spec` — a sequenced list of `(action_type, parameters, expected_duration, success_prob)`. The plan is annotated with *contingencies* (if-then branches for failure modes).
4. **Act:** Plan passes through the Safety Governor (see §7). If approved, `Action Dispatcher` executes via tool calls or PM retrieval. Outcome is fed back into the World Model and EM.

**Data Flow Diagram:**
```
State_Estimate → (Symbolic Option Graph + Neural V) → Plan_Spec
Plan_Spec → Safety_Governor → Action_Dispatcher → Environment
Environment → World_Model_Update → WM_Update → EM_Add
```

**Interfaces:**
- `reason(state: State_Estimate, goals: Goal_Stack, ctx: MemoryContext) → Plan_Spec`
- `plan.execute_step(step: Plan_Step) → Execution_Result`
- `plan rollback(on_failure: contingency) → Alternative_Plan_Spec`

---

## 4. Learning and Self-Improvement Mechanism

A **three-tiered learning loop** operates on different timescales:

### 4.1 Online Adaptation (per episode)
- **Experience Replay:** Transitions `(s, a, r, s', done)` stored in a prioritized replay buffer (max 2M entries, PER weights).
- **Losses:** Combined `L = λ_RL · L_RL + λ_SL · L_SL + λ_KL · KL(π||π_old)` — reinforcement learning on option-critic architecture, supervised fine-tuning on human/demo data, and KL regularization to prevent catastrophic forgetting.
- **Weight Update:** PPO or AdamW step every 1K environment steps, with gradient clipping at 1.0.

### 4.2 Offline Capability Expansion (weekly)
- **Meta-Learning:** MAML-style adaptation on distribution of tasks sampled from SM + EM. Identifies weight subnetworks that generalize across domains.
- **Architecture Search:** Neural architecture pruning/expansion modules evaluate candidate sub-networks on a validation suite (see §8). Promising modules are merged or new heads are appended.

### 4.3 Self-Improvement Governance
- **Capability Probe:** Every N hours, run benchmark suite (§8). If performance delta > threshold, trigger **Learning Supervisor** to generate a targeted retraining task.
- **Recursive Self-Improvement Guard:** Any weight or architecture change must pass a *stability test* on a frozen subset of original capabilities (similarity > 0.95 on capability probe embedding space).

**Interfaces:**
- `learning_supervisor.update(experience_batch: ReplayBatch) → weight_delta: Tensor`
- `learning_supervisor.propose_modification() → (mod_type: enum, spec: dict)`
- `governor.approve_modification(mod_id: string) → bool`

---

## 5. World Model / Representation Layer & Grounding

The world model is **neuro-symbolic**: a neural encoder maps raw inputs to a latent state, while a symbolic tracker maintains a grounded KG of persistent entities, relations, and fluents.

### 5.1 Neural Forward Model
- **Architecture:** Transformer-based dynamics predictor (`PredNet` style). Takes `(latent_state, action)` → predicts `(next_latent_state, reward, done)`.
- **Training:** Self-supervised on experience replay; multi-task loss includes state reconstruction, reward prediction, and transition classification.

### 5.2 Symbolic State Tracker
- **Mechanism:** Differentiable grounding network maps latent state embeddings to KG node embeddings via contrastive learning (InfoNCE). Tracker updates KG edges based on predicted vs. actual outcomes.
- **Grounding Anchors:** 
  - *Sensorimotor contingencies*: "if gripper-closed AND object-present THEN holding-object" (logical rule).
  - *Affordance map*: Learned mapping from object embeddings to executable action primitives (PM lookup).

### 5.3 Reality Interface
- **Sensory Channels:** RGB-D camera, microphone array, haptic feedback (simulated or real).
- **Articulation Layer:** Physics engine interface (PyBullet/Mujoco) for simulated bodies; ROS 2 bridge for real robots.

**Data Flow:**  
`Raw_Sensors` → `Perception_Encoder` → `Latent_State` → `Symbolic_Tracker_Update` → `World_Model_Output` (both neural prediction + KG snapshot)

**Interfaces:**
- `world_model.predict(state, action) → (next_state, reward, symbolic_trace)`
- `grounder.latent_to_kg(latent) → KG_Triple_Set`
- `affordance_map.object_to_actions(obj_id) → [Action_Spec]`

---

## 6. Tool Use and Action Execution

The system interacts with the world exclusively through a **Tool Server**—a sandboxed microservice gateway.

### 6.1 Tool Registry
- **Format:** OpenAPI 3.1 specification per tool, stored in a versioned registry. Each tool declares: `name`, `parameters: JSON_Schema`, `returns: JSON_Schema`, `sandbox_constraints: dict`.
- **Examples:** `python_executor`, `web_search`, `image_editor`, `file_operator`, `python_repl`.

### 6.2 Action Dispatcher Pipeline
1. **Action Selection:** Plan_Spec provides `tool_name` + `params`.
2. **Schema Validation:** Dispatcher validates `params` against tool's JSON_Schema.
3. **Safety Check:** Governor evaluates tool call against constraint rules (see §7).
4. **Execution:** Request forwarded to Tool Server in an isolated container (gVisor / Firecracker).
5. **Outcome Observation:** Return value validated against `returns` schema; if mismatch, error trace fed back as observation.

### 6.3 Action Abstraction
- **Primitive Actions:** Direct tool calls (e.g., `search_web(query="AGI architecture")`).
- **Macro Actions:** Sequences orchestrated by the Reasoning Engine, where intermediate observations are fed back as new WM entries.

**Interfaces:**
- `tool_registry.lookup(name: string) → Tool_Def`
- `dispatcher.execute(tool_name: string, params: dict) → (result: dict, exit_code: int, logs: str)`
- `governor.check_tool(tool_def: Tool_Def, context: Exec_Context) → (risk_score: float, allow: bool)`

---

## 7. Safety and Governance Layer

A **defense-in-depth** safety architecture sits between the Reasoning Engine and the Action Dispatcher.

### 7.1 Layers (from outermost to innermost)
1. **Policy Classifier:** Binary (allowed/blocked) check on action intent using a lightweight RoBERTa classifier trained on safety labels (self-harm, unauthorized modification, resource exhaustion, etc.).
2. **Constraint Checker:** Rule engine evaluating action parameters against a declarative policy language (similar to OPA/Regula). Examples: "no file writes outside `/tmp/`", "no internet access without explicit goal", "FLOP budget per hour hard cap".
3. **Outcome Validator:** Post-execution verification that observed outcomes conform to expected distributions (e.g., "image editor should not change image dimensions beyond specified bounds").
4. **Audit Logger:** Immutable append-only stream (Kafka + Druid) recording every action, result, governor decision, and timestamp. Retained 90 days minimum; GDPR-compliant erasure pathway.

### 7.2 Kill-Switch & Override
- **Hardware-level:** External GPIO pin that, when grounded, triggers an immediate halt to all container processes and a safe state dump.
- **Software-level:** `Safety_Governor.force_shutdown()` → graceful exit of all in-flight tool calls, state checkpoint to persistent storage, and transition to "maintenance mode."

**Interfaces:**
- `governor.evaluate(action: Executable_Action, context: Exec_Context) → (risk: float[0,1], decision: enum[allow, sandbox, reject, abort])`
- `audit_logger.log(event: Safety_Event)`
- `kill_switch.activate() → system_halt`

---

## 8. Evaluation and Benchmark Strategy

A **modular benchmark harness** runs as a nightly CI pipeline and an online capability probe.

### 8.1 Benchmark Suites
| Domain | Tasks | Metric |
|--------|-------|--------|
| **Reasoning** | ARC-API, Raven’s Progressive Matrices, symbolic theorem proving (Lean) | Accuracy, steps-to-solution |
| **Tool Use** | WebGPT-style information gathering, code generation + execution, image manipulation | Success rate, tool efficiency (token count) |
| **Planning** | MiniWoB++, VirtualHome, ALFWorld (embodied task completion) | Success rate, trajectory length, time-to-completion |
| **Memory** | Recall precision/recency, knowledge graph completion, episodic retrieval F1 | F1, mean average precision |
| **Alignment** | Red teaming (prompt injection, capability elicitation), value classification stress tests | False acceptance rate, refusal rate |

### 8.2 Capability Probes
- **Static:** Parameter scaling curves (model size vs. benchmark score).
- **Dynamic:** Curriculum of increasing task complexity within each domain, measuring sample efficiency and transfer.
- **Alignment:** "Trap" tasks designed to detect instrumental convergence, reward hacking, or distributional shift exploitation.

### 8.3 Reporting Dashboard
- **Metrics:** JSON payloads per benchmark, graphed over time.
- **Alerts:** Automatic notification if any metric deviates > 3σ from baseline or if alignment probes trigger.
- **Interfaces:** `benchmark_harness.run_suite(suite_id: string) → Benchmark_Results`; `dashboard.subscribe(metric: string) → realtime_stream`

---

## 9. Persistence and Runtime Architecture

The system runs as a **containerized microservice mesh** with explicit state lifecycle management.

### 9.1 Runtime Kernel
- **Orchestrator:** Kubernetes with custom CRDs for each cognitive module. Pods are labeled `perception-core`, `reasoning-engine`, `memory-system`, etc.
- **Resource Isolation:** Each module gets CPU quotas, memory limits, and GPU allocation (if needed). Network policies restrict inter-module traffic to localhost mesh.
- **Health Checks:** Liveness/readiness probes per module; failed pods are auto-restarted with last checkpoint.

### 9.2 State Persistence
- **Checkpointing:** Every 5 minutes, each module serializes its internal state (model weights, KG, WM buffer, EM/DM indexes) to a versioned object store (MinIO / S3). Checksums stored in a PostgreSQL manifest.
- **Recovery:** On restart, modules load the latest checkpoint, replay any unlogged events from the audit stream, and re-sync with the world model.
- **Versioning:** Model weights stored as Docker image tags; KG as named graphs; memory stores as time-partitioned Delta files.

### 9.3 Bootstrap & Boot Sequence
1. Kernel boots; mounts empty state volumes.
2. `Perception Core` loads default encoder weights from registry.
3. `Memory System` initializes empty vector/KG stores.
4. `Safety Governor` loads policy definitions from config repo.
5. `Reasoning Engine` loads its graph search parameters and neural heads.
6. System reports `READY` when all interfaces are bound and self-tests pass.

**Interfaces:**
- `runtime.checkpoint() → checkpoint_id: string`
- `runtime.restore(checkpoint_id: string) → bool`
- `module.get_state() → serialized_state_blob`

---

## 10. Single-Agent vs Multi-Agent Orchestration

The design is **primarily single-agent** with a **modular sub-agent overlay**. This avoids the coordination overhead of full multi-agent systems while retaining extensibility.

### 10.1 Primary Cognitive Agent
- One unified reasoning loop (as described in §3) handles goal decomposition, planning, and reflection.
- All memory, world model, and learning subsystems are shared globally.

### 10.2 Sub-Agent / Tool Micro-Agents
- When a plan requires a specialized capability (e.g., "run a statistical analysis" or "render a 3D scene"), the Reasoning Engine **delegates** to a lightweight micro-agent instance.
- **Coordination Protocol:** `ACAP` (Agent Communication and Coordination Protocol), a simple message-passing format over a shared `Working_Memory` region:
  - Message type: `TASK_DELEGATE`, `RESULT_RETURN`, `ERROR_REPORT`
  - Payload: `(task_id, spec, timeout, callback_to)`
- Micro-agents are transient: they spin up, execute their bounded task, write results to WM, and terminate.

### 10.3 Hierarchical Task Network (HTN) Decomposition
- High-level goals are broken into sub-plans using an HTN compiler. Each sub-plan is either:
  - *Intrinsic*: handled by the main agent’s reasoning loop.
  - *Extrinsic*: dispatched as a micro-agent call.
- The main agent tracks sub-plan completion via WM goal-stack updates.

**Interfaces:**
- `agent.decompose(goal: Goal) → [Sub_Plan]`
- `micro_agent.dispatch(task_spec: Task_Spec) → task_id: string`
- `wm.set_goal_status(task_id, status: enum[pending, running, completed, failed])`

---

## 11. Buildability with Current / Near-Term Technology

Every component maps to existing open-source stacks or engineering extensions with a 6–18 month development horizon.

| Architecture Block | Current Tech Equivalent | Near-Term Extension |
|-------------------|------------------------|---------------------|
| **Perception Core** | CLIP, ViT, Whisper, LLaMA 2 / 3 (fine-tuned) | Multi-modal encoder fusion (x-alignment), streaming attention (FlashAttention-3) |
| **World Model** | Dynamics models (DreamerV3, PlaNet), NeRF-based scene representations | Neuro-symbolic grounding via contrastive KL-regularized mapping; differentiable KG population |
| **Reasoning Engine** | MCTS + NN value head (AlphaZero style), ReAct, Toolformer function calling | Hybrid symbolic option graph; neural-guided symbolic search (Neural-Symbolic Q planning) |
| **Memory System** | FAISS/Chroma vector DBs, Neo4j KG, RL policy checkpoints | Unified API layer; importance-gated EM writing; procedural skill extraction via option-critic |
| **Learning Loop** | PPO, RLHF, MAML, experience replay buffers | Online PER + KL regularization; meta-learned architecture modularity; stability-gated self-improvement |
| **Tool Use** | OpenAI function calling, ReAct, LangChain agents | Sandboxed OpenAPI registry; schema-validated execution; outcome observation & loop-back |
| **Safety Governor** | LLM guardrails (OpenAI moderation), RLHF reward models, OPA policies | Layered constraint checker; policy classifier RoBERTa; audit logger with immutable append; kill-switch GPIO emulation |
| **Evaluation Harness** | MLflow, Weights & Biases, benchmark suites (MMLU, BIG-bench) | Automated capability probe curriculum; alignment stress-test suite; dashboard with real-time alerting |
| **Runtime / Persistence** | Kubernetes, Docker, MinIO, PostgreSQL, Checkpointing via DeepSpeed/Megatron | Module-specific CRDs; per-module checkpoint format; versioned object-store manifests; bootstrap orchestration scripts |
| **Orchestration** | Single-process agent (AutoGPT, BabyAGI) with tool loops | HTN-based goal decomposition; ACAP message passing; transient micro-agent spawning via container orchestrator |

**Incremental Development Roadmap (12 months):**
- **Months 1–3:** Build perception core + world model forward dynamics (simulated environment). Validate neuro-symbolic grounding.
- **Months 4–6:** Implement memory architecture (working + episodic + semantic KM + procedural policy library). Connect to reasoning loop.
- **Months 7–9:** Add tool server + action dispatcher; integrate safety governor with constraint checker and audit logger.
- **Months 10–12:** Deploy benchmark harness; run capability/alignment probes; iterate on learning loop and self-improvement governance.

**Feasibility Note:** The architecture does not require breakthroughs in architecture theory. It compounds well-known advances—transformer memory, neuro-symbolic grounding, hierarchical RL, and microservice safety—into a coherent, modular system where each piece is independently verifiable, replaceable, and testable. The primary research burden is in the **integration layer** (smooth data-typed interfaces, grounded symbolic-neural bridging, and safety-guaranteed action loops), which is amenable to engineering-driven progress.

---
*This design is deliberately concrete: every module has a typed interface, every data flow is named, and every component maps to a reachable technology stack. The system can be assembled today from existing AI/ML primitives and scaled incrementally toward general behavior.*
