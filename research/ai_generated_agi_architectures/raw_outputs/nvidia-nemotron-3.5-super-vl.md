> **Attribution** — System: NVIDIA Nemotron 3.5 Super VL | Model: nvidia/nemotron-3.5-super-vl:free | Provider/tool: OpenRouter (free tier) | Collected: 2026-12-01 (UTC) | Finish reason: length | Generation: temperature 0.7, max_tokens 4000 (shared prompt, see ../prompts.md)
> This file is the model's raw output with only this attribution header added. Body text is unmodified.

**Reference Architecture: CogniCore AGI**

This is an engineering specification for a general-purpose cognitive system. It is deliberately hybrid (connectionist + symbolic), multi-agent internally but single-agent externally, and buildable with current or near-term tooling (PyTorch/JAX, vLLM, Ray, Kubernetes, pgvector, Neo4j, Firecracker/Wasmtime). No new physics or undiscovered algorithms are required; the novelty is in the integration and control loops.

---

## 1. Overall Cognitive Architecture

**Topology:** Blackboard + publish-subscribe bus with a central **Cognitive Supervisor (CCS)** arbitrating attention and goal priority. The system presents as one coherent agent to the outside world, but internally decomposes into specialized micro-services/agents.

### Main Components

| Component | Responsibility | Tech Stack (Near-Term) |
|---|---|---|
| **Cognitive Supervisor (CCS)** | Goal stack, mode switching (reactive vs. deliberative), attention budgeting, arbitration between agents | Python/Go service on Ray; gRPC control plane |
| **Perception Fabric (PF)** | Multimodal encoding (text, image, audio, telemetry) into shared latent space | vLLM + custom ViT/Whisper encoders; TensorRT |
| **Latent World Model (LWM)** | Dynamics prediction `z_{t+1} = f(z_t, a_t)`; counterfactual rollout | Transformer/RSSM in PyTorch/JAX |
| **Deliberative Planner (DP)** | Tree-of-Thoughts / MCTS over LWM; compiles plans to executable DAGs | Python + Ray actors |
| **Reactive Controller (RC)** | Sub-second reflexes (e.g., safety veto, sensorimotor loops) | C++/Rust hard real-time loop |
| **Action Executive (AX)** | Tool scheduling, sandboxed execution, telemetry ingestion | Firecracker microVMs / Wasmtime; OpenAPI adapter |
| **Memory Fabric (MF)** | Unified working, episodic, semantic, procedural store | Postgres + pgvector, Neo4j, Redis, S3 |
| **Safety Governor (SG)** | Policy evaluation, constitutional review, kill switch | Separate process; allowlist engine + LLM critic |
| **Self-Improvement Daemon (SID)** | Offline consolidation, adapter training, architecture mutation proposals | Kubernetes Jobs; PEFT/QLoRA; DPO |

### Data Flow (Steady State)

```
Environment/Sensors
       |
       v
[Perception Fabric] --> [Latent World Model] --> [Memory Fabric]
       |                                               ^
       v                                               |
[Cognitive Supervisor] <-------------------------------+
       |
       v (goal + context)
[Deliberative Planner] --> [Execution DAG]
       |                          |
       v                          v
[Safety Governor] --> [Action Executive] --> Environment
       |                          |
       v                          v
[Telemetry Bus] ----------------> [Memory Fabric]
```

---

## 2. Memory Architecture

All memory tiers are exposed through a single **Memory Fabric API** (`MF.read`, `MF.write`, `MF.query`). Data is stored in columnar + row formats depending on access pattern.

### 2.1 Working Memory (WMem)
- **Purpose:** Active context window, current goal frame, scratchpad tensors, active tool-call state.
- **Implementation:** Redis Streams + CUDA-pinned memory ring buffer. Fixed capacity (e.g., last 32k tokens + 512 active tensor slots).
- **Interface:**
  ```protobuf
  message WMemSlot {
    string key = 1;
    bytes payload = 2;          // serialized tensor or text chunk
    int64 ttl_ms = 3;
    float attention_weight = 4;
  }
  service WorkingMemory {
    rpc Write(WMemSlot) returns (google.protobuf.Empty);
    rpc Read(string key) returns (WMemSlot);
    rpc Attend(AttentionQuery) returns (stream WMemSlot); // top-k by weight + similarity
  }
  ```
- **Eviction:** LRU + attention-weighted decay. Surviving chunks are promoted to Episodic Memory at cycle boundaries.

### 2.2 Episodic Memory (EMem)
- **Purpose:** Timestamped, causally linked event log (experience replay buffer).
- **Implementation:** Append-only Postgres table with `pgvector` index; raw blobs in S3.
- **Schema:**
  ```sql
  CREATE TABLE episodic_events (
    event_id UUID PRIMARY KEY,
    timestamp TIMESTAMPTZ NOT NULL,
    agent_id TEXT NOT NULL,
    modality TEXT NOT NULL, -- 'vision','text','tool_result','reward'
    raw_ref TEXT NOT NULL,  -- S3 URI
    embedding VECTOR(4096),
    causal_parent UUID REFERENCES episodic_events(event_id),
    outcome_reward FLOAT,
    grounded_confidence FLOAT
  );
  ```
- **Retrieval:** Hybrid semantic + temporal (`WHERE timestamp > now() - interval '1 hour' ORDER BY embedding <=> $1 LIMIT 50`).

### 2.3 Semantic Memory (SMem)
- **Purpose:** Generalized facts, concepts, ontologies, abstractions distilled from episodes.
- **Implementation:** Neo4j property graph + Milvus/Weaviate embedding index for entity vectors.
- **Schema (Neo4j):**
  ```
  (:Entity {id, name, type, embedding}) -[:REL {predicate, confidence, source_event}]-> (:Entity)
  (:Concept {id, definition, grounding_score})
  ```
- **Consolidation Pipeline:** A nightly batch job samples EMem, uses an LLM to extract `(subject, predicate, object)` triples, and upserts them into Neo4j. Triples with `grounding_score < 0.3` are flagged for re-grounding via tool interaction.

### 2.4 Procedural Memory (PMem)
- **Purpose:** Reusable skills, policies, and behavior templates.
- **Implementation:** OCI-compliant registry (e.g., Harbor) + S3 for artifacts.
- **SkillSpec:**
  ```protobuf
  message Skill {
    string id = 1;
    string name = 2;
    string signature = 3;           // JSON Schema input/output
    bytes code = 4;                 // Python or Wasmtime module
    bytes lora_adapter = 5;         // PEFT weights if skill is model-mediated
    repeated string preconditions = 6;
    repeated string postconditions = 7;
    float success_rate = 8;
    int64 last_updated = 9;
  }
  ```
- **Retrieval:** DP queries PMem by matching current `GoalFrame` preconditions against `Skill.preconditions` using semantic similarity + symbolic unification.

---

## 3. Reasoning and Planning Loop

The system runs two coupled loops: a **reactive
