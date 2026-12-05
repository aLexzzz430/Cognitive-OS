> **Attribution** — System: NVIDIA Nemotron 3 Ultra | Model: nvidia/nemotron-3-ultra-550b-a55b:free | Provider/tool: OpenRouter (free tier) | Collected: 2026-12-01 (UTC) | Finish reason: length | Generation: temperature 0.7, max_tokens 1600 (shared prompt, see ../prompts.md)
> This file is the model's raw output with only this attribution header added. Body text is unmodified.

# AGI System Architecture Specification: **Project "Cortex"**

**Version:** 1.0
**Classification:** Technical Design Document
**Target Stack:** Kubernetes (K8s), gRPC/Protobuf, Apache Arrow/Parquet, PyTorch/JAX, Redis/Valkey, RocksDB, PostgreSQL (pgvector), Neo4j, WebAssembly (Wasm), eBPF.

---

## 1. Overall Cognitive Architecture: **Modular Neuro-Symbolic Cognitive Cycle (MNSCC)**

The system is **not** a single monolithic model. It is a distributed system of specialized services communicating via a **Cognitive Bus (Event Sourcing / CQRS pattern)**.

### Top-Level Components (Microservices)

| Component | Responsibility | Technology | Interface (gRPC/Protobuf) |
| :--- | :--- | :--- | :--- |
| **Sensory Gateway (SG)** | Multimodal ingestion (text, vision, audio, proprioception), tokenization, normalization. | ONNX Runtime / TensorRT, FFmpeg, Whisper.cpp, SigLIP | `IngestStream(RawSensorData) -> NormalizedObservation` |
| **Perception & Grounding Engine (PGE)** | Entity extraction, state estimation, binding sensory data to World Model entities. | Vision Transformers (ViT), YOLO-NAS, CLIP/SigLIP, SAM2 | `GroundObservation(NormalizedObservation) -> GroundedFactSet` |
| **Working Memory Buffer (WMB)** | High-speed, limited-capacity context window (active consciousness). | **Redis Cluster (Valkey)** + **Custom LRU/LFU Eviction + Vector Index (HNSW)** | `ReadContext(QueryVector) -> ContextBlock`, `WriteContext(FactSet)` |
| **Long-Term Memory Service (LTMS)** | Episodic, Semantic, Procedural storage & retrieval (See Sec 2). | **PostgreSQL/pgvector (Semantic)**, **Neo4j (Episodic/Graph)**, **RocksDB (Procedural/Blobs)** | `Store(MemoryTrace)`, `Retrieve(Query, MemoryType, TopK) -> MemoryTrace[]` |
| **Reasoning & Planning Core (RPC)** | **The "System 2" Engine.** Neuro-symbolic planner. Runs MCTS/Beam Search over Tool/Action space guided by LLM heuristics & Symbolic Verifier. | **LLM (Llama3-405B / Nemotron-4 / Custom MoE)** + **Z3/SMT Solver** + **PDDL Planner** | `Plan(Goal, Context, WorldModel) -> ExecutionPlan (DAG of Actions)` |
| **Action & Tool Runtime (ATR)** | Sandbox execution environment. Manages tool lifecycle, permissions, rollback. | **Wasmtime / WasmEdge (Wasm Components)**, **Firecracker MicroVMs**, **gRPC Tool Protocol** | `Execute(ActionNode) -> ActionResult`, `StreamLogs(ActionID)` |
| **Learning & Adaptation Service (LAS)** | Offline/Online training loops: RLHF, RLAIF, Context Distillation, Weight Updates (LoRA/QLoRA), Prompt Optimization. | **Ray / SkyPilot**, **DeepSpeed / FSDP**, **Optuna**, **DSPy** | `TriggerTraining(TrainingJobSpec)`, `ExportArtifact(ModelID) -> ArtifactURI` |
| **World Model & Simulator (WMS)** | Differentiable physics/logic simulator + Symbolic Knowledge Graph. Predicts `State_t+1 = f(State_t, Action)`. | **MuJoCo / Brax (Physics)**, **Neuro-Symbolic KG (Neo4j + Embeddings)**, **DreamerV3-style Latent Dynamics** | `Simulate(State, Action) -> PredictedState`, `QueryFact(Entity, Relation) -> Probability` |
| **Safety & Governance Layer (SGL)** | **Hard Real-time Interceptor.** Constitutional AI, Capability Control, Interpretability Probes. | **eBPF (Kernel-level syscall filter)**, **OPA (Open Policy Agent)**, **Circuit Breakers**, **Mechanistic Interpretability Probes (SAEs)** | `Authorize(Action, Context) -> Allow/Deny/Modify`, `AuditLog(Event)` |
| **Orchestrator / Meta-Controller (OMC)** | Global state machine. Manages Cognitive Cycle tick rate, resource allocation, goal arbitration. | **Temporal.io / Cadence (Durable Execution)**, **Custom State Machine** | `Tick(CycleInput) -> CycleOutput`, `RegisterAgent(AgentSpec)` |

### Data Flow: The Cognitive Cycle (100ms – 10s Tick Rate)
```mermaid
graph LR
    SG -->|NormalizedObservation| PGE
    PGE -->|GroundedFactSet| WMB
    WMB -->|ContextBlock| RPC
    LTMS -->|RelevantTraces| RPC
    WMS -->|PredictedState/Constraints| RPC
    RPC -->|ExecutionPlan (DAG)| OMC
    OMC -->|ActionNode| SGL
    SGL -- Allow --> ATR
    ATR -->|ActionResult| SG
    ATR -->|StateDelta| WMS
    ATR -->|ExperienceTuple| LAS
    LAS -.->|Model Updates| RPC
    LAS -.->|Policy Updates| ATR
```

---

## 2. Memory Architecture: **Hierarchical Memory Fabric (HMF)**

Memory is separated by **access latency**, **volatility**, and **structure**.

### 2.1 Working Memory (WM) — *The "Global Workspace"*
*   **Store:** Redis Cluster (Valkey) with **Vector Similarity Search (HNSW)** on `embedding` field + **TTL-based decay** (default 30min, reinforced by attention).
*   **Structure:** `WorkingMemoryBlock { id, timestamp, source_modality, content_embedding, symbolic_pointers: KG_Node_IDs[], salience_score, ttl }`
*   **Capacity:** ~128k–1M tokens equivalent (configurable).
*   **Interface:** `Attend(query_vector, top_k, salience_threshold) -> Block[]`. `Commit(block) -> bool`.

### 2.2 Episodic Memory (EM) — *Autobiographical Timeline*
*   ** Store:** **Neo4j (Graph DB)** + **Object Store (S3/MinIO) for raw sensory blobs**.
*   **Schema:** `(Episode:Event) -[:HAS_CONTEXT]-> (Context:State), (Episode) -[:NEXT]-> (Episode), (Episode) -[:INVOLVES]-> (Entity:SemanticNode)`.
*   **
