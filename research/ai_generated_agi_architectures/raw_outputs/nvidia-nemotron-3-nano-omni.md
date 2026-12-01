> **Attribution** — System: NVIDIA Nemotron 3 Nano Omni (via OpenRouter free router) | Model: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | Provider/tool: OpenRouter openrouter/free router (served model as recorded by the API) | Collected: 2026-12-01 (UTC) | Finish reason: length | Generation: temperature 0.7, max_tokens 1600 (shared prompt, see ../prompts.md)
> This file is the model's raw output with only this attribution header added. Body text is unmodified.

## 1. Overall Cognitive Architecture  

| Layer (top‑down) | Core Component | Primary Responsibility | Main Interfaces |
|------------------|----------------|------------------------|-----------------|
| **Cognitive Engine** | **AGI Core (AGIC)** – a stateful service that owns the whole loop. | Coordinates perception → world model → memory → reasoning → planning → action. | Exposes a **Control API** (gRPC) for external orchestrator; internal **Message Bus** (Kafka) for component‑to‑component streams. |
| **Perception** | **Perceptor** (vision, audio, proprioception, language) | Turns raw sensor data into high‑level “observations”. | Publishes **Observation Messages** (JSON/Protobuf) on the bus; consumes **Action Commands** from the Execution Layer. |
| **World Model** | **Latent World Model (LWM)** – hierarchical VAE‑Transformer + physics‑simulation sub‑module. | Maintains a compact, predictive representation of the environment; supports imagination, counter‑factual reasoning. | Reads **Observation Messages**, writes **World‑State Updates** (latent tensors) to Working Memory; provides **Simulated Trajectories** on request to the Planner. |
| **Memory System** | **Memory Fabric** – four sub‑systems (Working, Episodic, Semantic, Procedural). | Stores transient state, long‑term experiences, knowledge, and reusable policies. | Implements a **Memory I/O Service** (REST + gRPC) that the Core queries/updates. |
| **Reasoning & Planning** | **Reasoner** (neuro‑symbolic hybrid) + **Planner** (hierarchical task network + Monte‑Carlo Tree Search). | Performs inference, goal decomposition, plan generation, and plan validation. | Subscribes to **World‑State** and **Memory** updates; pushes **Plan Objects** (Directed Acyclic Graphs) to the Execution Layer. |
| **Action Execution** | **Executor** (Tool‑Router + Sandbox) | Turns high‑level plan nodes into concrete, safe actions (API calls, motor commands, software invocations). | Consumes **Plan Objects**, publishes **Execution Events** (success/failure) and **Side‑Effect Messages**; receives **Tool‑Responses**. |
| **Self‑Improvement** | **Learner** (meta‑RL + self‑supervised curriculum) | Continuously updates the World Model, Reasoner, and Policy parameters; discovers new sub‑skills. | Reads **Execution Trajectories** and **Reward Signals**; writes updated parameters back to the in‑memory checkpoints; publishes **Model‑Update** events. |
| **Safety & Governance** | **Guardian** (runtime monitor + policy engine) | Enforces safety constraints, audits actions, can abort or re‑plan. | Interposes between **Planner** and **Executor**; logs all decisions to an immutable **Audit Ledger**. |
| **Orchestration** | **Agent Scheduler** (if multi‑agent) | Dynamically launches/terminates sub‑agents (specialist Reasoners, Tool‑Agents, Simulators). | Coordinates via the same Message Bus; each sub‑agent registers a **Capability Profile**. |

The **AGIC** runs as a single long‑living process (or a set of tightly‑coupled containers) that maintains a **global working memory**
