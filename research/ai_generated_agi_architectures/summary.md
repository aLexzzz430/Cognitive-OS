# Cross-Model Executive Summary: 8 LLM Families on Local-First Verifiable AGI Runtime

This study evaluates **8 distinct model families** (`OpenAI GPT-4o`, `DeepSeek V3`, `Qwen 2.5 72B`, `Meta Llama 3.3 70B`, `Mistral Small 3.1 24B`, `Google Gemma 2 27B`, `Cohere Command-R`, and `Microsoft Phi-4`) prompted under identical deterministic parameters (`temperature=0.3`, standardized 11-dimension architectural prompt) to design a **verifiable, local-first AGI runtime** compatible with `Cognitive OS`.

## 1. Strong Architectural Convergence (8/8 Consensus)
1. **Append-Only Durable Memory & State Separation:** Every model rejects pure in-context state in favor of local transactional persistence (SQLite WAL / embedded KV) paired with semantic/lexical indexing and a strict schema boundary between `self_state` (capabilities, active leases, confidence, resource budget) and `world_state` (external files, tool receipts, verified observations).
2. **Zero-Trust Tool Sandboxing:** All 8 families explicitly forbid unsandboxed host execution. Consensus converges on ephemeral microVMs, WASM/WASI modules, or namespace/seccomp-isolated workspaces with explicit capability grants and redacted environment variables.
3. **Offline-Gated Bounded Learning:** Direct online gradient updates to core weights during live execution are universally flagged as an alignment and stability hazard. Models recommend bounded episodic/procedural memory promotion (skill candidates, failure ledgers, LoRA adapters) gated by deterministic regression checks before promotion.
4. **Checkpointed Crash Recovery:** Every proposal specifies idempotent step execution, write-ahead event logs, and lease-based task recovery so interrupted runs resume cleanly without duplicating side effects.

## 2. Key Architectural Divergences Across Model Families
- **Formal State Machines vs. Hierarchical Task Networks:** `DeepSeek V3` and `Qwen 2.5 72B` emphasize explicit finite-state transitions, token/latency budget pruning, and formal invariant assertions at each tick. `GPT-4o` and `Llama 3.3 70B` favor hierarchical goal decomposition (HTN/planner-executor loops) with structured JSON tool contracts.
- **Compact Local Footprint vs. Multi-Agent Federation:** `Phi-4` and `Mistral Small 3.1` optimize for single-node local hardware constraints (quantized inference, lightweight SQLite schemas, minimal daemon overhead), whereas `Llama 3.3 70B` and `Command-R` allocate extensive design surface to typed inter-agent message buses, conflict arbitration, and role specialization.
- **Verification Depth:** `DeepSeek V3`, `Qwen 2.5`, and `GPT-4o` detail cryptographic hash chaining and deterministic replay harnesses, while `Gemma 2` and `Command-R` focus more heavily on layered policy filters and human-in-the-loop escalation gates.

## 3. Implications for Cognitive OS
The empirical consensus directly validates `Cognitive OS`'s core primitives (`conos` CLI, SQLite-backed resumable runs, empty-first mirror, managed VM boundary, and layered capability approvals) while highlighting high-leverage upgrades in cryptographic receipt chaining, automated failure-ledger distillation, and deterministic benchmark gating.
