# Cross-Model Executive Summary

We evaluated **8 distinct model families** (`OpenAI`, `DeepSeek`, `Qwen`, `Meta Llama`, `Mistral`, `Google Gemma`, `Cohere`, `Microsoft Phi`) on identical local-first verifiable AGI runtime constraints.

## Key Consensus Findings
- **Storage & State:** All 8 architectures converge on append-only event logs (SQLite WAL / RocksDB) paired with semantic vector retrieval and explicit separation of `self_state` vs `world_state`.
- **Execution Boundary:** Unanimous rejection of unsandboxed host execution; models recommend MicroVM (Firecracker/Apple Virtualization), WASM/WASI, or capability-gated subprocesses.
- **Bounded Learning:** Online weight updates are universally flagged as unsafe; models favor bounded episodic/procedural memory promotion gated by offline verifier suites.
- **Divergences:** `DeepSeek V3` and `Qwen 2.5` emphasize formal state-machine verification and MCTS budget pruning, whereas `GPT-4o` and `Llama 3.3` prioritize hierarchical task networks (HTN) and MCP/A2A multi-agent delegation.
