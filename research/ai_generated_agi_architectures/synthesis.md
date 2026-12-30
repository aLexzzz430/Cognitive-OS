# Engineering Synthesis: Verifiable Local-First Cognitive OS Architecture

This document translates the cross-model findings from all 8 LLM proposals into concrete, implementation-ready engineering decisions mapped directly onto `Cognitive OS` modules (`core/`, `modules/local_mirror/`, `modules/control_plane/`, `tools/managed_vm/`, `planner/`, `self_model/`, and `experiments/open_task_benchmark/`).

## 1. Dual-Ledger Memory & Self/World State Contract (`core/`, `modules/memory/`, `self_model/`)
- **Immutable Event & Receipt Ledger (SQLite WAL):** Persist every tick, hypothesis transition, tool invocation, and verifier outcome as an append-only row linked via `prev_sha256 -> entry_sha256`. This guarantees tamper-evident auditability across `ROUTINE_RUN`, `DEEP_THINK`, and `DEGRADED_RECOVERY` modes.
- **Strict State Partitioning:**
  - `world_state`: Content-addressed file hashes, VM health snapshots, and verified external artifacts.
  - `self_state`: Active capability leases, model route reliability metrics, failure-learning counters, and homeostasis pressure signals (`docs/agi-north-star.md`).
- **Bounded Dream/Idle Consolidation (`DREAM` mode):** Promote recurring successful action sequences into `skill_candidates` only after offline replay against historical failure cases confirms zero regression.

## 2. Budget-Bounded Planning & Verifier-Gated Execution (`planner/`, `decision/`)
- **Tick-Level Resource Envelopes:** Every autonomous or user-directed run enforces hard ceilings on `max_ticks`, `token_budget`, `wall_clock_ms`, and `max_side_effects`.
- **Two-Phase Patch & Action Gate:**
  1. Planner emits a typed action/patch proposal (`propose_patch`) inside the empty-first mirror (`modules/local_mirror/`).
  2. Deterministic verifier checks syntax, target bindings, protected-path rules, and unit tests before `mirror apply` commits changes to the host tree with an automatic rollback checkpoint.

## 3. Zero-Trust Capability Governance & Managed VM Boundary (`modules/control_plane/`, `tools/managed_vm/`)
- **Six-Layer Capability Model:** Enforce explicit per-run grants across `read`, `propose_patch`, `execute`, `network`, `credential`, and `sync_back`.
- **Default Managed VM Isolation:** Route all `agent-exec` and `local-machine` commands over `vsock` into the Con OS guest agent (`~/.conos/vm`), keeping `WAITING_APPROVAL` inbox items (`conos approvals`) as the mandatory gate before elevating capabilities or touching host credentials.
- **Leased Credential Injection:** Never inherit host environment variables; inject secrets strictly via short-lived `lease_id` bindings and scrub stdout/stderr/audit payloads prior to SQLite persistence.

## 4. Lease-Based Crash Recovery & Soak Resilience
- **Idempotent Step Execution:** Tag every side-effecting tool call with a deterministic `step_id` / `X-Request-ID`. On runner crash or VM boundary loss, the supervisor transitions the run to `DEGRADED_RECOVERY`, invokes `recover-instance`, and replays from the last committed WAL checkpoint without re-executing already-committed side effects.

## 5. Offline Evaluation & Regression Gating (`experiments/open_task_benchmark/`)
- **Multi-Dimensional Release Gate:** Evaluate runtime and model-routing changes using leak-free task packages across five metrics: `verified_success`, `minimal_patch_score`, `test_modification_violations == 0`, `audit_traceability == 100%`, and `amplification_efficiency`.
