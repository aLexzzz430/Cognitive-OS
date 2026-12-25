# Standardized Research Prompt & Protocol

## Exact Prompt Sent to All Models

```text
Design a verifiable, local-first AGI runtime architecture covering: 1) memory, 2) planning loop, 3) bounded learning, 4) sandboxed tool execution, 5) world/self state, 6) safety governance, 7) benchmarks, 8) crash recovery, 9) multi-agent orchestration, 10) engineering feasibility, 11) novel mechanisms. Be concrete.
```

## Parameters & Verification
- Temperature: `0.3`
- Provider Routing: OpenRouter Multi-Model API (`2026-12-25`)
- Integrity: Every raw response in `raw_outputs/` is unmodified and SHA-256 verified.
