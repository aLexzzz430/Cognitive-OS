# AI-Generated AGI Architecture Proposals — Research Packet

Collected for Cognitive-OS issue #5. Nine AI systems were given one identical, engineering-oriented prompt asking for a concrete AGI architecture; this packet preserves their raw answers, compares them across the issue's dimensions, and synthesizes a combined reference architecture.

## Headline findings

- **Convergence is real:** all nine systems independently propose a modular hybrid (never a single monolithic model), a four-part memory (working / episodic / semantic / procedural) behind one access layer, search-based planning with a critic or evaluator, sandboxed tool execution behind a gateway, and a safety component interposed between planning and execution with veto power.
- **The live disagreement is about learning:** ERNIE's *cog* forbids online self-modification outright and makes its governor deterministic code; Flint's *Prism AGI*, Nano-Omni's *AGIC*, Lightning's *ICAGI*, LFM-3's orchestrator design, and Particle's *CORTEX-1* allow online or gated self-improvement wrapped in validation and rollback — Lightning adds a quantitative stability gate any self-modification must pass, and Particle routes every candidate change through a test/eval/red-team/canary pipeline. The packet's synthesis sides with offline-first learning and says why.
- **Most original single mechanisms:** ERNIE's no-bypass effector path and explicit deliberation budget (30 s / 40k tokens / $0.50); Super-VL's re-grounding queue for low-confidence semantic beliefs; Flint's named replanning triggers; Lightning's frozen-capability stability test (similarity > 0.95) and hardware kill switch.
- **A collection artifact worth knowing:** several systems are reasoning models that returned *empty answers* at standard token budgets because they spent everything on internal reasoning. Budgets had to be raised per model (documented in `prompts.md`). Six of the nine outputs were truncated at their caps; three ran to completion (Flint, Lightning, LFM-3).

## Scope: the 8-system requirement is met

The issue asks for at least 8 systems "where possible." This packet contains **9**:

- The first six were collected 2026-11-30 → 2026-12-01. Three further systems — NVIDIA Nemotron-3.5-Lightning (2026-12-03), Liquid LFM-3-1.7B hosted (2026-12-05), and Particle-1 (2026-12-05, served by the free router) — were collected in later rounds under identical rules (same prompt, temperature 0.7, $0 free routes only), as the shared daily free quota (50 requests/day, shared with a live application on the same host) allowed. The full history, including the 2026-12-04 reset whose quota was exhausted before collection could begin, is logged in `sources.md`.
- **Google Gemma** (both free variants) was attempted on every collection day and defeated throughout by provider-side rate limits on its upstream shared pool. The issue's example frontier families (OpenAI, Anthropic, Gemini, Grok, DeepSeek, Qwen, Mistral) had no free route on any collection date. Every attempt is logged in `sources.md`.
- Nothing was padded: no output in this packet was written, completed, or embellished by the collector. Truncated outputs are labeled truncated, with the reason, in `comparison.csv` and `sources.md`.

## Contents

| File | What it is |
|---|---|
| `raw_outputs/` | The nine model outputs, verbatim except for a prepended attribution header (disclosed in `sources.md`) |
| `prompts.md` | The exact shared prompt, and every per-model generation-parameter adaptation with its reason |
| `comparison.csv` | Structured comparison across the issue's 11 dimensions + feasibility, originality, and per-system coverage notes |
| `summary.md` | Synthesis of common patterns, genuine disagreements, and notable ideas |
| `synthesis.md` | A combined reference architecture built from the strongest mechanisms, concrete enough to plan against |
| `sources.md` | Model names, providers, access routes, collection dates, the full attempt log (including failures), and the list of human edits |

## Systems collected

1. **Liquid LFM2-2.6B** — local deployment (llama.cpp) — *CogniNet* (partial, truncated)
2. **NVIDIA Nemotron-3-Ultra-550B** — OpenRouter free — *Project Cortex* (partial)
3. **NVIDIA Nemotron-3-Nano-Omni-30B** — OpenRouter free router — *AGIC* (partial)
4. **NVIDIA Nemotron-3.5-Super-VL** — OpenRouter free — *CogniCore* (partial)
5. **Baidu ERNIE-5.5-Flash** — OpenRouter free — *cog* (partial)
6. **Recursive Flint v1.0** — OpenRouter free — *Prism AGI* (complete)
7. **NVIDIA Nemotron-3.5-Lightning** — OpenRouter free — *ICAGI* (complete)
8. **Liquid LFM-3-1.7B** — OpenRouter free (hosted) — single-process Orchestrator design (complete)
9. **Particle-1** — OpenRouter free router — *CORTEX-1* (partial, truncated in §10)

Method in one line: one fixed prompt (see `prompts.md`), temperature 0.7 for all systems, token budgets adjusted only where reasoning models or the local leg required it, first answer-bearing response preserved as received.
