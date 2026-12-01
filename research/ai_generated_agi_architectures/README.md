# AI-Generated AGI Architecture Proposals — Research Packet

Collected for Cognitive-OS issue #5. Six AI systems were given one identical, engineering-oriented prompt asking for a concrete AGI architecture; this packet preserves their raw answers, compares them across the issue's dimensions, and synthesizes a combined reference architecture.

## Headline findings

- **Convergence is real:** all six systems independently propose a modular hybrid (never a single monolithic model), a four-part memory (working / episodic / semantic / procedural) behind one access layer, search-based planning with a critic, sandboxed tool execution behind a gateway, and a safety component interposed between planning and execution with veto power.
- **The live disagreement is about learning:** ERNIE's *cog* forbids online self-modification outright and makes its governor deterministic code; Flint's *Prism AGI* and Nano-Omni's *AGIC* allow online RL/meta-learning wrapped in validation and rollback. The packet's synthesis sides with offline-first learning and says why.
- **Most original single mechanisms:** ERNIE's no-bypass effector path and explicit deliberation budget (30 s / 40k tokens / $0.50); Super-VL's re-grounding queue for low-confidence semantic beliefs; Flint's named replanning triggers.
- **A collection artifact worth knowing:** four of the six systems are reasoning models that returned *empty answers* at standard token budgets because they spent everything on internal reasoning. Budgets had to be raised per model (documented in `prompts.md`) — only Flint's answer ran to completion.

## An honest note on scope (6 of 8+ systems)

The issue asks for at least 8 systems "where possible." This packet contains **6**, and the shortfall is a constraint of the collection route, not of effort:

- Collection was restricted to free / personally accessible routes at $0 cost. On 2026-11-30 → 2026-12-01, OpenRouter's free catalog held only six families; the issue's example families (OpenAI, Anthropic, Gemini, Grok, DeepSeek, Qwen, Mistral) had no free route.
- Of those six families, four were collected (NVIDIA ×3 models, Baidu, Recursive, plus the local Liquid deployment). **Google Gemma** and **Particle** were attempted repeatedly and defeated by provider-side rate limits and a shared daily free quota (50 requests/day, shared with a live application on the same host) that was exhausted on both collection days. Every attempt is logged in `sources.md`.
- Nothing was padded: no output in this packet was written, completed, or embellished by the collector. Truncated outputs are labeled truncated, with the reason, in `comparison.csv` and `sources.md`.

## Contents

| File | What it is |
|---|---|
| `raw_outputs/` | The six model outputs, verbatim except for a prepended attribution header (disclosed in `sources.md`) |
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

Method in one line: one fixed prompt (see `prompts.md`), temperature 0.7 for all systems, token budgets adjusted only where reasoning models or the local leg required it, first answer-bearing response preserved as received.
