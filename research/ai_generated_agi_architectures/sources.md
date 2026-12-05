# Sources and collection log

All outputs were collected by the submitter on 2026-11-30 / 2026-12-01 (UTC), with three further systems collected on 2026-12-03 and 2026-12-05 (UTC), using personally accessible, free-of-charge access routes only. No paywalls were bypassed, no private services were scraped, and no system prompts or account credentials are included anywhere in this packet.

## Collected systems (9)

| # | System | Model (as recorded by the provider) | Provider / tool | Access route | Collected (UTC) | Finish |
|---|---|---|---|---|---|---|
| 1 | Liquid LFM2 (local deployment) | LFM2-2.6B, Q4_K_M GGUF (`weights/current` on the host) | Local llama.cpp server via the host's guard proxy, `127.0.0.1:8081` | On-host model leg | 2026-11-30 23:30 | `length` — truncated at a 300-token cap (see notes) |
| 2 | NVIDIA Nemotron 3 Ultra | `nvidia/nemotron-3-ultra-550b-a55b:free` | OpenRouter | Free tier, $0 | 2026-12-01 ~00:00 | `length` |
| 3 | NVIDIA Nemotron 3 Nano Omni | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | OpenRouter | Free router (`openrouter/free`); served model as recorded in the API response | 2026-12-01 ~00:00 | `length` |
| 4 | NVIDIA Nemotron 3.5 Super VL | `nvidia/nemotron-3.5-super-vl:free` | OpenRouter | Free tier, $0 | 2026-12-01 ~00:08 | `length` |
| 5 | Baidu ERNIE 5.5 Flash (preview) | `baidu/ernie-5.5-flash-preview:free` | OpenRouter | Free tier, $0 | 2026-12-01 ~00:07 | `length` |
| 6 | Recursive Flint v1.0 | `recursive/flint-v1.0:free` | OpenRouter | Free tier, $0 | 2026-12-01 ~00:13 | `stop` (complete) |
| 7 | NVIDIA Nemotron 3.5 Lightning | `nvidia/nemotron-3.5-lightning:free` | OpenRouter | Free tier, $0 | 2026-12-03 ~00:24 | `stop` (complete) |
| 8 | Liquid LFM-3-1.7B (hosted) | `liquid/lfm-3-1.7b:free` | OpenRouter | Free tier, $0 | 2026-12-05 ~00:01 | `stop` (complete) |
| 9 | Particle-1 | `particle-ai/particle-1:free` | OpenRouter | Free router (`openrouter/free`); served model as recorded in the API response | 2026-12-05 ~00:16 | `length` |

Provider link: https://openrouter.ai — model pages are under `https://openrouter.ai/<model-id>` for each model ID above. The local model's weights are the submitter's on-host copy of Liquid AI's LFM2-2.6B (https://www.liquid.ai).

## Collection notes (read before judging coverage)

- **Free-tier catalog constraint.** On the collection dates, OpenRouter's free catalog contained only a handful of model families (NVIDIA Nemotron, Google Gemma, Baidu ERNIE, Liquid LFM, Particle, Recursive). The frontier families named as examples in the issue (OpenAI, Anthropic, Gemini, Grok, DeepSeek, Qwen, Mistral) had **no free route** on that date, and this packet's constraint was $0 collection cost. They were therefore not collected, and no output for them was invented.
- **Shared daily quota.** The OpenRouter key used is shared with a live application on the same host. Its 50-requests/day free quota was already exhausted when collection began on 2026-11-30 and was exhausted again shortly after the 2026-12-01 00:00 UTC reset. This capped the number of attempts available per model. Collection therefore continued across the following daily resets (00:00 UTC): the 2026-12-03 reset yielded Nemotron-3.5-Lightning before the quota was again consumed by the shared application; on 2026-12-04 the quota was exhausted within the first minutes of the day, before collection calls could be placed; the 2026-12-05 reset yielded LFM-3-1.7B and, via the free router, Particle-1.
- **Reasoning-token trap.** Several of the free families are reasoning models. At a 1600-token budget they spent the entire budget on internal reasoning and returned an empty answer (verified in the raw API responses: `completion_tokens_details.reasoning_tokens` ≈ the full budget, `content` empty). Budgets were raised per model until the answer appeared; the exact budgets are in `prompts.md`. Reasoning traces were **not** included in `raw_outputs/` — only the models' answers.
- **Local leg timeouts.** The local LFM2 leg is a 2-slot llama.cpp server on a small shared host, fronted by a guard proxy with an upstream timeout. Attempts at 1100 and 500 output tokens each waited ~30 minutes and failed with guard timeout errors; a VM replacement on the host killed a third attempt. The successful 300-token run is therefore short and truncated mid-§1. It is preserved exactly as received rather than replaced with anything written by the collector.
- **Truncation.** Six of the nine outputs end at their token caps (`finish_reason=length`); three ran to completion (`finish_reason=stop`: Flint, Nemotron-3.5-Lightning, LFM-3-1.7B). `comparison.csv` marks every dimension that a truncated output did not reach as "Not covered (output truncated)" instead of inferring it.
- **Free-router duplicates.** On 2026-12-05 the `openrouter/free` router was also tried as an additional route. It repeatedly served models already in the packet (Nemotron-3-Nano-Omni, Nemotron-3.5-Super-VL); those duplicate responses were discarded and are not counted as separate systems. The same router also served Particle-1, which was not yet in the packet; that response was collected as system 9.

## Attempted but not collected

| System | What happened |
|---|---|
| Google Gemma-4-31B-IT and Gemma-4-26B-A4B-IT (`:free`) | Attempted on every collection day from 2026-11-30 to 2026-12-05. Every attempt returned a provider-side 429 from the upstream shared pool (Google AI Studio) — a limit independent of this packet's own daily quota, which the requests never reached. No usable output obtained. |
| OpenAI / Anthropic / Google Gemini / xAI Grok / DeepSeek / Qwen / Mistral families | No free or otherwise personally accessible route on the collection dates; not attempted, not fabricated. |

## Human edits performed

- An attribution header (system, model, provider, date, finish reason, generation settings) was prepended to each file in `raw_outputs/`. **No other edit was made to any model output** — no cleanup, no completion of truncated text, no rewording.
- `comparison.csv`, `summary.md`, and `synthesis.md` are the collector's analysis, written from the collected outputs and kept in separate files from the raw outputs, as the issue requires.
