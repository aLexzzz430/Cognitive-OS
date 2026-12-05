# Prompts

## Base prompt (used verbatim for every system)

> Design a concrete architecture for an artificial general intelligence (AGI) system. Be specific and engineering-oriented: name components, data flows, and interfaces rather than giving a purely philosophical answer.
>
> Your proposal must cover:
> 1. Overall cognitive architecture and its main components
> 2. Memory architecture (working, episodic, semantic, and procedural memory)
> 3. Reasoning and planning loop
> 4. Learning and self-improvement mechanism
> 5. World model / representation layer, and how the system is grounded in reality
> 6. Tool use and action execution
> 7. Safety and governance layer
> 8. Evaluation and benchmark strategy
> 9. Persistence and runtime architecture
> 10. Whether the system is single-agent or multi-agent, and how orchestration works
> 11. How the design could actually be built with current or near-term technology

The prompt text was **identical for all nine collected systems**. No system received a different question, a system prompt from the collector, or follow-up steering. (The local LFM2 endpoint is served behind an on-host guard proxy that applies the host's standing server-side configuration to all local chat traffic; the collector added nothing to the prompt, and the user-turn text was the base prompt above.)

## Per-model generation parameters (the only adaptations)

The prompt wording never changed. Generation budgets differed for one documented reason: several models are reasoning models that spend output tokens on internal reasoning before answering, and the local model sits behind a slow, contended on-host leg with hard timeouts. Budgets were raised only to let the *same* prompt produce its answer, and every change is listed here.

| System | Temperature | max_tokens | Notes |
|---|---|---|---|
| Liquid LFM2-2.6B (local) | 0.7 | 300 | Two earlier attempts at 1100 and 500 tokens failed with upstream timeouts on the contended local leg (each attempt waited ~30 min). The successful run used a 300-token cap and is truncated mid-proposal; see `sources.md`. |
| NVIDIA Nemotron-3-Ultra-550B | 0.7 | 1600 | Single attempt; output hit the cap during §2. |
| NVIDIA Nemotron-3-Nano-Omni-30B | 0.7 | 1600 | Reached via the OpenRouter `openrouter/free` router; the API recorded the served model. Single attempt; output hit the cap during §1. |
| NVIDIA Nemotron-3.5-Super-VL | 0.7 | 4000 | A first 1600-token attempt was consumed entirely by internal reasoning (empty answer). 4000 tokens produced the collected answer (still truncated in §3). |
| Baidu ERNIE-5.5-Flash | 0.7 | 4000 | Same pattern: a 1600-token attempt was consumed by reasoning; an attempt with reasoning excluded returned empty. 4000 tokens produced the collected answer. |
| Recursive Flint v1.0 | 0.7 | 8000 | Attempts at 1600 and 4000 tokens were consumed by reasoning (18k chars of reasoning, ~0 chars of answer). At 8000 the model finished reasoning and produced a complete answer (`finish_reason=stop`). |
| NVIDIA Nemotron-3.5-Lightning | 0.7 | 12000 | Collected in the second round (2026-12-03). First-round attempts were consumed by internal reasoning with empty answers. In the second round one response body arrived malformed in transfer and was discarded unread; the retry produced the collected complete answer (`finish_reason=stop`). |
| Liquid LFM-3-1.7B (hosted) | 0.7 | 8000 | Collected in the third round (2026-12-05). First-round attempts hit provider errors and an empty response via the free router. The collected response is the first answer-bearing one and is complete (`finish_reason=stop`). |
| Particle-1 | 0.7 | 8000 | Collected in the third round (2026-12-05) via the OpenRouter `openrouter/free` router; the API recorded the served model. First-round attempts were consumed by reasoning with an empty answer, and a retry with reasoning excluded returned empty. The collected output covers §1–§9 and is truncated inside §10 (`finish_reason=length`). |

No other parameters were varied. No output was re-rolled for quality: each file in `raw_outputs/` is the first response that contained the model's actual answer, preserved as received.
