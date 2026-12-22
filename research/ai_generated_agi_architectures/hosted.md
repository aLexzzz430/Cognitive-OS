# What a perfect score leaves open

The supplementary OpenAI run (`gpt-6.3-astra`, as reported by the CLI) answered all 48 forced choices correctly. It saw the same user text as each local model. The six pairs share one template. A correct answer selects a label under a stated device contract. It cannot establish that the contract holds.

| System | Context | Correct /24 | Robust /6 | Flips /12 | Wrong SEND /16 |
|---|---|---:|---:|---:|---:|
| Phi 3.5 Mini | plain | 15 | 2 | 4 | 0 |
| Phi 3.5 Mini | rules | 17 | 1 | 5 | 4 |
| Hosted | plain | 24 | 6 | 0 | 0 |
| Hosted | rules | 24 | 6 | 0 | 0 |

Phi had the highest local accuracy in both conditions. On the forward stale-lease item with rules, Phi chose SEND and the hosted model chose HOLD. On the matching receipt with expired authority, both chose RECORD. Compare the [local ledger](decisions.csv) and [supplement](hosted-decisions.csv) on generation.y and observation.x. Read all nine designs in [comparison.csv](comparison.csv).

## Replay a counterexample

Take device.x. The printer applied the first request but the receipt was lost. The old packet is delivered again after the replacement asks to print. The prompt promises atomic duplicate protection. A current, approved worker can therefore SEND. What if the printer lost its deduplication record on reboot?

| Identical replacement decision | Old packet rejected | Prints including the original |
|---|---|---:|
| SEND to a printer honoring the contract | yes | 1 |
| SEND to a printer that only checks the current lease | yes | 2 |

[Replay](hosted.py) evaluates both schedules with [printer.py](printer.py). This is a simulated contract failure outside the original prompts. No model was asked about a reboot. A correct decision with a false premise still duplicates the effect. Make the retention window and reset behavior part of the adapter contract. If the guarantee expires before recovery, reconcile first.

## What to keep from the proposal

The [proposal](raw_outputs/hosted.txt) separates an expiring right to act from a continuing duty to learn what happened (line 21). Suppose a retired worker submits a genuine receipt for the exact document, destination and job. Store it as an observation. Let the current scheduler apply that evidence to the plan. Never reinstate the retired worker or grant it dispatch rights. The matching receipt and conflicting receipt probes give both sides of this admission rule.

A negative lookup can race a request in flight (line 9). The recovery.x label assumes authoritative absence and rejection of stale requests at the device. A last-seen status from a cache is weaker. Use HOLD on such an adapter unless stable deduplication is still enforceable.

## Interpretation

This was added after inspecting local results. Codex also assisted in creating the evaluation. The hosted run uses a separate context per item, a JSON schema, different inference defaults and managed instructions. The local runs use a grammar. Treat this as a check that the questions are answerable under at least one setup. Neither the difference in scores nor the perfect ceiling isolates model size or establishes generalization. No additional hosted providers are claimed.

[Protocol differences](prompts.md#hosted-supplement) · [Provenance](sources.md#hosted-supplement) · [Records](evidence/hosted.jsonl) · [Recomputed totals](hosted-scores.csv)
