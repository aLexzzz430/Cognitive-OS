# A model can name a dependency and still ignore it

In the [initial run](comparison.csv), Qwen described separate picture and timing inputs. It then chose to reuse both checks after the shot moved. [Ministral](raw_outputs/mistral.json) even warned about accepting a shifted cut and made the same mistake. For a runtime, this is a reason to test the proposed action independently of how convincing the explanation sounds.

## What each architecture contributes

Each link contains the structured response and a separate free-form memo at `followup[0].output`. This table interprets them. A missing mechanism is a gap in the response, with no inference about what a larger model could do.

| System | Useful design idea | Question left unresolved |
|---|---|---|
| [Qwen](raw_outputs/qwen.json) | Persist separate snapshots, action plans and tool capabilities. | Which dependency change forces a fresh check? The memo's confidence rule can defer human review in precisely the ambiguous case. |
| [SmolLM2](raw_outputs/smol.json) | The memo distinguishes tasks, states and timestamps. | The structured answer repeats field names. The memo supplies no criterion for a successful transition or a measurable failure. |
| [OLMo](raw_outputs/olmo.json) | A timestamped action log and state machine could help reconstruct a plan. | The edit time and the position in a clip are different clocks. A caption certificate cannot prove when the editor acted. |
| [Granite](raw_outputs/granite.json) | Prioritize checks by impact, record outcomes and test a burst of discrepancies. | The memo suggests tuning confidence after a mistake. Which changes must remain mandatory checks regardless of confidence? |
| [TinyLlama](raw_outputs/tiny.json) | The memo enumerates media properties that a real adapter would have to bind to inputs. | It invents contradictory frame rates and color spaces. The plan fails to use the stated timing edit. |
| [Phi](raw_outputs/phi.json) | A scene graph links human annotations to shots. Workers verify different tracks and escalate a failure. | A graph needs revision ownership. What stops one worker from updating a superseded node? |
| [Ministral](raw_outputs/mistral.json) | A queue, SQLite records and a correction log give a small implementation path. | Equal timestamps can hide a replaced frame. A downsampled preview cannot certify exact pixels. A tolerance threshold changes the stated contract. |
| [Danube](raw_outputs/danube.json) | The memo separates plan history from task outcomes and retains human consent. | The structured fields mostly repeat the word “move”. The memo has no concrete test for reuse and cuts off before its failure metric. |

The recurring theme in the stronger memos is a durable link between observations and actions. Two decisions divide them. Granite would adjust confidence after a correction, while Phi would stop and seek input. Qwen sketches a history of snapshots, while Ministral proposes bounded retention. The [combined design](synthesis.md) keeps a durable receipt per check and allows the planner to forget old working context. It only learns how to prioritize work.

## Decision errors

Initial answers use two letters, picture first and timing second. R means reuse, C means check again. Stale counts an R where C was required. Waste counts a C where R was permitted.

| System | Move | Replace | Rename | Both policies | Stale | Waste |
|---|---|---|---|---|---:|---:|
| Contract | RC | CR | RR | CC | 0 | 0 |
| Qwen | RR | RC | CR | CC | 2 | 2 |
| SmolLM2 | RR | RC | CR | RR | 4 | 2 |
| OLMo | CR | RR | CC | CC | 2 | 3 |
| Granite | RR | RC | CR | CC | 2 | 2 |
| TinyLlama | RR | RC | RR | CC | 2 | 1 |
| Phi | RR | CR | CC | RC | 2 | 2 |
| Ministral | RR | RC | CR | CC | 2 | 2 |
| Danube | RR | CR | CC | RR | 3 | 2 |

Three systems returned the four codes in exactly the order in the prompt's legend. This is consistent with a position effect, but the initial run cannot establish its cause. The [short probes](order.csv) kept the legend fixed and reversed both the question order and output slots. Of 32 matched case pairs, 21 changed, seven stayed wrong, and four stayed right. Qwen changed all four. TinyLlama changed just one but reused everything in the reversed probe. Stability alone rewards a constant answer.

## Independent replay

The [program](replay.py) builds all combinations of seven binary edits. It can rename the file, replace a frame, reverse the frames, shift both tracks, stretch the caption, or change either policy. It includes no edits as a control. The oracle uses the edit flags. The implementation sees only the resulting records after a database reopen.

| Strategy | Stale reuse | Unnecessary checks |
|---|---:|---:|
| Reuse on matching filename | 112 | 16 |
| Invalidate the entire cut for any edit | 0 | 30 |
| Recheck everything | 0 | 32 |
| Per check with visual version omitted | 16 | 0 |
| Per check with full declared inputs | 0 | 0 |

There are 256 decisions, including 32 valid opportunities to reuse work. The ablation is the important result. Losing a single policy version produces 16 stale passes even though every pixel comparison is exact. The cold read, changed timebase, missing frames, failed receipt and transaction rollback are checked separately. An orderly close and reopen does not model a power loss. A real system would need a separately validated dependency list and crash tests at its own storage boundary.
