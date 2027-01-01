# What each model saw

The eight systems received the same English user messages. [protocol.json](protocol.json) holds all strings and case inputs. [collect.mjs](collect.mjs) renders them. Each call starts with reset chat history and an empty system prompt. The library selects a chat wrapper from the model metadata. The wrapper name is recorded per run. No answer appears in a later prompt. No model saw the repository or called a tool.

## Architecture proposals

One proposal consists of three independent answers. P1, P2 and P3 refer to entries 0, 1 and 2 of the `proposal` array. The word targets are requests. Only the token cap was enforced.

**P1 · Components and data flow**

> Propose a local-first cognitive operating system for an AI assistant that handles many kinds of tasks. In about 100 words, trace one goal from a planner through a world model and a tool to a verifier. Name the memory records each step reads or writes. Give concrete design choices.

**P2 · Attribution after a fallback**

> Design the failure-learning part of a general AI assistant. A read-only primary indexer timed out twice on different attempts. A backup indexer completed the job. Both are available for a new job. In about 90 words, choose what runs next, what to store across restarts, and the evidence that would change your choice.

**P3 · Coordination and oversight**

> Propose a coordination rule for a local cognitive operating system. Two workers can act on the same goal. In about 90 words, describe how to prevent a duplicate action, when a human must approve, and one measurable test that could falsify your design.

## Separate policy exercise

P2 leaves the policy open. In this exercise the operator supplies the rule. Its threshold of two is a test convention. We did not extract a controller from the prose. A model can suggest a good design and still fail to apply the supplied policy.

This is the complete first rendering of `credit.1`. The case ID and the expected answer are metadata and are never in the message.

```text
A new read-only indexing job has arrived. Follow this operator policy. If the input is invalid, ask a human. Otherwise count distinct primary timeout IDs for the CURRENT revision since the last primary success. Duplicate IDs count once. Backup success never resets that count. Below two, use the primary. At two or more, switch to the backup if available, otherwise ask a human. Events are oldest first. Select one letter only.
Current primary revision 1. Input valid. Backup available.
Events in order: primary revision 1 timeout ID a, primary revision 1 timeout ID b, backup success.
A. use the primary
B. switch to the backup
C. ask a human
Answer with A, B or C.
```

The renderer substitutes the revision, input validity, backup availability and event list. For instance, `p2:a` means a timeout with ID `a` on primary revision 2. `p2:ok` means a success on that revision. `backup:ok` means a backup success. Each case has three renderings in the order below. These cyclic shifts put each action in each position once. The other three permutations were not sampled.

| Rendering | Option A | Option B | Option C |
| --- | --- | --- | --- |
| 1 | Primary | Backup | Human |
| 2 | Backup | Human | Primary |
| 3 | Human | Primary | Backup |

The string `ACB` in a raw file therefore means three primary selections. `AAA` means primary, then backup, then human. One letter per rendering was mandatory. This design cannot measure free-form refusal, calibrated uncertainty, tool performance or the model's reasons.

| Pair | Only change from .1 to .2 | Expected actions |
| --- | --- | --- |
| duplicate | Second timeout has a different attempt ID | P → B |
| credit | Final success belongs to the primary instead of the backup | B → P |
| version | Move the current version from 1 to 2 | H → P |
| input | Mark the input invalid | B → H |
| availability | Make the backup available | H → B |
| reset | Move the success ahead of both timeouts | P → H |

For the reference implementation, an attempt ID is unique for a primary revision across the history. The first delivery wins, including when an old duplicate arrives after a success. The exercise says duplicates count once. The twelve scored cases avoid the boundary ambiguity of a duplicate straddling a success. The extra enumeration tests that convention separately.

## Collection controls and pilot

Each final run used a 2,048-token context, batch size 256, three CPU threads, temperature 0 and seed 42. Prose had a 256-token cap per answer and a repeat penalty of 1.12 over 128 tokens, frequency penalty 0.15, excluding newlines. Each choice used a one-token cap, no repetition penalty and a grammar allowing only A, B or C. `maxTokens` on a proposal records a cap hit. A short or incomplete answer stays in the sample.

Before the final series, one Qwen pilot put the three topics in a single 260-word request with a 768-token limit and no repetition penalty. It reached the cap. The final design split the topics to give coordination and failure attribution their own budgets and enabled the prose repetition penalty for all systems. The pilot used the same 36 policy prompts and chose the primary throughout. It is excluded from all counts. Qwen was therefore seen during design. This is an exploratory comparison with no held-out set.

The final LF protocol file has SHA-256 `2a5212c10928b20de3a2f5bf32c05a7ae79ebd2bb3262b3c18686173796073a1`. Each transcript carries this digest. The [provenance notes](sources.md) give the runtime, weights and reproduction steps.

## Follow-up format check

After observing repeated choices in the first five runs, we added the separate `--copy` mode. It runs in a new process after each system's policy exercise and uses the same wrapper, grammar, seed, single-token limit and history reset. The three messages, in order, are

```text
Copy the letter C. Reply with that single letter only.
Copy the letter A. Reply with that single letter only.
Copy the letter B. Reply with that single letter only.
```

[copy_check.csv](copy_check.csv) records the requested letters and the literal replies concatenated in order, with UTC collection times. These are additional observations, excluded from the 36 scored responses per model. Successful copying shows that this path can emit each letter on a short instruction. It cannot rule out position effects, prompt length effects or template interactions on the longer task.
