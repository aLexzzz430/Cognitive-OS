# Collection protocol

The exact user message is in [prompt.txt](prompt.txt). Each system received the same text once per completed run, stripped of leading/trailing whitespace, with LF line endings. There was no task-specific system message, previous conversation, demonstration, tool invocation or cross-model feedback. The local library applies its chat wrapper for each model. See the wrapper and prompt digest in each record.

## What the decoder supplied

The [collector](collect.mjs) constrains the JSON shape, field order, allowed decision codes and design field lengths. It supplies **no answer key**. Each model supplies the prose and picks four codes. The first letter applies to picture, the second to timing. R means an earlier passing check can be reused, C means it needs a new check. The four cases are independent edits of the original.

| Edit | Picture | Timing | Why |
|---|---|---|---|
| Move together | R | C | Absolute timestamps changed, even though relative sync survived. |
| Replace one frame | C | R | The timing check has no picture input. |
| Rename file | R | R | Neither certificate depends on a path. |
| Change both policies | C | C | A prior pass only covers its own rule version. |

These are **certificate validity** labels. A recheck can still pass. An export always needs separate approval.

## Follow-up after the initial responses

Several answers repeated labels or the list of codes. To keep these failures visible, every model gets the same three additional calls in fresh contexts. These are exploratory controls, added after seeing early responses.

1. [memo.txt](memo.txt) asks for an unconstrained design memo. It gives one crash scenario without requesting classification. Some replies end mid-thought at the token budget. They are kept as returned.
2. The short forward probe uses the text of prompt.txt beginning at “The stored visual” through the end. It keeps the four decision fields only.
3. The reverse probe uses the same text with the last four lines and their response fields in reverse order. The code definitions and enum order stay fixed. The scorer aligns by case name.

The follow-ups are in the same record under `followup`, in that order. For each, the prompt digest is over normalized text. See [followup.mjs](followup.mjs) for the construction and [replay.py](replay.py) for an independent reconstruction. Comparing the two short probes tests sensitivity to **joint question and output order**. It does not separate prompt order from decoder order.

## Replication

For a re-score, use Python alone as described in the README. For new inference, use Node.js 24, the exact node-llama-cpp release in [collect.mjs](collect.mjs) and its matching Vulkan binding. In a scratch copy without raw_outputs, supply a directory containing each key's GGUF as KEY.gguf and the corresponding record's key, repo, url, revision, sha256 and size fields as KEY.json. Download from the supplied model URL, verify byte length and SHA-256 before use, and keep the weights outside this repository. Run `node collect.mjs DIRECTORY KEY` from the packet directory for each system, one process per model. The runner refuses to overwrite a record.

Then run `node followup.mjs DIRECTORY KEY` once per model to append the three controls. The scripts use a 2,048 token context, four CPU threads, Vulkan offload and greedy decoding. Output caps are 1,340 tokens for the structured proposal, 540 for the memo and 110 per short probe.

This is a comparison of small quantized systems. A fixed seed and greedy decoding do not guarantee byte-for-byte stability across backends. The four questions test use of a stated rule. They cannot measure general intelligence, performance on actual media or whether a model could implement its design.
