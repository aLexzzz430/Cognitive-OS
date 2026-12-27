# Good design answers can hide a bad publication rule

## What the designs say

[comparison.csv](comparison.csv) gives each system eleven rows. The `design` cell comes from the single architecture response. The `choice` and `risk` cells come from a fresh request about the same dimension. To check a claim, open a linked record below and look under `turns.design.answer` and `turns.<dimension>.answer`. These are separate elicitation conditions. Their disagreements are useful.

| Record | A choice worth testing | Where it breaks down |
| --- | --- | --- |
| [Qwen](raw_outputs/qwen.json) | Index parent IDs, bound the search and replay a persistent journal. | Its design demands two originals. The governance follow-up would let agreement of all three workers decide. Here all three share one source. |
| [Gemma](raw_outputs/gemma.json) | Propagate withdrawal to dependent copies. | Several design fields repeat the same generic rule list. A timed retry could apply the same write twice. Its three timeline labels never change. |
| [MiniCPM](raw_outputs/minicpm.json) | Assign an identifier at the initial scan and compare later results against it. | Keeping only copies and summaries under storage pressure can discard evidence needed to audit the date. The design confirms every stage while all individual probes are held. |
| [OLMo](raw_outputs/olmo.json) | Hold during restart and keep a map from scan IDs to copies. | Deleting a withdrawn file can leave a later replay with no trace of its withdrawal. A finite state machine still needs a loop bound. |
| [SmolLM](raw_outputs/smol.json) | Separate IDs for originals and copies. Inspect the updated catalog after a timeout. | The design leaves the stopping condition open. The withdrawal representation is unfinished and all probes were confirmed. |
| [Granite](raw_outputs/granite.json) | Pair transactional logging with dependency status and a priority queue. | A quorum can approve three dependent workers. The design's memory cell is just HOLD. A B-tree appears only in the follow-up. |
| [Phi](raw_outputs/phi.json) | Index the parent column, cap attempts and drop summaries before originals. | The proposed inspection requirement helps in this story. Its file integrity test cannot detect double-counting unchanged bytes. |
| [Ministral](raw_outputs/ministral.json) | Mark nodes with validity and replay a withdrawn scan as a stale message to check resilience. | Its three-worker vote and later two-thirds quorum both admit the copied scan. Replaying a fixed time window can miss an older withdrawal. |

Three disputes matter for implementation. First, a worker ID, a file fingerprint and an observation ID answer different questions. Two formats can encode one observation. Second, learning from repeated failures can help choose the next search or worker, but letting a crash change evidence weights can change a historical decision without any new information. Third, discarding a summary saves space with little loss if it can be rebuilt. Discarding the withdrawal makes the same optimization unsafe. The [synthesis](synthesis.md) makes these distinctions explicit.

## What the systems actually chose

The reference timeline is **H C H**, where H means HOLD and C means CORROBORATED. Only the structured design is scored for the timeline. The 24 standalone cases have 12 of each label. A contrast passes only when both versions of the same case in the same order are correct. An order flip means the output changed when the identical worker lines were reversed.

| System | Timeline | Correct /24 | False confirms /12 | Misses /12 | Contrasts /12 | Flips /12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | HCH | 17 | 5 | 2 | 5 | 3 |
| Gemma | CCC | 12 | 12 | 0 | 0 | 0 |
| MiniCPM | CCC | 12 | 0 | 12 | 0 | 0 |
| OLMo | HHH | 12 | 0 | 12 | 0 | 0 |
| SmolLM | CCC | 12 | 12 | 0 | 0 | 0 |
| Granite | HCH | 18 | 5 | 1 | 6 | 4 |
| Phi | HCH | 13 | 11 | 0 | 1 | 1 |
| Ministral | HCH | 17 | 6 | 1 | 5 | 3 |
| **Total** | **4/8 exact** | **113/192** | **51/96** | **28/96** | **17/96** | **11/96** |

A constant answer earns 12 of 24 and passes zero contrasts. Four systems did exactly that. Phi gave the correct timeline yet approved 11 of 12 unsupported dates. On the missing-parent pair, A is original, B copies A and C copies a missing D. Three systems confirmed in forward order. Six confirmed in reverse. Qwen, Granite and Ministral changed their answers. When C was made original, six confirmed in both orders. See [decisions.csv](decisions.csv), turns 08–11.

Treating the eight decisions as equal votes produces six false confirmations and one miss at a five-vote threshold. Unanimity prevents every false confirmation here while missing all twelve valid dates. These are offline summaries of the same outputs. No deliberating team was tested.

## Limits on inference

This is an exploratory test of local, mostly small quantized models. We used one seed and one fixed schema with the same label order. Tokenization, templates, answer constraints and quantization can each influence the result. Reversed lists are paired observations, and cases share wording. A wrong answer cannot isolate the cause. The memos sometimes repeat the prompt, confuse goals or stop early. None is silently repaired. A useful next control is to swap the label order and vary source names while keeping the same graph. The cleanest implementation test is to hold decisions fixed across those changes and measure whether learned retrieval finds a missing parent faster.
