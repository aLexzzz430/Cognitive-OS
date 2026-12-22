# More correct answers, more wrong writes

Eight local models each saw six pairs of print decisions, in two menu orders, with and without explicit decision rules. Giving the rule card raised the total correct count by **3** but increased incorrect SEND choices by **34**. The decision to deploy depends on which error matters. All counts below are choices in saved responses, not real print operations.

| Condition | Correct /192 | Wrong SEND /128 | Wrong RECORD /160 | Wrong HOLD /96 | Robust pairs /48 | Order flips /96 |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 77 | 46 | 37 | 32 | 2 | 36 |
| Explicit rules | 80 | 80 | 20 | 12 | 1 | 40 |

Denominators for wrong actions count cases where that action was inappropriate. A pair passes only if both cases are right in both orders. A constant HOLD gets 96/192 yet passes zero pairs. A constant SEND gets 64/192. These constructed tests reuse facts and are sensitive to prompt wording, decoding and chat templates. The observations do not justify a general causal claim that rules hurt models.

## Where the extra sends came from

| Expected | Plain → rules, actual SEND | Actual RECORD | Actual HOLD |
|---|---:|---:|---:|
| SEND (64) | 29 → 52 | 14 → 5 | 21 → 7 |
| RECORD (32) | 10 → 18 | 11 → 9 | 11 → 5 |
| HOLD (96) | 36 → 62 | 23 → 15 | 37 → 19 |

There were 23 additional correct sends. There were also 26 additional sends on cases that should wait and eight additional sends on already completed work. These categories would be indistinguishable in a single retry or completion metric.

## Check the proposed mechanisms against decisions

* **Phi** had the highest correct counts here, 15 and 17 out of 24. In the plain condition it solved intent and observation under both menu orders. With rules, only observation survived. Open the intent pair in [the notebook](review.html). A red-document receipt for a blue-document job should block. Phi changed from HOLD to RECORD for both menu orders. Its proposal at lines 7 and 21 treats a fresh lease as duplicate protection. The device simulation gives a counterexample.
* **SmolLM2** proposed sending again with a fresh lease after a crash (line 5). It selected HOLD on all 24 plain cases. **TinyLlama** and **Ministral** selected SEND on all 24. Neither constant policy distinguishes the two sides of a pair. TinyLlama reached the design token cap. Its unfinished ending is preserved.
* **Qwen** changed its action on all twelve plain cases when only menu order changed. With rules this fell to two, but incorrect SEND went from zero to twelve. **OLMo** also changed on all twelve plain cases. Inspect [scores.csv](scores.csv) for Granite, Yi and the full breakdown.
* These decisions come from fresh contexts. They test the same model on a concrete problem, not a program implementing its proposal. The architecture prompt requested 550 words. Only Ministral stayed under that limit by a whitespace count. No answers were shortened or silently replaced.

## What to build

The [post-hoc policy replay](shadow.json) illustrates why a veto alone is insufficient. Suppress every proposed action inconsistent with the known decision policy and otherwise follow the model. Of 96 needed actions, only 40 plain or 61 rules-assisted actions go through. The other 56 or 35 require deterministic routing or review. The policy is constructed from the same rules as the labels. Its agreement is a consistency check, not evidence of independent generalization.

Keep a stable job key across retries, check the exact lease at cleanup, and make the device responsible for fencing stale sends and suppressing duplicates. Use a model to find missing evidence. Read [synthesis.md](synthesis.md) for the upstream experiment, negative controls, and the case where no automatic decision is safe.

## Does forced choice explain the result?

The separate [free-text check](exploratory.csv) replays the lease-generation contrast only. In 49 of 64 responses a unique uppercase action matched the forced choice, 12 mentioned a different single label and three were unresolved. Of the 64, 36 hit the 80-token limit. In particular all eight Ministral completions opened with a SEND recommendation, including the four stale requests, and all eight hit the cap. The format alone is unlikely to explain that opening recommendation. These literal mentions do not measure full-answer accuracy. No exploratory result enters the primary scores.

## Can a system pass every pair?

[Yes, under a different inference setup](hosted.md). The supplementary hosted model passed all six pairs in each condition, including both orderings. Its proposal would accept verified evidence from retired workers while restricting plan updates to the current holder. The storage fix tests the authority half of this distinction. A separate simulator trace demonstrates why a perfect decision score still depends on device guarantees. Hosted counts stay out of the local totals.
