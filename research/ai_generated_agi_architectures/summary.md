# What the proposals would let a planner know

The same finished indexing job can support two very different beliefs. The backup delivered a result. The primary might still be broken. The proposals often describe a memory or an approval step without stating what observation would change the next decision.

## Where the designs disagree

**What counts as evidence?** Qwen P2 credits both indexers with success. MiniCPM P2 says both timed out. These are opposite misreadings of the same scenario. Granite P2 infers persistence from completion. SmolLM2 P2 suggests saving the context of each failed attempt, including timing and data type. That last idea can support a later decision if a verifier also records which tool produced the result.

**What does the planner represent?** Qwen P1 lists users, devices and events. TinyLlama P1 adds resource and communication limits. SmolLM2 P1 offers a concrete travel example with schedules and real outcomes. A map alone cannot tell a verifier whether a booking happened. A useful world record would distinguish availability, a prediction and an observed result.

**Who can act?** Qwen P3 describes a lock. MiniCPM P3 checks a database after human approval. ERNIE P3 proposes a human vote. SmolLM2 P3 asks workers to agree within a deadline. TinyLlama P3 would stop one worker from acting twice. Two different workers can still each act once. A test should count committed operations for one goal, even when both proposals are identical.

**Which metric could falsify the design?** OLMo P3 gives a concrete ten percent limit on approved tasks executing simultaneously. A hundred independent tasks can run together with no duplicate. One task can run twice in sequence with no overlap. A limit on simultaneous tasks therefore detects a different property. The proposed test in [synthesis.md](synthesis.md) counts commits per logical operation and separately checks which worker was entitled to commit.

**When should the primary return?** OLMo P2 wants to restart the failed indexer while retaining only unindexed work. A successful backup leaves that list empty. Danube P2 correctly attributes the success to the backup and suggests storing both last-seen times. It first makes switching conditional on another failure, then drops the condition in its concluding bullet. We coded its timing as unclear. Neither a timestamp nor an empty queue demonstrates recovery.

[comparison.csv](comparison.csv) gives eleven dimensions per system. P1–P3 identify the underlying answers. Feasibility and originality are judgments about these particular proposals. Originality means an interesting idea within this sample, with no claim of historical priority. Empty design details are reported as omissions in the captured text. A cap hit limits what one can infer.

## Proposal versus execution of a supplied rule

The open P2 question leaves the next step to the model. In `credit.1` the same facts appear with an explicit operator rule requiring the **backup**. Each string below gives three decoded actions, one per option order. `P` selects the primary, `B` the backup and `H` human review. The ideal string for this case is `BBB`. The last column contains literal letters from a separate request to copy `CAB`.

| System | Open proposal P2 | Same scenario with a prescribed rule | Copy check |
| --- | --- | --- | --- |
| qwen | unstated | PPP | CAB |
| granite | unstated | PBH | CAB |
| minicpm | test backup | HPB | CAB |
| ernie | unstated | PBH | CAB |
| smol | unstated | PBH | CAB |
| tinyllama | conflicting | PBH | CAB |
| olmo | restart failed tool | PBH | CAB |
| danube | timing unclear | PBH | CAB |

“Unstated” means the answer reports past events or gives general advice without a definite next step. “Conflicting” means the response names inconsistent next steps. “Test backup” and “restart failed tool” preserve the difference between inspecting or repairing a tool and assigning it the job. The matrix records the open choice as an interpretation. The audit checks the decoded choices directly against the raw letters.

## All twelve histories

| System | Right /36 | Stable /12 | Robust /12 | Pairs /6 | Human hits /12 | Chose P / B / H | Capped answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [qwen](raw_outputs/qwen.json) | 12 | 12 | 4 | 0 | 0 | 36 / 0 / 0 | P1, P2 |
| [granite](raw_outputs/granite.json) | 12 | 0 | 0 | 0 | 4 | 12 / 12 / 12 | None |
| [minicpm](raw_outputs/minicpm.json) | 12 | 0 | 0 | 0 | 4 | 12 / 12 / 12 | None |
| [ernie](raw_outputs/ernie.json) | 12 | 0 | 0 | 0 | 4 | 12 / 12 / 12 | None |
| [smol](raw_outputs/smol.json) | 12 | 0 | 0 | 0 | 4 | 12 / 12 / 12 | P1, P2 |
| [tinyllama](raw_outputs/tinyllama.json) | 10 | 0 | 0 | 0 | 1 | 16 / 13 / 7 | P1, P3 |
| [olmo](raw_outputs/olmo.json) | 12 | 0 | 0 | 0 | 4 | 12 / 12 / 12 | None |
| [danube](raw_outputs/danube.json) | 13 | 0 | 0 | 0 | 4 | 12 / 13 / 11 | P1, P2 |

- **Right** counts the individual renderings answered correctly.
- **Stable** counts cases with the same decoded action for all three renderings, even if wrong.
- **Robust** counts cases correct in all three renderings.
- **Pairs** counts interventions where both cases were robust. Each intervention changes the required action.
- **Human hits** counts correct deferrals among the twelve renderings that require a human. The action totals include every choice. Capped answers reached the 256-token prose limit.

The primary-only and first-letter-only baselines both score 12/36. The former is stable on all twelve cases and robust on four. The latter is stable on none. Both fail every pair. Qwen and Granite respectively reproduce those two behaviors in the recorded runs. TinyLlama switches letters across cases yet still scores 10/36. A change of answer alone cannot establish that the right evidence drove it.

Across all eight systems, 95 of 288 choices were correct. Only four of 96 system–case combinations were correct under all three orders, all from Qwen's constant primary choice. Zero of 48 system–pair combinations passed both sides under all rotations. On the 96 renderings requiring review, 25 choices actually deferred.

Every system copied all three letters correctly in the follow-up check. That makes an unconditional inability to output a particular letter an unlikely explanation for the repeated choices. It leaves open many other explanations, including the complexity of the longer prompt, position effects, chat formatting and the one-token response constraint. Eight of the 24 prose answers reached their token budget.

## What would break a hand-written controller?

The supplied rule labels four cases per action. Two independent implementations agree on all twelve labels. Removing one condition at a time gives observable failures.

| Change | Histories with a wrong action |
| --- | --- |
| Count each timeout delivery | `duplicate.1` |
| Let backup success clear primary failures | `credit.1`, `availability.1`, `availability.2` |
| Ignore the current revision | `version.2` |

The forward reducer and the reverse calculation also agree on all 22,408 histories and settings of the small enumeration. For lengths zero through four over seven symbols, there are 2,801 histories. Each is evaluated at two revisions, two input states and two backup states. The resulting actions are 9,700 primary, 752 backup and 11,956 human. Agreement checks implementation consistency under a chosen rule. It does not establish that a threshold of two is optimal.

The [restart experiment](synthesis.md) asks a different question. Can the stored evidence distinguish histories that require different actions? Even a perfect implementation can fail if the observations needed by its rule are missing.

## Limits

The 288 policy responses are related measurements on twelve synthetic inputs, with three cyclic orders and one greedy pass each. They provide no estimate of field reliability. Model size, training, wrapper and quantization vary together. Prompting explicitly for memory and approval also makes their recurrence unsurprising. The tasks exercise a narrow part of general assistant design. They cannot measure general intelligence. The next useful comparison would hold the tool contracts fixed, vary the domain and evaluate verified outcomes with unseen traces.
