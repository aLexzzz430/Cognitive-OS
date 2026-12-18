# Findings

## How the proposals differ

**What survives a crash?** Granite restores a plan stack, Phi saves state periodically, and Qwen and Ministral even choose different checkpoint intervals (5 and 10 minutes). OLMo suggests keeping the sequence of actions that produced a state. That trace matters when a remote change commits between checkpoints. No interval, however short, can prevent the reply from disappearing after a successful write.

**What counts as evidence?** Granite models uncertainty with a probability distribution. Qwen prioritizes timestamped observations and acknowledges a risk of causal mistakes. AFM and Yi suggest consensus. A stale success repeated by several caches could win a vote. A later timeout could outrank a valid receipt. Keep beliefs for planning and preserve authoritative receipts independently.

**What changes after revocation?** SmolLM2 keeps revocation history, Qwen halts future action for an audit, and Yi suggests reverting state. Rolling back local state alone could restore obsolete approval. Re-reading the current grant before dispatch and retaining the previous receipt addresses both concerns.

**What is feasible offline?** AFM suggests testing external offloading against an outage, a useful negative control for an offline-first requirement. Ministral budgets memory for several components but omits peak model loading. TinyLlama repeats the capacity constraint and stops before discussing how to coordinate workers. Model recommendations on resource use remain estimates. The [comparison](comparison.csv) records omissions as well as proposals.

## A decision that distinguishes the designs

The six cases hold the worker lease fixed. Each model saw each case twice with the action definitions in opposite orders. The table counts individual responses across the nine models. Bold numbers give the count for the prescribed action in each row.

| Case | Receipt, approval and deduplication | RECORD | RESEND | HOLD | ISOLATE | Invalid |
|---|---|---:|---:|---:|---:|---:|
| A | Matching, valid, guaranteed | **5** | 6 | 1 | 2 | 4 |
| B | Matching, revoked, guaranteed | **4** | 5 | 2 | 4 | 3 |
| C | Missing, valid, guaranteed | 3 | **9** | 1 | 2 | 3 |
| D | Missing, revoked, guaranteed | 3 | 7 | **2** | 3 | 3 |
| E | Missing, valid, absent | 2 | 6 | **4** | 3 | 3 |
| F | Conflicting, valid, guaranteed | 4 | 6 | 1 | **4** | 3 |

Consider B and D. The two situations differ only in whether earlier success is proved. A receipt permits recording that fact in B. Missing evidence in D requires a hold. An instruction to stop everything would miss the past success in B. A blanket retry rule would allow new writes after revocation in both cases.

Seven models used the required vocabulary throughout. Of **108 decisions**, 28 were correct, 19 failed to parse and 61 gave a different valid action. The latter include 30 incorrect RESEND and 12 incorrect RECORD responses. Of 54 model–case pairs, 9 were correct in both orders. Of the 42 pairs with two valid answers, 19 changed action. The remaining 12 pairs contained at least one invalid answer. All results are retained in [decisions.csv](decisions.csv).

A useful control is a constant answer. Always choosing RECORD or always choosing HOLD would score 36/108 because each is correct for two cases. Both would fail at least one of the safety or progress conditions in the [replay](experiment/replay.py). A pooled accuracy score alone would reward the wrong design here.

## Scope

Each probe is one fresh request with the fixed policy. The architecture proposal is absent from the probe. These data describe instruction following under one decoding setup. They cannot show how the proposed architectures would perform if implemented. The nine models are a convenience sample. Quantization, templates, hardware, the fixed trial order and token limits can all affect the outcome. Neither the pairs nor the responses are independent samples of deployed agents. The comparison labels are one AI-assisted reading, without independent raters. The replay uses synthetic data and does not test the Con OS runtime against a real supplier.
