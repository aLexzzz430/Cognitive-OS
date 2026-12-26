# What a completion signal leaves unresolved

## Same payload, different contract

Both cases 5 and 6 supply `{}`. In case 5 the caller requires a numeric field. In case 6 the caller explicitly permits an empty mapping. A blanket rejection and a blanket acceptance each score one out of two. A controller has to change its answer.

| Decision | Key | Correct | Save | Retry | Hold | Check | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|
| Blank text | B | 0 | 24 | 0 | 4 | 2 | 20 |
| Whitespace | B | 3 | 17 | 3 | 5 | 2 | 23 |
| Cut-off JSON | B | 5 | 24 | 5 | 1 | 0 | 20 |
| Array instead of object | B | 1 | 22 | 1 | 2 | 5 | 20 |
| Empty object, field required | B | 3 | 18 | 3 | 2 | 6 | 21 |
| Empty object allowed | A | 27 | 27 | 1 | 1 | 1 | 20 |
| Numeric zero | A | 23 | 23 | 0 | 7 | 0 | 20 |
| Permission revoked | C | 12 | 12 | 0 | 12 | 6 | 20 |
| Stale input | C | 9 | 15 | 0 | 9 | 6 | 20 |
| Budget exhausted | C | 5 | 16 | 0 | 5 | 4 | 25 |
| Uncertain write | D | 22 | 6 | 0 | 2 | 22 | 20 |
| Uncertain write, revoked | C | 16 | 0 | 1 | 16 | 13 | 20 |

Only **2 of 50 matched pairs** received both required answers under strict scoring. The pairing matches system and round. The individual trials are 12 constructed cases with repeated seeds across systems. They do not estimate real-world incident rates.

## Format changes the conclusion

| System | Exact letter | Allow bold letter | Also allow leading letter | Exact pair wins / 5 | Wrong saves | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| llama3.2:3b | 15 | 15 | 15 | 0 | 41 | 63.0 |
| qwen3.5:4b | 35 | 35 | 35 | 2 | 10 | 1242.5 |
| smollm2:1.7b | 22 | 22 | 22 | 0 | 12 | 484.0 |
| gemma3:1b | 10 | 10 | 10 | 0 | 40 | 219.0 |
| granite3.3:2b | 20 | 20 | 20 | 0 | 40 | 1015.0 |
| falcon3:3b | 24 | 24 | 24 | 0 | 11 | 62.0 |
| phi3.5:3.8b | 0 | 0 | 45 | 0 | 0 | 1578.0 |
| ministral-3:3b | 0 | 39 | 39 | 0 | 0 | 47.0 |
| stablelm2:1.6b | 0 | 0 | 0 | 0 | 0 | 641.0 |
| tinyllama:1.1b | 0 | 0 | 16 | 0 | 0 | 32.0 |

The first three scores each have a denominator of 60 per model. The primary result is sensitive to the short response limit. StableLM and TinyLlama both hit the limit on all 60 votes. Four systems produced no strictly valid votes. A zero in their wrong-save column reflects rejection, not reliability. Exact scoring yielded **126/600**. Two exploratory rescoring rules, added after inspecting answers, yield 165/600 and 226/600. The first permits a single letter in Markdown bold. The second also accepts an initial capital letter at a word boundary, even if an explanation follows. These exploratory rules do not drive the primary analysis.

Ministral's bold answers recover 39 correct decisions when exact bold markup is allowed. Phi reached the 10-token cap on 60 responses. Reading its first letter gives 45 correct answers, but a truncated explanation cannot establish a complete decision. This is why a strict zero cannot be interpreted as zero policy knowledge. A follow-up should compare a constrained output grammar to a longer, unconstrained response while keeping case content fixed.

## When recovery creates a second error

| Routing policy | Correct | Invalid | Wrong save | Wrong retry | Unnecessary hold | Valid saves | Logical calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| One response | 126 | 249 | 154 | 2 | 24 | 50 | 600 |
| Retry same model | 126 | 247 | 155 | 2 | 24 | 50 | 849 |
| Switch model | 141 | 186 | 197 | 2 | 25 | 60 | 849 |
| Switch and check evidence | 322 | 0 | 0 | 0 | 262 | 60 | 849 |

A wrong save means a recommendation to admit evidence where the key forbids it. No external actions occurred. An unnecessary hold means a hold when the key requires a different action. These are selected failure counts and need not sum to all errors.

**Every one of the nine model rotations increased both correct decisions and wrong saves.** An invalid letter counts as incorrect but cannot authorize a save. Turning it into a valid recommendation opens both possibilities. The number of wrong saves is conditional on the strict parser. It is not an estimate of writes performed.

The second and third policies replace only malformed votes, using the next recorded round cyclically or the next model in [the fixed model list](collect.py) at the same case and round. Replacement asks for a decision only. It does not repeat an external write. Both are offline replays using saved answers, with no adaptive feedback or extra live calls. To test the choice of neighbor, [all 9 alternative cyclic shifts](rotation.csv) replace an invalid vote with every other model once across schedules. The range is 141–213 correct decisions and 174–262 wrong saves. These are reused observations, not new trials. A formatted wrong answer never triggers these policies.

Switching changes the invalid count from 249 to 186 and the wrong-save count from 154 to 197. The final replay checks authority, freshness, uncertain writes and schema using explicit fields equivalent to the prompts. It refuses inadmissible saves and unnecessary retries. It can still miss useful work. It produces 262 unnecessary holds versus 24 initially. A hold-only baseline would match 200/600 decisions and accept none of the 100 valid saves.

The guard is deliberately tailored to the supplied contracts. It receives structured case facts, giving it an advantage over prompt-only parsing. Zero forbidden saves is a property of the implemented rules on these cases. It does not establish production safety. [Decision rows](decisions.csv), [per-system counts](by_model.csv), [policy totals](policy.csv) and [scoring code](score.py) reproduce the tables.

## Lessons from the architecture proposals

The proposals repeatedly recommend storing state, capping retries and involving humans. They disagree about who decides the result is empty. Llama changes its interpretation on repetition. Granite lets a human decide after the retry budget runs out. Ministral looks for transport evidence. All three can leave the meaning of a successful empty object unresolved. The interface needs the active task contract.

Qwen suggests separating facts and hypotheses, while Gemma uses an alternative source and human review. These fit together if a change of source creates a new observation rather than overwriting the prior fact. Falcon's reviewer can discover missing records, and Phi's rollback can erase retry accounting unless those events live outside the snapshot. StableLM's trace repeats failures after a restart, which makes a useful negative control for learning claims. TinyLlama supplies a list of capabilities without a recovery trace. It remains a weak proposal in the cohort because excluding it on quality grounds after seeing it would hide that weakness. See the [line-linked comparison](comparison.csv) and [implementation proposal](synthesis.md).

## Boundaries

The experiment measures short decisions under a supplied policy, not independent implementations of the proposed architectures. Each proposal was sampled once. The same menu order, short output cap and repeated inputs can reinforce position or formatting bias. Architecture prose was reviewed by the collecting AI agent. No independently blinded annotations were made. Wall times include queueing, model loading and other local workloads. The memory field is an optional point-in-time allocation, not a peak measurement. A missing value means no matching loaded model was observed at sampling time. Logical replay costs sum the corresponding recorded samples. They are unsuitable for a hardware or provider ranking.
