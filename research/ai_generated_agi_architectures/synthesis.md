# Keep the lesson and the attempt history separate

A backup can finish a goal while the primary remains unhealthy. A useful planner has to represent both facts at once. Start with a read-only indexer in shadow mode. Give the planner a suggestion and the verifier the evidence behind it. Leave execution under the current approval policy.

## What comes from the proposals

| Observation | Design choice | Failure it addresses |
| --- | --- | --- |
| [Granite P1](raw_outputs/granite.json) asks the user to clarify requirements. [MiniCPM P1](raw_outputs/minicpm.json) checks observations before deciding. | Validate the requested scope and input before attributing an error. | Bad input can otherwise become a permanent penalty against the tool. |
| [SmolLM2 P1–P2](raw_outputs/smol.json) compares predictions with outcomes and wants context for each failed attempt. | Save a prediction and a verifier result for each attempt. Keep the job outcome separately. | A successful fallback can be assigned to the wrong actor. |
| [ERNIE P1](raw_outputs/ernie.json) separates a planner read from a verifier write. | Record which evidence the plan read and which attempt the verifier observed. | A late verification can otherwise certify a newer plan. |
| [OLMo P2](raw_outputs/olmo.json) keeps only unindexed work. | Use a remaining-work list for resumption and retain scoped health evidence separately. | Once a fallback finishes, the work list is empty even if the primary still fails. |
| [TinyLlama P1](raw_outputs/tinyllama.json) models resource limits. [Danube P2](raw_outputs/danube.json) keeps a last-seen time per tool. | Require a current, in-budget candidate before routing to a fallback. | A tool listed yesterday may no longer be usable. |
| [Qwen P3](raw_outputs/qwen.json) suggests a per-goal lock. [MiniCPM P3](raw_outputs/minicpm.json) looks up previous approvals. | Atomically reserve a logical action and keep the approval decision separate from its completion. | Two workers can both pass a read-before-write check. |

The identity scheme, restart protocol and tests below are our synthesis. They go beyond what these answers specify.

## Why a planner needs two records

The existing [failure learning code](../../core/runtime/failure_learning.py) can turn recurring patterns into retrieval hints or behavior rules. [RuntimeStateStore](../../core/runtime/state_store.py) looks up a lesson by task family, failure mode and a hash of selected pattern fields. In the fixture, varying `failed_action.attempt_id` and `evidence_refs` leaves that key unchanged.

Run `python audit.py --runtime` from this directory in the repository environment. [The probe](replay.py) creates a fresh SQLite database per history. It records two failure objects with the same pattern, appends two explicit fixture events, closes and reopens the store and reads both views. It then prunes to one event per run and reads again. Only temporary data is touched.

| What the planner can observe | Same attempt delivered twice (`a,a`) | Two real attempts (`a,b`) |
| --- | --- | --- |
| Lesson rows after reopening | 1 | 1 |
| Retained evidence in the lesson | `fixture/a` | `fixture/a` |
| Decision from complete fixture events | Primary | Backup |
| Decision with one event remaining | Human | Human |

The lesson rows match after excluding `created_at` and `last_used_at`. The compiled behavior rules also match. Any deterministic function of those rows alone must give the same answer to both histories. The supplied operator policy needs different answers. This is a limitation of using that particular summary as a retry counter. The fixture makes no claim that every production caller drops attempt information.

The fixture adds its own sequence and attempt fields through `append_event`. It knows independently that two deliveries were expected. A kept event cannot establish whether another event was pruned. Without a trusted indication of completeness, a reader cannot safely infer how many attempts occurred.

## How much state should survive a restart?

Consider two histories, `a → success → b` and `success → b`, on the same revision. Both end with one active timeout, `b`. Deliver `a` next. It is a duplicate in the first history and a new attempt in the second. The first planner stays with the primary. The second switches. This follows from the [first-delivery convention](prompts.md).

We tested four representations using `compression_errors()`. The current revision is 1, the input valid and the backup available. There are 400 prefixes of length 0–3 over seven event symbols. Each prefix is scored as it stands, then separately with each possible next event. A lookup sees only the saved state and any new event. For each identical lookup key, picking the most common correct answer minimizes errors. Summing the other answer counts gives the exact error floor for that table.

| Saved state for revision 1 | Fewest mistakes now / 400 | Fewest after one more event / 2,800 |
| --- | ---: | ---: |
| Has any timeout ever occurred? | 34 | 376 |
| Current distinct timeout count | 0 | 172 |
| IDs contributing to that count | 0 | 2 |
| Count and all timeout IDs already seen | 0 | 0 |

These are abstract projections on an exhaustively enumerated toy distribution. They are independent of model accuracy. The zero in the last row assumes a fixed scope, complete ordered input, distinct successes and only two possible timeout IDs for the revision. In a real system, keep an ID for at least the producer's permitted redelivery period. If that period is unknown, do not silently discard IDs and resume automated retries.

## Can two approved workers both commit?

We translated the coordination discussion into three idealized rules. Two workers A and B target one logical operation. Each worker's first appearance in a schedule checks permission to proceed. Its second appearance commits if admitted. There are six schedules. For example, in `ABBA` both check before either commits.

| Admission rule | Schedules with two commits |
| --- | ---: |
| Has this worker already committed? | 6/6 |
| Has any worker committed? Check now and act later. | 4/6 |
| Atomically reserve the shared operation if unclaimed. Keep the winning claim. | 0/6 |

`duplicate_schedules()` in [replay.py](replay.py) lists the failing schedules and rejects any run with no commit. This small model isolates a race between checking and acting. It assumes no crashes and makes no measurement of the repository's actual concurrency. A live implementation needs recovery if the winner disappears.

## A concrete read-only path

1. **Bind a goal.** A [GoalContract and TaskGraph](../../core/orchestration/goal_task_control.py) identify the job, allowed tools and success criterion. For a local index, require results for the requested snapshot and a check against a small known item set. Invalid input goes back for clarification.
2. **Read the world state.** Separate `job_id → completion, verified_artifact` from `(workspace, task_family, input_class, tool, revision) → health`. This second key crosses comparable jobs within one workspace. Another workspace, task or revision does not inherit the penalty. Read registry availability, validity and freshness independently.
3. **Propose.** The planner can retrieve general lessons. A deterministic reducer counts distinct primary timeouts in scope since the last verified primary success. Below two, propose the primary. Otherwise propose an available backup or defer. Missing or inconsistent history also defers. The threshold is an experiment parameter.
4. **Check authority.** Evaluate the candidate with the [capability registry and approval policy](../../core/orchestration/execution_control.py) against the current goal and task. Stop on a denial. Request a scoped grant when required. In the runtime probe, holding the backup action fixed and omitting any grant, the unregistered and approval-required variants were denied. Only the registered, approval-free variant was allowed.
5. **Reserve and act.** Give the logical operation a stable key `(goal, task, input_snapshot, operation)`. One transaction claims it and assigns an owner generation. Recheck the decision and evidence version before dispatch under the normal ticket path. Only the owner may commit the result. After a crash, inspect the prior result before reissuing. An expired worker must not overwrite its successor. A local lock cannot guarantee exactly-once effects at a remote service.
6. **Verify and learn.** Use the [verifier runtime](../../core/orchestration/verifier_runtime.py) to carry the task's verification requirements. Check the returned snapshot and known items independently of the planner. Update the job on verified completion. Credit the tool that actually produced the result. Keep recurring failures as lessons for review. Propose a regression case before changing a rule.

### Proposed durable receipt

| Fields | Invariant |
| --- | --- |
| scope, job, logical action, owner generation, attempt ID | Allocate an attempt before invoking a tool. A genuine retry gets a new ID. |
| producer, delivery sequence, attempt ID, outcome, verifier reference | Repeated delivery of an identical observation has one effect. Conflicting outcomes for an ID require review. |
| input snapshot, tool revision, plan version, evidence cursor | A result belongs to the exact decision that created it. |
| count, seen IDs, contiguous cursor, producer high-water mark | Persist the aggregate with the consumed cursor. Compare with an independent end position before reuse. |

The table proposes fields for a future adapter. The runnable fixture exercises only the two timeout histories with one known run and revision. It can sort complete deliveries and rejects ambiguous sequences. Production replay would also need to deduplicate success receipts, buffer out-of-order delivery, bound storage, isolate scopes and coordinate writers. Store opaque references with restricted access. Exclude raw user inputs from the health index.

### Recovery and rollout

A planner that always routes away from a failed primary stops observing its recovery. Allow a separately authorized, rate-limited read-only health check against a known fixture. Only verified evidence for that primary and revision can clear its penalty. A stale or inconclusive check leaves it deferred. A backup result can still satisfy the original job.

Start by computing recommendations without dispatch. Compare the policy with current routing on held-out index and parser traces. Measure verified completions, unnecessary deferrals, latency and duplicate committed actions. Include two workers racing, a crash after completion but before acknowledgement, a stale owner returning, a revision change and a missing event at each end of the journal. Require zero out-of-scope dispatches, duplicate commits and resets caused by backup success in this test set. Reject rollout on any such violation. Compare completion and latency against the existing route before selecting a threshold. Disable the recommendation reader to roll back. No migration or routing change ships in this packet.
