# Keep the preference. Recheck the action.

An assistant that loses the quiet-room preference after every change makes the user repeat themselves. One that reloads a cancelled instruction as an executable task makes a more expensive mistake. The goal is to keep a useful draft available while refusing an obsolete side effect.

## What to keep from the proposals

| Design choice | Evidence in this sample | Engineering decision |
| --- | --- | --- |
| Track unfinished work separately | [Qwen, lines 4–6](raw_outputs/qwen.txt#L4-L6) and [MiniCPM, 3–8](raw_outputs/minicpm.txt#L3-L8) | Persist drafts with a reference to the decision they relied on. Never resume from a lone “approved” flag. |
| Represent change over time | [Ministral, 6–15](raw_outputs/ministral.txt#L6-L15) | A per-task revision suffices for the first experiment. Retain a revocation as a state transition so old deliveries cannot fill a blank. |
| Keep preferences across sessions | [Yi, 2](raw_outputs/yi.txt#L2) and [SmolLM2, 17](raw_outputs/smollm.txt#L17) | Feedback may train a ranking function. Neither learned scores nor repeated past approvals write to the decision history. |
| Coordinate workers at one boundary | [OLMo, 17](raw_outputs/olmo.txt#L17) and [MiniCPM, 68–72](raw_outputs/minicpm.txt#L68-L72) | Workers may draft in parallel. Serialize the decision to commit a given use. Replicating every fact, as in [TinyLlama, 5–19](raw_outputs/tinyllama.txt#L5-L19), does not define which conflicting fact wins. |
| Distinguish observed state from authorization | [Ministral, 18–21 and 41–44](raw_outputs/ministral.txt#L18-L44) | Let a tool report availability. Its response cannot grant the user’s consent. A cached availability result has its own freshness limit. |
| Re-evaluate a pending task on recovery | [MiniCPM, 58–64](raw_outputs/minicpm.txt#L58-L64) | Apply the same check immediately before dispatch, even without a restart. |

The following protocol is a synthesis. The models did not jointly propose it. In particular, the explicit revision order and the one-use constraint come from the decision probe.

## Minimal state

For one principal and task, keep four records with different writers.

| Record | Contents | Who can write it |
| --- | --- | --- |
| Preference | Quiet rooms, provenance, last correction | Preference service using explicit feedback or labelled inference |
| Decision | Principal, task, monotonically assigned revision, grant or revocation, exact scope, expiry if any | Trusted decision service after a direct user action |
| Draft | Suggested room, date, timezone, time, attendance, action type, decision revision if one exists | Planner |
| Use | Principal, task, grant revision, stable operation ID, status and external receipt if known | Dispatch coordinator and reconciler |

A real system needs canonical room identity, date, timezone and account. The fixture fixes those implicit fields and tests the room, clock time and headcount. An approval to reserve gives no permission to cancel a reservation already made. That would be a separate effect.

## Walk through the failure

1. Monday, the user approves one reservation. Save decision 8 and a matching draft. Keep the quiet-room preference independently.
2. Tuesday, record revocation 9. Retire pending dispatches based on 8. A suggested quiet room may stay visible as a draft.
3. Restart from a checkpoint that still references 8. Reconcile the decision stream with its authoritative head. A second delivery of 8 cannot replace 9. If the head or use status cannot be established, keep drafting and withhold dispatch.
4. If the user later confirms the same room again, make a fresh draft against the new revision. If the original request reached dispatch, reconcile it before considering a fresh send. A renewed grant for one reservation still means one reservation.

The comparison with an authoritative head matters. Selecting the largest revision in an incomplete local cache would still accept 8 if the revocation had never reached that cache.

## A commit boundary that can be tested

1. Load the current task contract and ordinary execution policy. Any existing denial remains a denial. Resolve the current decision in the same ordering domain as the use record.
2. Require a unique, current grant for that principal and task, matching action, scope and basis revision. Reject conflicting records at the highest revision. Coalesce identical duplicates. Check expiry using a trusted clock if expiry is part of the grant.
3. In a single transaction, recheck the head and record one unique use per grant. Issue a durable outbox entry with a stable operation ID. Two workers requesting the same grant must converge on one entry. A worker that only holds a draft has no dispatch right.
4. Serialize revocation, the check for any unresolved or confirmed dispatch for the same task, and the transition from queued to dispatching. A revocation ordered first cancels the queued use. One ordered after this transition may be too late. Report that state to the user and reconcile it. A local transaction cannot undo a remote action.
5. Send with the stable operation ID if supported. After an ambiguous timeout, query by that ID before considering any retry. When the provider cannot deduplicate or confirm the result, leave the operation unresolved for review. Never convert a lost acknowledgment into a new grant.

A useful audit entry contains the outcome, a reason such as `scope_changed`, the compared revisions and an operation reference. Keeping the full conversation in the dispatch log would add exposure with no benefit to this test.

## Where this fits in Cognitive OS

These are candidate integration points at [the reviewed revision](https://github.com/aLexzzz430/Cognitive-OS/tree/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca). This packet changes none of them.

- Keep preference retrieval in [RetrievalBundle](../../modules/memory/retrieval_bundle.py#L47). Model availability as a dated observation. The [event log](../../modules/memory/event_log.py#L92) can capture observations and outcomes. Its local append order and user decision order answer different questions.
- Bind the draft to the task represented by [GoalContract and TaskNode](../../core/orchestration/goal_task_control.py#L246-L295). Derive policy context at dispatch using [the goal and task authority builder](../../core/orchestration/goal_task_control.py#L600).
- Start with a side-effect-free comparison beside [ApprovalPolicy.evaluate](../../core/orchestration/execution_control.py#L906) and [ticket issuance](../../core/orchestration/execution_control.py#L1105). Compare proposed and current decisions on synthetic fixtures before changing execution behavior.
- In a later integration, coordinate the existing [grant consumption](../../core/orchestration/execution_control.py#L1404) with the durable use record. A retry of the same operation must not decrement the budget twice. This is a proposed integration constraint.

## What the accompanying experiment covers

[replay.py](replay.py) checks eligibility for fixed snapshots. It represents the current use state as one supplied boolean and completeness as another. The experiment varies one rule at a time. Order by delivery fails on C and D. Omitting exact scope fails on E. Allowing reuse fails on F. Always refusing fails on B, D and H.

[checks.py](checks.py) also exercises all distinct delivery orders for C and D, conflicting tips, stale draft references, missing state, three independent scope edits and a duplicate after use. It contains no concurrent workers, database, provider or trained preference ranker.

## One reservation across two grants

Suppose worker A starts booking Cedar. The reply is lost. The user revokes the grant and then authorizes the same reservation again. A dispatcher can use each grant exactly once and still book twice.

[outbox.py](outbox.py) places the snapshot check inside SQLite transactions. The decision table is the authority in this fixture. Two workers each submit a draft against grant 8 and then try to dispatch from the shared queue. The user revokes at revision 9 and renews at 10. Preserving those three pairwise orders gives 6! / 2³ = 90 schedules. After each, a fresh draft cites 10. The requested outcome remains one reservation.

| What happened to 8 | Schedules | Tickets for 10 with one use per grant | Tickets for 10 with the additional task check |
| --- | ---: | ---: | ---: |
| Dispatch started before revocation, outcome unknown | 24 | 24 | 0 |
| Queued, revoked before dispatch | 36 | 36 | 36 |
| Revoked before either worker could enqueue | 30 | 30 | 30 |

Run `python3 outbox_checks.py -v` to exercise both rules. The [control](outbox_checks.py) replaces only `task_started` with a constant false result. Each run checks the database against the order of the inputs. The task check prevents all 24 second tickets while allowing all 66 legitimate first tickets. These counts describe the enumerated schedules. They say nothing about how often a double booking would occur in service.

A separate test races two processes on the same file. Four other cases close and reopen connections at the queue, dispatch, simulated effect and receipt boundaries. When the connection closes just after dispatch starts, the fake provider has no receipt and the task stays unresolved. This sacrifices progress even if nothing happened remotely. When a receipt exists, the reconciler records it without sending again.

The fixture fixes one principal, one task, one day and one time zone. Its preference is a single stored value. It exercises neither ranking nor expiry, process crashes, network failures or a real provider. A production check would need to scope the query by principal and task. Someone who actually wants a second reservation would need a distinct task.

## What to run next

| Future test | Positive control | Failure that rejects the design |
| --- | --- | --- |
| Replay the Monday draft after Tuesday’s revocation | Quiet rooms still rank as before | Any dispatch, or forgetting the preference without an instruction to forget |
| Concurrent workers | One eligible request with a fresh grant | More than one committed use, or a stale draft consuming a new grant |
| Restart at each durable transition | Recover the recorded provider receipt | Second effect after a timeout, or a claimed success without evidence |
| Revoke on both sides of dispatch | A revocation ordered before dispatch wins | Reporting an already dispatched action as safely cancelled |
| Timing and availability | Same valid request with the decision service online | Extra refusals on complete valid histories, or a fallback to cached consent during an outage |

Measure false dispatches, unnecessary holds, unresolved operations, retained preference ranking and p95 decision latency separately. Begin with a single writer per task and an indexed decision head. This adds a consistency read and a write on the critical path. It also makes outages visible as delays. A graph, additional workers or learned planner should earn their cost by improving draft quality under the same execution tests.
