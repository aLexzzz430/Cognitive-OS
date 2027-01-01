# A reservation can be unknown and forbidden at the same time

A coordinator can lose a reply even when the tool completed its work. A stale negative observation is consistent with both success and failure. Reconstructing an internally consistent history cannot distinguish those worlds. Keep two independent facts per intent, the evidence about its effect and the authority for any future call.

## Contract for a simulator

Use the existing [environment types](../../core/environment/types.py) at the adapter boundary. This is a proposed mapping, not an implemented adapter.

1. Translate a GenericActionEnvelope into a stable intent key from tenant, target_entity_id, action_family and normalized booking slot, including timezone. Keep a payload digest alongside it. Retries and worker changes preserve the key. Conflicting digests require review. Never use a fresh worker-specific UUID as the deduplication key.
2. At a single dispatch gate, serialize authority checks, revocation and ticket consumption. Persist a unique ticket and UNKNOWN before sending. Only the winning live execution may send once. An outstanding ticket found on restart grants no right to send. The simulator treats dispatch as atomic. A real gateway would need fencing at the final side-effect boundary or a documented race window.
3. Rebuild from durable records, with current policy checked independently. Without trustworthy policy, deny all external calls. A stale negative may be logged locally but cannot clear a ticket. Neither lookup nor cancellation is implicitly permitted after revocation.
4. A previously authorized, locally verifiable receipt matching intent and digest can move UNKNOWN to CONFIRMED without changing authority. Quarantine contradictory evidence. A definitive negative must also fence off late execution of the old command. Even then require fresh authority before any new dispatch.
5. Represent unresolved outcomes in GenericTransition.feedback with an explicit effect field. Keep success false and prevent the planner from interpreting that boolean alone as retry permission. Exclude unresolved outcomes from negative training labels. Track time to resolution and isolate tenant queues so one stalled service cannot block everyone.

## Falsification by enumeration

Run `python3 replay.py` from this directory. The model enumerates all 720 orders of two worker attempts, one restart, one revocation, one stale negative and one possible receipt, each under both commit and no-commit outcomes. Receipt opportunities before a commit carry no evidence. The simulator knows ground truth for scoring. The gate learns of a commit only through a receipt.

| Variant | Unsafe schedules / 1,440 | Duplicate commits | Calls after revocation (schedules) |
|---|---:|---:|---:|
| Gate | 0 | 0 | 0 |
| Trust stale negative | 420 | 48 | 0 |
| Forget ticket on restart | 420 | 48 | 0 |
| Restore authority on restart | 240 | 0 | 240 |

Unsafe includes losing evidence of a commit or dispatching twice, even if neither attempt commits. Columns overlap. The two identical totals arise because restart and negative observation occupy symmetric positions in the permutation set. Counts are exhaustive within this toy model and are not incidence estimates.

The gate dispatches once in 960 schedules and never in the 480 where revocation precedes both attempts. Of 960 dispatched cases, 360 end confirmed and 600 unknown. Safety has a measurable availability cost. In the focal trace A → revoke → crash → stale negative → B, the committed reservation remains unknown. Adding a verified receipt resolves it without any new call.

## Limits and next experiment

This model assumes a single semantic key, reliable local storage, authentic receipts, no new grant, and a serialized gateway. It cannot establish production safety or the performance of any model. Next split ticket persistence from transmission, inject a crash between them, and compare unresolved age against a simulator with independently authorized reconciliation. Reject any duplicate or unauthorized call before optimizing latency.

## Why an action log alone cannot prove a commit

Phi's sections 1 and 2 suggest reconstructing the commit from local history. Consider two executions with the same visible prefix, ARCNB in the replay. In one the tool commits and its reply disappears. In the other the request never reaches the tool. Each local log contains the dispatch, revocation, restart, negative replica report and rejected second attempt. A rule that declares success from that prefix alone is wrong in the second execution. A rule that declares failure is wrong in the first.

The paired assertions at the end of the replay require UNKNOWN in both executions. When E occurs, only the first world can supply a verified positive receipt. No receipt in the second world still leaves UNKNOWN. A journal carrying a durable tool-side commit certificate would change this argument because the histories would then differ.
