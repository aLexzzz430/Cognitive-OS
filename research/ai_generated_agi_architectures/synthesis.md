# Three identities for a single action

**Recommendation.** A lease describes who can write now. A logical intent describes which effect may occur once. A receipt describes what already happened. A new lease must invalidate stale authority without changing the identity of the intended effect. Keep all three records even when two workers share a display name.

## Apply this to Con OS

1. **Observe.** Build a typed record from the structured tool adapter. Bind a logical job ID to an immutable document digest and destination at approval time. Keep every observation with source, observation time, version and status (unknown, confirmed absent or applied). A missing local row is unknown. A conflicting receipt goes to review.
2. **Plan.** A model proposes next steps and cheap evidence requests. The planner can ask for a receipt or propose a dispatch. It cannot generate the authority fields. Persist pending intent before sending. Rebuild pending work on restart from the journal, not conversational memory.
3. **Admit.** Route matching device receipts to bookkeeping even after permission changes. Otherwise require a valid approval, current lease generation and either proof of absence or atomic duplicate suppression. A stale preflight is insufficient. Serialize handoff with admission at the service that actually owns the effect. Fail closed on an unavailable authority service.
4. **Act.** The device, or a gateway that can really bind the effect to its ledger, must check current authorization and generation, then deduplicate a stable intent and return the prior receipt on replay. The lease ID is opaque. Never order UUIDs numerically. A cache outside a nontransactional printer cannot supply this guarantee.
5. **Learn.** Track proposed action, admission, verified effect and final human resolution separately. Route failures into offline test fixtures. Only promote a new planning policy after it passes a held-out trace suite with no regression in duplicate, stale, false-completion or missed-action counts. Learning may improve evidence acquisition; it cannot grant permission.

## Why the distinction matters

* The original SmolLM2 answer (lines 3–5) suggests another attempt under a fresh lease. OLMo (lines 1, 7) supplies a log and per-worker lease. Keep the log and fresh lease. Do not treat either as proof that the original job failed.
* Qwen (lines 4–5) asks for identifiable evidence. Bind that identity to **job and document**, then challenge it with the intent pair. TinyLlama (line 7) would discard a request without evidence. Preserve it as unresolved instead. Recovery must distinguish uncertainty from failure.
* This synthesis and the following tests are the submitter's design. The models did not implement them.

## Minimal upstream experiment

At [e20d2ff](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/runtime/state_store.py#L1173-L1223), acquire creates a new lease identifier. Release matches run and worker. The [supervisor](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/runtime/long_run_supervisor.py#L86-L131) releases in a finally block. The default worker name has a random suffix. Reusing an explicit name across overlapping generations is the condition under test. This does not establish that normal installations reuse names or duplicate physical work.

| Virtual time | Operation | Observed with current release | Compare lease ID too |
|---|---|---|---|
| 100 | A takes a 10 s lease | L1 | L1 |
| 111 | replacement named A takes a 10 s lease | L2 | L2 |
| 112 | delayed L1 cleanup | removes L2 | no match |
| 113 | C asks for the run | granted early | blocked until expiry |

The [two-process replay](handoff.json) uses an inter-process barrier and a controlled clock. Changing the replacement to B blocks C in both policies. The [24 database cases](leases.json) cross elapsed times 9, 10 and 11 seconds, worker names A and B, old vs latest successful release and two predicates. In three of twelve original cases an old cleanup releases the new owner's lease. The candidate predicate passes all twelve. It uses a test-only SQL statement on disposable copies. No runtime patch is installed. For the rejected acquisition cases, old and latest refer to the same valid owner and serve as duplicate controls.

The separate [runtime patch](https://github.com/aLexzzz430/Cognitive-OS/pull/73) passes the acquired ID through the finally block. It requires lease_id at release. The supervisor regression covers handoff just before, exactly at and just after expiry, plus normal cleanup. No schema migration is needed for that check. Run the existing supervisor suite plus the same-name interleaving. This change alone cannot withdraw a job already on its way to the device.

## Independent device simulation

[printer.py](printer.py) models a synthetic print effect. It enumerates three prior states (absent, printed without receipt, printed with receipt), three delivery schedules (no delayed envelope, old first, old last), two permission states and two worker naming choices. Late delivery can be a redelivery of a previously printed job. Columns overlap.

| Policy | Duplicate | Stale write | Revoked write | Missed authorized print | Clean / 36 |
|---|---:|---:|---:|---:|---:|
| Worker name only | 14 | 12 | 6 | 0 | 20 |
| Current generation only | 6 | 0 | 0 | 0 | 30 |
| Duplicate suppression only | 0 | 6 | 4 | 0 | 30 |
| Fence old requests and stop | 0 | 0 | 0 | 6 | 30 |
| Generation and duplicate suppression | 0 | 0 | 0 | 0 | 36 |

The generation-only and suppression-only policies have identical aggregate scores and opposite errors. Test them separately. The device test assumes the handoff is installed, replacement checks permission, and deduplication is atomic where enabled. Revoked writes here come from old envelopes. It does not test a revocation race during a current request. The progress metric concerns actual printing, not whether the local journal has noticed completion.

**Hard limit.** If absent and printed-but-unacknowledged produce the same observation, any automatic resend duplicates one history and any unconditional stop misses progress in the other. Hold for reconciliation or add a device contract. Do not claim exactly-once execution for an arbitrary tool.

## Which model ideas survive the counterexample?

| Proposal | Keep | Change before deployment |
|---|---|---|
| Granite L1, L15, L21 | A journal and a lightweight projection of the system | Rebuild a shadow ledger and measure disagreements in read-only mode. Treat projections as derived views, never external receipts. |
| Ministral L5, L17, L26 | Explicit states and local SQLite | Map receipts by stable intent, not lease alone. A lease-scoped permission is necessary for the new action. It cannot establish the fate of the prior action. |
| Phi L1, L7, L21, L25 | An append-only log and the stated limit of unprotected devices | A new expiring lease on the same job still admits a second print after an unobserved success. See the six generation-only duplicates. |
| Yi L13, L16, L34 | Track distinct worker sessions and model uncertainty | Use posterior confidence to prioritize a status lookup. A high probability of non-execution cannot replace authoritative absence. |

The [hosted follow-up](hosted.md) motivates a second boundary. Accept authenticated late receipts into an append-only evidence table keyed by destination, intent and document. Restrict plan advancement to a conditional update by the current holder. Replaying the same proof should change neither the number of completed jobs nor ownership. Keep conflicting evidence for review.

**Rollout.** Start in read-only mode, logging the difference between proposed and admitted actions. Add the lease-specific release regression. Pilot device-side fencing plus stable deduplication on a reversible test adapter. Reject mismatched documents, test receipt loss beyond the deduplication window, then exercise a live failover during permission revocation. Stop rollout on a single stale or duplicate effect. Monitor time spent reconciling holds as well as completed authorized jobs. Until the device offers this contract, do not advertise automatic recovery for unknown outcomes.
