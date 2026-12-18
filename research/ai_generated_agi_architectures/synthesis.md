# A recovery rule for Con OS

**Store the fact that a write happened separately from permission to issue a new one.** Suppose a worker orders toner. The supplier accepts the order, the reply is lost, and a human withdraws approval before the worker restarts. A matching receipt still belongs in the local history. An unanswered status query leaves the order unresolved. Neither observation authorizes another purchase.

## Where this fits

The design targets [Con OS at e20d2ff](https://github.com/aLexzzz430/Cognitive-OS/tree/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca). The current [recovery loop](../../core/runtime/long_run_supervisor.py#L317-L338) can put interrupted tasks back into PENDING. The [state store](../../core/runtime/state_store.py#L405-L564) tracks tasks, events and approvals, with [separate run leases](../../core/runtime/state_store.py#L1173-L1231). The [journal](../../core/runtime/event_journal.py#L31-L52) also projects events to JSONL. These are useful integration points. The behavior of a particular external adapter cannot be inferred from the task transition alone.

Keep PENDING as a scheduling state. Before a recovered task can send an external mutation, check its operation record. Read-only tasks and tasks with no pending effect can use the existing scheduler. First enable the check in a local simulation where no tool crosses the machine boundary.

## From a goal to a new observation

For a first offline build, keep the plan graph, observation history and operation ledger in one SQLite database. Allocate separate tables and write permissions. A small model can suggest a next step without having permission to execute it.

| Stage | Persistent inputs and outputs | Decision and limit |
|---|---|---|
| Remember | An append-only observation carries source, entity, event time, receipt time and content digest. A rebuildable text index retrieves relevant episodes. | Pin unresolved operations on disk. Evict cached summaries before source evidence. |
| Form beliefs | Maintain a projection per entity with supporting observation IDs, confidence and unresolved contradictions. | A probabilistic estimate can guide a read. Only an authoritative observation can settle a past write. |
| Plan | Decompose the goal into a directed acyclic graph of steps. Store prerequisites, observation versions, a completion test, a cost ceiling and the required permission for each step. | When evidence changes, invalidate descendants that used the old version. Keep completed external effects in the ledger during replanning. |
| Schedule | A single coordinator leases ready steps to workers. Workers return proposals or observations tagged with the lease generation. | Recheck dependency versions before acting. If offline, queue remote lookups and let independent local work progress. |
| Execute | Pure local recomputation can restart from a checkpoint. External operations use the separate record below. | Stop on exhausted cost or retry budget. A recovery decision is independent of the planner's preferred next step. |
| Learn | Save failures as episodes linked to the plan, evidence and policy versions. Replay proposed changes on held-out cases. | Promotion needs explicit approval and a rollback version. Updating a priority estimate never changes an authority rule. |

For example, a later stock-count observation might invalidate the premise that more toner is needed. The planner can discard an unsent purchase. If the order may already have been placed, the system still needs to reconcile its receipt. If a receipt confirms the order, any return would start a new plan. This separation keeps a change in belief from rewriting history.

## A small control plane

1. **Intent.** Before dispatch, commit a stable operation ID, provider and account scope, canonical request digest, approval reference and generation, current lease generation, and the earliest expiry of the provider's deduplication guarantee. Retain only the minimum data needed for replay. One key represents one intended effect. A second identical purchase receives a different key.
2. **Uncertainty.** Set the operation to UNCERTAIN durably before handing it to the adapter. A crash in this interval leaves work to reconcile even if the original request never left the machine. Keeping that uncertainty costs availability. It prevents an unverified inference from becoming an execution record.
3. **Observation.** If permitted, query authoritative provider state using the original scope and key. Bind evidence to both identity and payload. A stale cache, a timeout and an offline lookup all leave the outcome unknown. Conflicting results go to quarantine. Keep the original observations with their source and time. Arrival order never overwrites an authenticated receipt.
4. **Decision.** The active worker applies the table below. Recheck the lease generation, current authority and deduplication horizon at dispatch. A stale worker cannot finalize or send. For providers without fencing, a local lock cannot stop an already transmitted request. Make this residual risk visible.
5. **Projection.** Use a single short database transaction for the receipt, completion marker and durable event. An outbox can produce JSONL afterwards. A crash in that projection permits re-export by event ID. Never reissue the external effect to rebuild the log.

| Observation, in priority order | Local transition | External write |
|---|---|---|
| Lease lost | Yield to current owner | None |
| Same operation, conflicting digest | ISOLATE and preserve evidence | None |
| Verified key and digest match | RECORD the past result, even after withdrawal | None |
| Unknown outcome, valid approval, provider guarantee still live | Keep UNCERTAIN until a receipt is verified | RESEND once using the original key and payload |
| Any other unknown outcome | HOLD for review | None |

Put failed attempts on a bounded retry schedule. The count and earliest possible expiry must survive a crash. When the deadline, generation or scope is uncertain, stop. A refund or compensating edit is a separate operation requiring its own authorization.

## What to keep from the proposals

The [Granite plan](raw_outputs/granite/proposal.txt) decomposes goals and keeps a failure log. Let the planner replan pure computations without automatically repeating effects. [OLMo's trace](raw_outputs/olmo2/proposal.txt) and [SmolLM's revocation history](raw_outputs/smollm2/proposal.txt) motivate separate timelines for facts and permissions. [Ministral](raw_outputs/ministral/proposal.txt) suggests time-bounded cache entries and retry identities. Cache expiry must never erase an unresolved intent. [Qwen](raw_outputs/qwen3/proposal.txt) suggests permuting tool order. Use that test for independent observations while keeping causal prerequisites fixed. [Phi's predictor](raw_outputs/phi4/proposal.txt) could rank lookups by expected latency. Only verified observations can settle an intent.

On a 16 GiB laptop, use one shared model, one coordinator and a small number of bounded read workers. Rehydrate a limited working set from SQLite, keep the rest on disk, and start with one active write per provider scope. Before increasing concurrency, measure peak resident memory, queue age and lookup latency. The experiment measures model responses. It supplies no throughput or memory guarantee for this combined architecture.

## Verification and rollout

Run `python3 -B experiment/replay.py -v` from this directory. The two database files are independent. Interruptions after the provider commits and before local commit are injected with exceptions. Closing the connection rolls back the unfinished local transaction. Every later operation opens a fresh connection. The control with two different keys creates two effects. Reusing the same key through repeated lost acknowledgements produces one effect and one local receipt.

The fixture deliberately holds one local transaction during a synchronous simulated call. In a live adapter, use short transactions before and after network I/O, verify a fencing token at the provider if supported, and reconcile any dispatch whose result is uncertain. The fixture assumes a known approval snapshot, a toy payload digest, one local writer and a provider honoring its key. It does not simulate an OS power cut, live authorization races, cryptographic receipt verification or failures within a real supplier.

For the first implementation, shadow the decision gate on recorded, redacted events. Count duplicate effects, writes after withdrawal, successes recorded without evidence, and avoidable holds separately. Require zero of the first three on injected traces. Also require progress on a valid retry with deduplication, so an implementation that always freezes cannot pass. Test the first adapter against a disposable provider with delayed and reordered receipts, two contending workers and a real process restart before enabling writes. If checks fail, disable new writes and preserve unresolved records for reconciliation.
