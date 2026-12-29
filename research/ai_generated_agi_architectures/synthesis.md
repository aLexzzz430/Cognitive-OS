# A receipt for each check, approval for one revision

Suppose the same three pictures move from frames 48–50 to frames 72–74. A color check on those pictures can survive. A certificate about absolute caption timing no longer covers the new cut. A human who approved the first cut has yet to see the second one.

That example separates three questions a general agent needs to answer. What happened? Which claims still hold? Who may act now?

## Proposed design for Con OS

Keep Qwen's distinction between world snapshots and plans, Granite's change classification, Phi's separate visual and timing workers and Ministral's persistent work queue. Give the model a narrower role than those proposals suggest. It proposes what to inspect next. A deterministic verifier decides whether the existing evidence still applies.

| Record | Minimum contents | Lifetime |
|---|---|---|
| Snapshot | Project, immutable revision, parent, ordered references to inputs and their units | New record per edit |
| Check definition | Kind, typed dependencies, normalization version, policy and tool version | Invalidate affected checks on change |
| Receipt | Definition, complete canonical input projection, pass/fail, evidence reference and source revision | Reusable across revisions within the same project if still valid |
| Work item | Revision, check, projection, worker lease, attempt and result | Expire on lease loss or superseding edit |
| Action approval | Revision, action, destination, approver, expiry and revocation status | Never carried forward to a new revision |

An example projection is `(ordered decoded frames, visual policy)`. The timing projection uses `(speech interval, caption interval, timebase, timing policy)`. In a real adapter, include rendering settings that affect the checked frames, such as a subtitle burn-in. The two checks in this demonstration assume separate tracks. A visually embedded subtitle would change the dependency graph.

## Resume protocol

1. Read the current revision and rebuild pending work from durable records. Resolve the current verifier and policy first. A user edit that happened during downtime can invalidate the old plan.
2. For each required check, project the current typed inputs. Missing dependency, absent receipt, failed outcome, unsupported version or conflicting results means recheck or escalate. An approximate match can guide retrieval only.
3. Dispatch independent misses to workers. Each result carries its starting revision and lease. A late result for revision A can enter A's history. It cannot mark B complete. Where a contract explicitly permits reuse, B can independently cite A's result after validation.
4. Persist a new decision with the source evidence reference and why the projection matched. Never change an earlier pass to fit a correction. Use corrections as regression fixtures and adjust the order of future checks only.
5. When all required checks pass, ask for approval of the exact export. At dispatch compare revision, destination and current approval in one conditional transition. If the producer accepts idempotency keys, use one per approved action. On an ambiguous external outcome, reconcile before attempting another export.

## Smallest repository change worth trying

Start in shadow mode. Log what could be reused while continuing to run every check. Compare that prediction with what the full checker saw. No authority changes are needed to gather this evidence.

- [FormalEvidenceLedger.record](../../core/runtime/evidence_ledger.py#L558-L580) assigns a creation time before deriving a default record ID. Two checks of the same inputs can therefore yield different event identities. Store a separate input projection for retrieval. The [compact context](../../core/runtime/evidence_ledger.py#L277-L301) limits source references and is unsuitable as the full equality witness.
- At [stage 5](../../core/orchestration/stage5_evidence_commit_runtime.py#L83-L153), preserve the link to prior evidence and append the decision for the new revision. A surfaced reference by itself says where the record is. Its applicability depends on the contract.
- Consult [effective verifier authority](../../core/orchestration/verifier_runtime.py#L116-L137) on resume. Route missing authority or conflicting evidence to [WAITING_HUMAN](../../docs/runtime-modes.md). Add a diagnostic event through [EventJournal.append](../../core/runtime/event_journal.py#L30-L48) for each reuse decision.

The replay implements the projection comparison, cold read and negative controls. The proposed queue, approval checks and runtime integration above are future experiments. None of the eight models executed an export.

## Where it breaks

For a build agent, a test result might depend on the compiler and target as well as the source tree. Leave out the compiler and perfect equality on the remaining fields will silently return stale results. In the video replay, dropping the visual policy from the picture key would miss all 16 combinations where only that policy changed among picture inputs. The other four flags can vary independently.

Before enabling reuse, mutate one declared input at a time, test undeclared inputs by sampling fresh executions, and simulate a late worker and an approval revoked mid-run. Track stale passes separately from needless rechecks. One stale pass should disable that check's reuse pending review. Whether saving the check pays for computing its projection is an empirical question. If both operations require a full decode, retaining an opportunistic key during ingest may matter more than making lookup faster.
