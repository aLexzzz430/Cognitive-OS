# A publication check that can survive a restart

## Decision boundary

A planner receives evidence IDs, proposes a candidate date and asks which independent observation is missing. A local evaluator returns the display decision, a revision number, the active origin IDs and a list of unresolved parents. Workers may search or explain the answer. Only the catalog owner can authorize an effect, and the executor must recheck the revision before a write. If the latest ledger position cannot be established, display HOLD and a recovery reason.

This separates three useful ideas from the [comparison](comparison.csv). Phi's parent index makes reverse lookup cheap. Qwen's replayable journal gives a place to recover. Ministral's withdrawn-evidence experiment becomes a regression test. Their combination, including the specific rule below, is our proposed design.

## Why the full record matters here

At the [studied revision](sources.md), [the Stage 5 ledger](../../core/runtime/evidence_ledger.py) builds entries with evidence IDs and references. Its context projection keeps only the first 20 references per record. The [commit path](../../core/orchestration/stage5_evidence_commit_runtime.py) keeps 50 recent entries in the loop and builds a compact view of 12. The [context builder](../../core/orchestration/context_builder.py) requests eight from the recent workspace view.

Run [ledger_probe.py](ledger_probe.py) to put the distinguishing original in position 21 of two synthetic entries. Both compact reference lists show the same 20 fillers. Moving that item to position 20 exposes it in each list. Each compact row retains its own distinct evidence ID and ledger hash. A second control confirms which eight of nine entries survive. This demonstrates a limit of one view. It does not demonstrate an existing incorrect publication decision.

Use compact entries as pointers. Resolve the evidence ID against the durable record and an explicit origin mapping. An arbitrary reference string cannot establish independent acquisition. If provenance was never recorded, request it or leave the item unresolved.

## Smallest implementable version

Start with one writer, one local SQLite file and a versioned side table outside the public evidence schema. The following fields are proposed additions to the experiment.

| Data | Required invariants |
| --- | --- |
| Receipt | A unique delivery ID, monotone commit position, evidence ID, candidate key, kind, optional origin ID and authorized actor. A reused delivery ID with different content blocks publication pending inspection. |
| Origin | Each acquisition has one stable ID. Rescans of a derivative must resolve to the same acquisition unless verified as independent. Only an authorized original receipt introduces support. Keep withdrawn IDs as tombstones. |
| Derivation | A child ID can reference multiple parents. Index both directions. Track missing or cyclic edges, their status and the earliest revision affected. |
| Decision | Key by candidate, policy version and committed position. Store the support set and reason with the decision, so an operator can reconstruct it. |
| Action | Use a request ID, expected revision, intended change and outcome. A retry after a timeout checks that request ID with the target before attempting the effect again. |

For one candidate, fold observed and withdrawn origin IDs separately. Count the set difference. Each copy contributes zero new IDs. Thus three reports rooted at the same scan contribute one. An inspection brings the count to two. A withdrawal leaves just the inspection. A withdrawn observation cannot be restored by an old delivery. A genuinely new inspection gets its own ID.

[policy_example.py](policy_example.py) exercises this narrow reducer with synthetic receipts, including conflicting delivery IDs and a late replay. It assumes correct identity and authorization, one claim, no contradictory dates and irrevocable withdrawals. Production needs a policy for disputed dates, bad mappings and authorized reinstatements before enabling writes. For a disputed candidate, default to a human review hold.

## Planning, recovery and learning

1. **Read.** Take a consistent snapshot of the last committed position. Workers may suggest matches across scans, but only a verified acquisition mapping qualifies. Content fingerprints can suggest duplicates. They cannot prove independent origin.
2. **Plan.** Search unresolved parents in a queue ordered by whether a result could change the decision. Track visited IDs. As an initial experimental limit stop at 32 lookups or a repeated node on the current path. Preserve the unresolved reason. Two verified, independent originals can still stand on their own under the test rule.
3. **Commit.** Append a receipt, update the derived index and invalidate affected decisions in one transaction. Queue a proposed write only after authorization. Recheck the latest revision when consuming it. If a target lacks conditional updates or request lookup, require manual reconciliation after an ambiguous timeout.
4. **Restart.** While catching up, suppress publication. Rebuild from the last consistent snapshot and replay every later committed receipt by position. Compare against a clean fold. Disagreement holds the item for inspection. A clock window can omit older events.
5. **Learn.** Capture a failed case as a new fixture. Tune retrieval order offline against lookups per resolved parent. Version and roll back the ranking separately. Replaying the same receipts under two rankings must yield the same support sets after resolution.

## Cost and rollout

A full fold is linear in receipt count. Traversing affected descendants takes time proportional to reachable nodes and edges. In the worst case one withdrawal touches the entire collection. Store the journal, origin mapping and tombstones first, then discard rebuildable summaries under pressure. Measure index size, worst fan-out, replay time and p95 lookup time on synthetic data before setting a latency target. No throughput numbers were measured here.

First run read-only beside the current runtime. Compare full replay and incremental results after a crash at every transaction boundary. Test duplicate worker deliveries, a late copy of a withdrawn original, missing parents, a cycle, promotion with a second original, and a stale pending write. Require zero false confirmations and zero missed positive controls on the paired fixtures. Measure lookup exhaustion separately. Only enable a real effect behind an explicit opt-in after review of the identity policy. Rollback disables the evaluator and drains no pending writes. Preserve its journal for diagnosis.
