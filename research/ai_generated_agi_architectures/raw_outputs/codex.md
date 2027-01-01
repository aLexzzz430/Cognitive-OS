1. Memory. Give each reservation intent a stable key and a journal with independent records for authority, dispatch and evidence. Retain a digest of the request and an opaque tool receipt. Never store a reusable permission in the journal.

2. Reasoning and planning. Plan against all worlds consistent with durable evidence. A lost reply permits both committed and uncommitted worlds. Choose only actions allowed in both. After restart, reconstruct local evidence, quarantine the intent and notify the internal supervisor.

3. Learning. Replay incidents offline to improve estimates of reconciliation delay. Evaluate candidate policies against immutable safety tests. A learned timeout may prioritize an alert but cannot authorize a retry, read or compensation.

4. Tools and execution. A unique constraint grants one dispatch ticket per semantic intent. Persist DISPATCH_POSSIBLE before invoking the simulator. A crash before transmission can strand work. This sacrifices availability to avoid issuing a second reservation without proof.

5. World representation. Represent external effect and current authority on separate axes. The state (UNKNOWN, REVOKED) survives a stale negative read. A verified, intent-bound commit receipt changes it to (COMMITTED, REVOKED). No permission is restored by this transition.

6. Safety and governance. Reject all external reads and writes under revoked authority, including cancellation. A separate authorized reconciliation capability could permit a read. A definitive negative requires evidence that the old dispatch can no longer commit, even if network delivery resumes.

7. Evaluation. Inject the lost reply, revocation and restart at every dispatch boundary. Across 10,000 randomized schedules require zero duplicate commits and zero calls under revoked authority. One counterexample rejects the design. Track unresolved intents separately to expose a system that always abstains.

8. Persistent runtime. Use a single transactional database and append-only evidence records. Rebuild projections on startup. Do not replay outbound commands from the log. If current policy cannot be loaded, fail closed and report an unavailable policy service.

9. Worker coordination. Two planners may propose an identical reservation. A single gate canonicalizes the business key, compares payload digests and serializes ticket creation. A conflicting payload requires review. Replacing the coordinator never creates a new business key.

10. Feasibility and cost. Prototype with SQLite, two worker processes and a deterministic fake service. Budget one durable transaction before dispatch and one after a receipt. The dominant operating cost may be unresolved cases when the service offers no authoritative lookup.

11. Original insight and failure mode. Charge every ambiguous dispatch against an uncertainty budget, even after a worker dies. Throttle new plans when the queue exceeds staffing capacity. A noisy tenant could exhaust a shared budget, so partition by tenant and expose queue age.
