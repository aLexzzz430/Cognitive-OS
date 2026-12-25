# Make the world harder to edit than the plan

The following is a proposed experiment. Only the small admission check in [replay.py](replay.py) has been implemented here.

## An incident that separates the designs

At tick 0, the only parcel must reach D from A by tick 4. A–B–D costs 1 + 1. A–C–D costs 2 + 2. Links are directed. A planner caches ABD at revision 1. Before dispatch, A→B closes at revision 2.

1. Qwen's clock restriction still permits reading an obsolete route. OLMo's cache makes this failure possible even after a durable update. Reject revision 1.
2. A planner could simply relabel ABD as revision 2. Check every edge against the simulator's current snapshot. Reject ABD even with a fresh label.
3. ACD costs four and just meets the deadline. Admit it. Replay with only three ticks remaining and report infeasible. A controller that could remove the obstacle, as suggested by SmolLM, could appear to succeed by changing the experiment.

Run `python replay.py -v` here. The four tests include both candidate paths under every single-link closure. They exercise a pure predicate, without scheduling, learning or a running Cognitive-OS instance.

## Minimal vertical slice

- **Simulator owns facts.** One event stream per scenario. Each event has a sequence, tick, affected directed edge, new status and observation source. A sequence gap forces a fresh snapshot. Only fixtures can inject closures. Advance the revision on clock, vehicle, parcel or edge changes. Unknown edges are unavailable.
- **Planner owns suggestions.** Read a snapshot and propose a vehicle, ordered parcel IDs, path, predicted arrival ticks and revision. Start with a single planner. For a day of deliveries, insert each remaining parcel in deadline order at the lowest added travel cost, recomputing shortest open paths between stops. Break ties by ID. Keep completed stops immutable.
- **Verifier owns admission.** Recompute times, capacity, endpoints and exactly-once parcel coverage from simulator data. In an atomic simulator step compare revisions again before moving one edge. A changed revision triggers replanning. After two failed revisions return a structured hold with parcel IDs and reason. Never count a hold as a completed delivery. A forecast cannot reopen a closed link.
- **Memory owns estimates.** Persist an append-only episode record with snapshot ID, proposed and realized transitions, verdict and policy version. Key the disposable route cache by revision, vehicle and remaining parcel set. Expire at revision change. Keep historical closure counts per edge and time bucket separately. An unseen edge has no learned penalty.
- **Learning runs in shadow.** For each observed edge update closed and total counts once per independent observation. Add a tunable travel penalty proportional to the observed closure rate. Compare frozen and candidate parameters on identical recorded scenarios. Promote by changing the active version only after passing the gate below. Roll back that pointer on regression. Never undo observed closures when undoing a policy update.

## Integration hypothesis

Compare the admission record with the authority fields in [verifier_runtime.py](../../core/orchestration/verifier_runtime.py). Keep a simulator hold separate from a policy rejection. The former may be caused solely by a newer observation. For an admitted step, map its action, predicted transition, actual transition and verifier feedback to a fixture for [update_hypothesis_posteriors](../../core/reasoning/posterior_update.py). A rejected suggestion has no observed movement and should not be logged as a failed traversal. Validate the mapping offline before adding an adapter.

## What would change the design?

Predeclare 100 held-out seeds with 20 stops and two vehicles each. Replay identical exogenous closure schedules for every policy. Split by road layout before fitting. Include impossible deadlines and burst closures between proposal and execution. Use a tiny exhaustive solver on four-stop instances to check the heuristic's feasibility labels.

1. Compare with the same insertion heuristic and fresh shortest paths, no learned penalty or cache. Also record Granite's closure-blind control to illustrate how a fast invalid route can win a latency-only benchmark.
2. Require zero illegal moves and zero duplicate deliveries. Report holds, on-time fraction over **all** requested parcels, p95 replanning time and paired differences by seed. Report impossible days separately.
3. Keep learning only if the lower bound of a paired 95% bootstrap interval on the on-time improvement exceeds zero and p95 latency rises at most 10%. Otherwise revert. Test the cache and a second proposer independently under the same limits.
4. Finally transfer the unchanged admission interface to a machine-outage simulator. Replace edges with machine slots and parcels with dependent operations. If the verifier requires routing-specific knowledge outside its domain adapter, narrow the generality claim.

These are proposed decision rules. No benchmark scores or general intelligence claims follow from the text comparison.
