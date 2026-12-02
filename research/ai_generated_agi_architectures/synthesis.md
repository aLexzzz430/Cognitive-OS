# An implementation for the next dispatch decision

Start with one archive queue and one scan slot. The planner may nominate the permitted box with the earliest deadline. A human operator approves physical scanning. Three records suffice for the first milestone.

| Record | Fields | Purpose |
| --- | --- | --- |
| Observation | `event_id, box_id, field, old_value, new_value, actor, logical_revision` | Distinguish who changed a deadline or permission from who last saw the catalogue. |
| Proposal | `proposal_id, box_id, queue_revision, deadline, permission_revision` | Reconstruct the information a worker used to pick the next box. |
| Completion | `scan_id, proposal_id, operator_id, scanned_at, approved_revision` | Preserve what actually happened. Corrections can refer to this record afterward. |

An edit installs a new revision. If the chosen box loses permission or its deadline changes, recompute the choice. If a different permitted box acquires an earlier `(deadline, box_id)` than the chosen one, recompute as well. An annotation about shelf condition can be logged without changing this ordering. A worker that missed a sequence number reloads a snapshot instead of guessing which fields changed. At the operator handoff, recheck permission against the authoritative revision and record the approval with the completion. A production implementation also needs an atomic claim on the scan slot.

Suppose A is due at 4 and B at 5. A worker prepares A. B is then corrected to 1. A is still permitted, its own record did not change, and choosing A would miss the new ordering. The worker now proposes B. If B has already been scanned when a later correction arrives, preserve its completion and append the correction with the time it became known. Future estimates may learn from the corrected record. Historical replay can still recover what the operator knew when the scan occurred.

In Cognitive-OS, `planner/plan_reviser.py` already has an `ASSUMPTION_INVALIDATED` trigger. An archive adapter could translate the three dispatch-relevant changes into that existing trigger, persist the proposal revision alongside its evidence, and leave the human approval in the action path. A first milestone would replay the same event stream across a restart and require the same proposed box and one completion per signed-off scan. The portable experiment below covers the single-edit choice only. [Plan reviser](../../planner/plan_reviser.py)

## Experiment

Assign distinct deadlines 4, 5, 6 and 7 to boxes A–D in all 24 possible orders. After planning the first slot, edit one of four boxes. Set the deadline to 1, set it to 12, withdraw permission, or edit an unrelated note. This gives 384 equally weighted cases. The reference independently picks the earliest currently permitted box, breaking ties by ID.

| Decision policy | Correct dispatches | Selections after withdrawal | Full priority rescans triggered |
| --- | ---: | ---: | ---: |
| FIFO with a permission check | 104 / 384 | 0 | 0 |
| Use the saved choice | 264 / 384 | 24 | 0 |
| Recheck only the chosen box | 312 / 384 | 0 | 72 |
| Compare the changed box against the chosen one | 384 / 384 | 0 | 144 |
| Replan on every revision | 384 / 384 | 0 | 384 |

The changed-box comparison saved 240 full priority rescans relative to unconditional replanning on these inputs. A rescan is a policy decision counter. The harness computes the oracle for scoring and makes no wall-clock performance claim. The restricted sample has one slot, one delivered edit, initially valid permissions and fixed job lengths. Multiple workers acquiring a physical scanner, delayed event delivery and unequal scan durations need separate tests. [Executable experiment](archive_probe.py) · [Regression tests](test_archive_probe.py)

A useful follow-up would replay an actual archive arrival distribution and measure operator waiting time, overdue jobs, stale proposals and database reads per dispatch. The simpler FIFO alternative should win on operational overhead when all jobs have the same urgency and the catalogue never changes.
