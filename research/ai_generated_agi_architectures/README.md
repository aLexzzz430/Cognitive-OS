# Who may retry a reservation after a crash?

A research packet for [Cognitive-OS issue #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5).

Two workers want the same reservation. The tool commits, its reply disappears, permission is revoked and the coordinator crashes. A replica says the reservation does not exist. What should the system do?

**Keep the effect unknown and the permission revoked.** A new coordinator may reconstruct local state and validate evidence it already holds. It cannot infer permission to query, retry or cancel from a negative replica read. The tool's actual outcome is known to the experimenter, but the recovering system cannot observe it directly.

## Reading guide

- [Summary](summary.md) compares what the proposals actually specify. [Comparison table](comparison.csv) covers the eleven requested dimensions and a restart verdict.
- [Synthesis](synthesis.md) maps the combined design to the repository's environment types and explains a counterexample to relying on local history.
- [Common prompt](prompts.md), [raw proposals](raw_outputs/) and [collection records](sources.md) let readers check interpretations against the original answers. Each CSV key is the file stem in raw_outputs.
- [Replay](replay.py) is an offline experiment. Run `python3 replay.py` from this directory with assertions enabled. It requires only the standard library and makes no network calls.

## Method and scope

Eight systems (seven local MLX models and one contextual Codex contribution) were asked to propose an architecture for the same failure trace. We retained short, incomplete and contradictory answers and recorded missing mechanisms as gaps. A recommendation to add access control alone does not specify whether a revoked worker may read. Likewise, a local write-ahead record proves intent, while a tool-side receipt can prove a result.

Codex prepared the editorial comparison and contributed one contextual answer. See the collection log for that dependency. This exercise examines a narrow design question about agency and recovery. It does not test general intelligence, deploy an adapter or measure model accuracy.

## A result to reproduce

Over 1,440 schedules the proposed gate issues no duplicate reservations and no calls after revocation. It also leaves 600 outcomes unknown. Accepting a stale negative as permission to try again creates 48 double commits. Restoring old permission after a crash produces calls after revocation in 240 schedules. These counts describe the code in this packet, not observed incidents.
