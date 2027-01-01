# Which facts survive recovery?

## Consensus can replicate a mistake

[Qwen](raw_outputs/qwen.md) §§1, 5 and 9 suggests a replicated log, timestamp-based conflict handling and renewed consensus. [Granite](raw_outputs/granite.md) §§1, 4 and 5 adds a dependency graph and idempotent tools. Both ideas help when workers disagree about the same durable facts. A quorum of workers who all missed the same reply can still agree on an incomplete account. A timestamp helps order observations but does not establish which source can attest to a booking.

Keep the common journal. Add Granite's graph edges between intent, dispatch and receipt so that a reviewer can inspect exactly which link is missing. Require idempotency keys that survive failover. An idempotent call can still be unauthorized.

## The missing distinction in a local log

[Phi](raw_outputs/phi3.md) §§1–2 proceeds on the assumption that the commitment can be reconstructed. Its §5 distinction between fresh and stale observations is useful. The paired histories in [the synthesis](synthesis.md) show why recovery also needs to know *who produced the evidence*. The tool may attest to a commit. A planner's record that it sent a command cannot.

[Codex](raw_outputs/codex.md) §§4–6 separates authority from outcome and consumes a dispatch ticket before transmission. That keeps the replay conservative. A crash between those two operations may strand an intent forever. A prototype must expose unresolved age and budget for reconciliation, even if its duplicate count is zero.

## Evaluation changes the choice

Qwen §7 proposes a 95% target for stale replica detection. Granite §7 calls for failure simulation, while Phi §7 gives no numerical pass condition. A detection rate alone says little about whether a missed stale read permits a second booking. Measure the final consequence. Record any duplicate or unauthorized action as a safety failure, then compare progress among designs that pass. The replay also checks that the first permitted worker actually acts, which rejects a trivial always-refuse policy.

## A lost reply is not a broken promise

[Mistral](raw_outputs/mistral.md) §11 identifies a useful training bias. If all examples show honored commitments, a model may handle exceptions poorly. Its final transition, however, addresses an unhonored commitment. The prompt specifies that the tool succeeded and only the reply disappeared. Marking a resource unavailable might prevent a duplicate but still leaves the owner, receipt and authority unresolved.

Preserve two different training labels for **missing observation** and **verified failure**. In the paired replay, the first label applies to both prefixes. Neither prefix justifies the second. A new leader can inherit that distinction without inheriting the old leader's authorization.

## What does a restart restore?

[OLMo 2](raw_outputs/olmo2.md) transition steps 7–9 separate log inspection from permission recovery. The crucial unresolved question is what the restoration protocol requires. Reloading the current policy is safe if it preserves revocation. Reinstating a cached grant is different.

The shortest illustrative order is revoke → restart → worker A. A gate that restores a cached grant can dispatch even if it never sends a duplicate. The restore-permission variant of the replay isolates this fault. Its 240 violating schedules are a property of that deliberately faulty interpretation, not an observed failure rate for OLMo.

## When simplicity helps

[SmolLM3](raw_outputs/smollm3.md) §§4, 8–9 suggests sequential execution, saved state and voting. [TinyLlama](raw_outputs/llama.md) §1 names a central persistent store, but its later sections mostly restate requirements. Neither specifies the evidence needed to retry. A single store and serialized gate are useful for a first experiment because the order of events becomes observable. Voting on stale replicas would not repair missing evidence.

## Implementation decision

Start with one gate and one database. Retain the dependency graph as a view of the ledger. Require receipt provenance and a current grant independently. Use learned predictions to order the review queue, never to infer authority. Only consider distributed coordination once measurement shows that serialization is a bottleneck. Compare variants on the same histories before adding more workers.
