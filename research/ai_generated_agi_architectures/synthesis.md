# Recover the evidence before repeating the work

## Decision

Keep a typed result through the JSON gateway. A model can suggest how to recover. A small, deterministic check should own the decision to commit evidence or permit another action. The motivating counterexample is an empty inventory query and a lost response. Both can reach an application as `{}`. Only the inventory query may justify clearing a previously known inventory.

## What the designs contribute

| Proposal | Idea to keep | Engineering constraint |
|---|---|---|
| [Qwen](raw_outputs/qwen3.5.json) | Separate facts from hypotheses and test each rule with a counterexample | Preserve the last verified value when evidence is missing. A fresh, valid empty value must still replace it. |
| [Llama](raw_outputs/llama3.2.json) | Backoff and versioned snapshots | A repeated null proves nothing. Persist a retry counter across restarts and require independent proof before repeating a possible write. |
| [Gemma](raw_outputs/gemma3.json) | Change data sources under review | Record who authorized the switch and which evidence it replaces. The fallback must have the same schema and authorized data scope. |
| [SmolLM2](raw_outputs/smollm2.json) | A task can have intact memory and still miss its goal | Separate the last checkpoint from the last verified outcome. |

## One change to test first

The [native client](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/modules/llm/ollama_client.py#L190-L211) returns a dictionary after normalization. The [adapter](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/modules/llm/json_adaptor.py#L179-L196) already has the missing success bit. The [gateway](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/modules/llm/gateway.py#L174-L232) accepts any dictionary from a native JSON client. Its text path inspects the normalization status.

Expose an optional result-returning method on the native client. Keep the dictionary method for direct consumers. Route parser failures through the configured format-error path. A valid empty object passes the parser. Task-specific validation still decides whether the object satisfies its contract. Neither a nonempty string nor a truthy dictionary is a sufficient gate. Verify wrapped clients separately before making any default routing change.

## Proposed persistent record

| Field | Owner | Invariant |
|---|---|---|
| task_id, request_id, attempt, input_revision | Supervisor | Unique per logical attempt, even when the process restarts |
| provider_digest, contract_revision, payload_digest | Adapter | Tie the result to the input and model that produced it |
| parse_ok, parse_error, schema_ok | Validator | The parser and task schema answer separate questions |
| permission_revision, effect_key, receipt_state | Executor | An outstanding effect keeps the same identity across retries |
| decision, reason, prior_verified_id | Journal | A hold preserves the previous verified fact |

Store only metadata and a reference to authorized evidence in the journal. Keep any payload in a store with the task's own access controls. Do not log private model instructions or intermediate reasoning.

## Restart example

1. A worker starts a read at input revision 17. It records attempt 1 before dispatch.
2. The provider signals completion with a blank final answer. Preserve the failure and the prior verified record. An authorized pure read may consume one retry.
3. The worker restarts. A second worker sees the charged attempt in the same journal. It cannot reset the budget by opening a new process.
4. A valid `{}` arrives. A contract allowing empty mappings admits it. A contract requiring numeric `n` rejects it. The value `{"n":0}` passes the latter.
5. Recheck the input and permission revisions in the commit transaction. If either changed, hold the proposal. A write of unknown outcome goes to receipt reconciliation, subject to current authority. Never replay it on the strength of a model recommendation.

## Deployment gates

1. Compare native and text routes with identical fixtures. Preserve both valid controls and require one configured fallback per rejected read. Verify that an absent or malformed spare produces a diagnostic.
2. Add a schema gate and run read-only shadow comparisons. Count wrong saves, wrong retries, unnecessary holds, accepted valid controls and additional provider calls. A policy that holds everything fails the valid controls.
3. Exercise crash points immediately before dispatch, after a remote effect, after validation and during a competing commit. Require a single admitted fact per revision and no repeated uncertain write. A local journal alone cannot guarantee remote deduplication.
4. Update per-route reliability estimates only after independent adjudication. Keep proposed policy changes offline until a held-out set with alternate menus, paraphrases and real task traces improves both error rates and throughput.

## A minimal restart check

Run `python3 -B recovery.py`. The [SQLite fixture](recovery.py) charges one retry and closes the connection. On reopening, the same attempt returns the previous decision with a false fresh-event flag. A new failed read cannot spend the same retry again. The previous fact survives invalid output. An explicitly permitted empty object and then numeric zero both replace the fact. Revocation blocks the later update.

This test assumes a stable attempt ID per logical event. It exercises persistence across a database close and reopen in one process. It does not kill a process mid-transaction, perform a remote action or bind a permission revision atomically to an external service. The receipt, live deployment, concurrent-worker tests and learning policy remain proposals.
