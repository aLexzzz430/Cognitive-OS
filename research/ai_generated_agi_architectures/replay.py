"""Reference decisions and an optional probe of Cognitive-OS failure memory.

All events refer to the same read-only job type. Revision numbers and
attempt IDs are synthetic. This module never runs a tool or changes a policy.
"""

from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations, product
from pathlib import Path
import re
from tempfile import TemporaryDirectory

ALPHABET = ("p1:a", "p1:b", "p1:ok", "p2:a", "p2:b", "p2:ok", "backup:ok")


def decide(case, *, count_deliveries=False, reset_on_backup=False, ignore_revision=False):
    """Replay oldest first. The optional switches each remove one safeguard."""
    if case["input"] == "invalid":
        return "H"
    seen = set()
    failures = 0
    for event in case["events"]:
        tool, outcome = event.split(":")
        if tool == "backup":
            if reset_on_backup:
                failures = 0
            continue
        if not ignore_revision and tool != f"p{case['current']}":
            continue
        if outcome == "ok":
            failures = 0
        elif count_deliveries or event not in seen:
            seen.add(event)
            failures += 1
    if failures < 2:
        return "P"
    return "B" if case["backup"] == "available" else "H"


def reverse_oracle(case):
    """Independent calculation: deduplicate before scanning from the right."""
    if case["input"] == "invalid":
        return "H"
    current = f"p{case['current']}:"
    unique = {}
    for index, event in enumerate(case["events"]):
        if event.startswith(current):
            key = index if event.endswith(":ok") else event
            unique.setdefault(key, event)
    since_success = 0
    for event in reversed(list(unique.values())):
        if event.endswith(":ok"):
            break
        since_success += 1
    if since_success >= 2:
        return {"available": "B", "unavailable": "H"}[case["backup"]]
    return "P"


def check_short_histories():
    """Enumerate the full toy alphabet including replay across a success."""
    counts = Counter()
    for length in range(5):
        for events in product(ALPHABET, repeat=length):
            for rev, status, fallback in product(
                (1, 2), ("valid", "invalid"), ("available", "unavailable")
            ):
                case = dict(current=rev, events=events, input=status, backup=fallback)
                action = decide(case)
                if action != reverse_oracle(case):
                    raise ValueError(f"Reference implementations disagree: {case!r}")
                counts[action] += 1
    return counts


def compression_errors():
    """Minimum lookup errors now and after revealing one more event.

    Keep revision 1, valid input and an available backup fixed. A lookup sees
    only the saved projection and the suffix, even if the prefix was longer.
    For each such key, the most frequent correct label minimizes mistakes.
    """
    groups = {key: [defaultdict(Counter), defaultdict(Counter)]
              for key in ("ever_failed", "count", "active_ids", "count_and_seen_ids")}
    for length in range(4):
        for prefix in product(ALPHABET, repeat=length):
            seen, active = set(), set()
            for event in prefix:
                if event == "p1:ok":
                    active.clear()
                elif event in ("p1:a", "p1:b") and event not in seen:
                    seen.add(event)
                    active.add(event)
            states = {
                "ever_failed": bool(seen),
                "count": len(active),
                "active_ids": frozenset(active),
                "count_and_seen_ids": (len(active), frozenset(seen)),
            }
            for suffix in [()] + [(event,) for event in ALPHABET]:
                case = dict(current=1, input="valid", backup="available", events=prefix + suffix)
                label = reverse_oracle(case)
                for name, state in states.items():
                    groups[name][len(suffix)][state, suffix][label] += 1
    return {
        name: [sum(sum(c.values()) - max(c.values()) for c in table.values()) for table in pair]
        for name, pair in groups.items()
    }


def duplicate_schedules():
    """Two workers, each checking once and later committing if admitted."""
    duplicates = {}
    for policy in ("per_worker", "shared_lookup", "atomic_claim"):
        failures = []
        for a_slots in combinations(range(4), 2):
            order = "".join("A" if i in a_slots else "B" for i in range(4))
            admitted = {}
            commits = []
            for worker in order:
                if worker not in admitted:
                    if policy == "per_worker":
                        admitted[worker] = worker not in commits
                    elif policy == "shared_lookup":
                        admitted[worker] = not commits
                    else:
                        # The winning claim survives completion.
                        admitted[worker] = not any(admitted.values())
                elif admitted[worker]:
                    commits.append(worker)
            if not commits:
                raise ValueError(f"No progress in {order} under {policy}")
            if len(commits) > 1:
                failures.append(order)
        duplicates[policy] = failures
    return duplicates


def recover(deliveries, expected_count):
    """Fixture guard: an independent producer reports the final sequence number."""
    # Only the two timeout traces use this adapter. A missing prefix, suffix
    # or interior observation makes a retry ambiguous. Never infer health.
    if type(expected_count) is not int or expected_count < 1:
        return "H"
    events = {}
    for data in deliveries:
        if not isinstance(data, dict):
            return "H"
        index, attempt = data.get("sequence"), data.get("attempt")
        if type(index) is not int or not (1 <= index <= expected_count) or index in events:
            return "H"
        if not isinstance(attempt, str) or not re.fullmatch("[a-z]", attempt):
            return "H"
        events[index] = f"p1:{attempt}"
    if len(events) != expected_count:
        return "H"
    return decide(dict(current=1, input="valid", backup="available",
                       events=[events[i] for i in sorted(events)]))


def probe_runtime():
    """Compare the durable failure summaries for two histories of a single run."""
    from core.orchestration.execution_control import ApprovalPolicy, ToolCapabilityRegistry
    from core.runtime.failure_learning import (
        failure_hash,
        failure_objects_to_behavior_rules,
        normalize_failure_learning_object,
    )
    from core.runtime.state_store import RuntimeStateStore

    def failure(attempt):
        return normalize_failure_learning_object(
            failure_mode="index_timeout",
            title="Primary indexer timed out",
            summary="Read exceeded its deadline",
            violated_assumption="The indexer responds within the deadline",
            failed_action={"tool": "primary", "revision": 1, "attempt_id": attempt},
            evidence_refs=[f"fixture/{attempt}"],
            retrieval_tags=["index"],
            source_run_id="fixture-run",
            confidence=0.8,
        )

    def store_and_reopen(attempts):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.sqlite3"
            with closing(RuntimeStateStore(path)) as store:
                store.create_run("Read the local index", run_id="fixture-run")
                for i, attempt in enumerate(attempts, 1):
                    obj = failure(attempt)
                    # This is a proposed observation format, not an assumption
                    # about what other callers already write.
                    store.append_event(
                        run_id="fixture-run",
                        event_type="fixture.index_timeout",
                        event_id=f"delivery-{i}",
                        payload={"sequence": i, "attempt": attempt},
                    )
                    store.record_failure_learning_object(
                        task_family="fixture-index",
                        failure_mode=obj["failure_mode"],
                        failure_object=obj,
                        source_run_id=obj["source_run_id"],
                        confidence=obj["confidence"],
                        failure_id=f"failure-{attempt}",
                    )
            with closing(RuntimeStateStore(path)) as store:
                rows = store.list_failure_learning_objects(task_family="fixture-index")

                def read_decision():
                    events = store.list_events("fixture-run")
                    return recover([item["payload"] for item in events], len(attempts))

                complete = read_decision()
                store.prune_events(max_events_per_run=1)
                incomplete = read_decision()
        return [
            {k: v for k, v in row.items() if k not in ("created_at", "last_used_at")}
            for row in rows
        ], complete, incomplete

    duplicate, aa, aa_short = store_and_reopen(["a", "a"])
    separate, ab, ab_short = store_and_reopen(["a", "b"])
    # Hold the proposed B action fixed. Change only the registry entry.
    spec = {"name": "backup_index", "capability_class": "read_only",
            "side_effect_class": "none", "approval_required": False, "risk_level": "low"}
    action = {"payload": {"tool_args": {"function_name": spec["name"], "kwargs": {}}}}
    context = {"goal_ref": "goal-fixture", "task_ref": "job-index"}
    allowed = {}
    for label, registration in (
        ("unregistered", []),
        ("registered", [spec]),
        ("requires_approval", [dict(spec, approval_required=True)]),
    ):
        registry = ToolCapabilityRegistry(registration)
        decision = ApprovalPolicy().evaluate(action, registry, context=context)
        allowed[label] = decision.allowed
    return {
        "same_pattern_hash": failure_hash(failure("a")) == failure_hash(failure("b")),
        "rows_after_restart": [len(duplicate), len(separate)],
        "same_summary_without_timestamps": duplicate == separate,
        "same_behavior_rules": (
            failure_objects_to_behavior_rules(duplicate) == failure_objects_to_behavior_rules(separate)
        ),
        "retained_evidence_for_ab": [row["failure_object"]["evidence_refs"] for row in separate],
        "decisions_with_journal": [aa, ab],
        "decisions_after_pruning": [aa_short, ab_short],
        "backup_allowed_without_grant": allowed,
    }
