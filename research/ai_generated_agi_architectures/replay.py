"""Reopen the repository's EventLog and explain a decision after a correction.

Run from the checkout with Python 3.10+. No model, VM, real timetable or service.
All "accepted" records here are synthetic inputs, not formal memory commits.
"""
from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# The memory package also imports POSIX resource through the evolution stack.
# Load the checkout's unmodified event log alone so the replay runs on Windows.
EventLog = run_path(str(ROOT / "modules/memory/event_log.py"))["EventLog"]


def platform(events, hour, *, by_arrival=False):
    """Return (platform, sorted supporting event IDs) or an explicit non-answer."""
    candidates = [
        (e["data"]["revision"], e["data"]["platform"], e["event_id"])
        for e in events
        if e["event_type"] == "demo.notice"
        and e["data"]["route"] == "R"
        and e["data"]["start"] <= hour < e["data"]["end"]
    ]
    if not candidates:
        return "UNKNOWN", ()
    revision = max(c[0] for c in candidates)
    best = candidates[-1:] if by_arrival else [c for c in candidates if c[0] == revision]
    values = {c[1] for c in best}
    value = next(iter(values)) if len(values) == 1 else "CONFLICT"
    return value, tuple(sorted(c[2] for c in best))


def views(events):
    """Locate the last event the planner saw, not the last one before its save."""
    receipts = [i for i, e in enumerate(events) if e["event_type"] == "demo.plan"]
    if len(receipts) != 1:
        raise ValueError("expected one decision receipt")
    saved = receipts[0]
    read_id = events[saved]["data"]["read_through"]
    hits = [i for i, e in enumerate(events) if e["event_id"] == read_id]
    if len(hits) != 1 or hits[0] >= saved:
        raise ValueError("missing, ambiguous or future read boundary")
    return events[:hits[0] + 1], events[:saved]


def write_case(path, order, read, save, first, changed):
    """Three arrivals and a single worker handoff, all within episode 1, tick 1."""
    log = EventLog(str(path))

    def put(kind, **data):
        return log.append(dict(event_type="demo." + kind, episode=1, tick=1, data=data))

    ids = [put("begin")]
    for n in range(4):
        if n == save:
            put("plan", read_through=ids[read])
        if n < 3:
            v = order[n]
            ids.append(put("notice", route="R", revision=v,
                           start=11 if v == 3 else 10, end=12 if v == 3 else 13,
                           platform=changed if v == 3 else first))
    log.flush()
    return dict(zip(order, ids[1:]))


def expected(known, hour, first, changed, ids):
    """Independent truth table for the fixture, without querying the log."""
    if hour == 11 and 3 in known:
        return changed, (ids[3],)
    if hour in (10, 11, 12):
        for v in (2, 1):
            if v in known:
                return first, (ids[v],)
    return "UNKNOWN", ()


def run():
    # Each mode accumulates wrong answers and wrong (answer, supporting IDs) pairs.
    errors = {mode: [0, 0] for mode in ("whole tick", "at save", "last arrival", "at read")}
    cases = queries = changed_answers = 0
    with TemporaryDirectory() as tmp:
        for first, changed in (("A", "B"), ("B", "A")):
            for order in permutations((1, 2, 3)):
                for read in range(4):
                    for save in range(read, 4):
                        cases += 1
                        path = Path(tmp) / f"{cases}.jsonl"
                        ids = write_case(path, order, read, save, first, changed)
                        events = EventLog(str(path)).replay_episode(1)
                        if len(events) != 5:
                            raise ValueError("incomplete test log")
                        at_read, at_save = views(events)
                        for hour in range(9, 14):
                            queries += 1
                            old = expected(order[:read], hour, first, changed, ids)
                            now = expected(order, hour, first, changed, ids)
                            if platform(events, hour) != now:
                                raise AssertionError("incorrect current view")
                            changed_answers += old[0] != now[0]
                            found = {
                                "whole tick": platform(events, hour),
                                "at save": platform(at_save, hour),
                                "last arrival": platform(at_read, hour, by_arrival=True),
                                "at read": platform(at_read, hour),
                            }
                            for mode, value in found.items():
                                errors[mode][0] += value[0] != old[0]
                                errors[mode][1] += value != old
    print(f"{cases} reopened logs, {queries} historical queries, {changed_answers} changed answers")
    print("mode              wrong platform    wrong platform or evidence")
    for mode, (wrong, evidence) in errors.items():
        print(f"{mode:15} {wrong:16} {evidence:29}")
    if errors["at read"] != [0, 0]:
        raise AssertionError("read boundary no longer reproduces the historical evidence")
    return errors


if __name__ == "__main__":
    run()
