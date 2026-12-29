"""Offline replay. Run with Python 3.10 or newer. No model or media required."""
import csv
import hashlib
import itertools
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
FIELDS = ("memory planning learning tools world governance evaluation "
          "persistence orchestration feasibility insight").split()
KEYS = "qwen smol olmo granite tiny phi mistral danube".split()
CASES = {"move": "RC", "replace": "CR", "rename": "RR", "policy": "CC"}


def loss(want, got):
    """Count stale reuse and wasted work independently, per certificate."""
    assert len(want) == len(got) and set(got) <= set("CR")
    pairs = list(zip(want, got))
    return pairs.count(("C", "R")), pairs.count(("R", "C"))


def edit(rename, replace, reverse, shift, caption, visual_rule, timing_rule):
    # Frame labels stand in for decoded pixels. Exact equality, no similarity.
    start = 48 + 24 * shift
    frames = ("a", "x" if replace else "b", "c")
    return dict(name="new" if rename else "old",
                frames=frames[::-1] if reverse else frames, visual=1 + visual_rule,
                speech=(start, start + 3), caption=(start, start + 3 + caption),
                fps=(24, 1), timing=1 + timing_rule)


def keys(shot):
    groups = (("frames", "visual"), ("speech", "caption", "fps", "timing"))
    for fields in groups:
        values = [shot.get(k) for k in fields]
        yield None if None in values else json.dumps(values, separators=(",", ":"))


def look_up(db, shot):
    decisions = []
    for kind, key in enumerate(keys(shot)):
        row = db.execute("SELECT passed FROM evidence WHERE kind=? AND inputs=?",
                         (kind, key)).fetchone()
        decisions.append("R" if row == (1,) else "C")
    return "".join(decisions)


def replay():
    base = edit(*([0] * 7))
    counts = {s: [0, 0] for s in ("same filename", "whole cut", "always redo",
                                   "missing visual version", "per check")}
    with TemporaryDirectory() as d:
        path = Path(d) / "journal.db"
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE evidence(kind, inputs, passed, PRIMARY KEY(kind, inputs))")
        db.executemany("INSERT INTO evidence VALUES (?, ?, 1)", enumerate(keys(base)))
        db.commit()
        db.close()
        db = sqlite3.connect(path)  # fresh reader, no warm application state
        try:
            for flags in itertools.product(range(2), repeat=7):
                rename, replace, reverse, shift, caption, visual, timing = flags
                # Independent oracle over the edit operations, not the stored keys.
                want = ("C" if replace or reverse or visual else "R")
                want += "C" if shift or caption or timing else "R"
                shot = edit(*flags)
                got = ("CC" if rename else "RR", "CC" if any(flags) else "RR",
                       "CC", look_up(db, dict(shot, visual=base["visual"])),
                       look_up(db, shot))
                for policy, answer in zip(counts, got):
                    stale, waste = loss(want, answer)
                    counts[policy][0] += stale
                    counts[policy][1] += waste
            assert look_up(db, dict(base, fps=(25, 1))) == "RC"
            assert look_up(db, dict(base, frames=None)) == "CR"
            db.execute("UPDATE evidence SET passed=0 WHERE kind=1")
            assert look_up(db, base) == "RC"
            db.rollback()
            assert look_up(db, base) == "RR"
        finally:
            db.close()
    assert list(counts.values()) == [[112, 16], [0, 30], [0, 32], [16, 0], [0, 0]]
    print("128 edits, 256 decisions. Values are [stale reuse, unnecessary rechecks].")
    for k, v in counts.items():
        print(k, v)


def compare():
    prompt = (ROOT / "prompt.txt").read_text(encoding="utf8").strip()
    hashed = hashlib.sha256(prompt.encode()).hexdigest()
    memo = (ROOT / "memo.txt").read_text(encoding="utf8").strip()
    rules, edits = prompt.split(" rechecks both.\n")
    header = rules[rules.index("The stored visual"):] + " rechecks both.\n"
    edits = edits.splitlines()
    rows = []
    records = []
    for key in KEYS:
        path = ROOT / "raw_outputs" / (key + ".json")
        rec = json.loads(path.read_text(encoding="utf8"))
        assert rec["promptSHA256"] == hashed and rec["key"] == key
        response = json.loads(rec["output"])
        actual = [response[c] for c in CASES]
        assert all(x in CASES.values() for x in actual)
        stale, waste = loss("".join(CASES.values()), "".join(actual))
        rows.append([key, *[response[f] for f in FIELDS], *actual, stale, waste])
        essay, forward, reverse = rec["followup"]
        assert hashlib.sha256(memo.encode()).hexdigest() == essay["promptSHA256"]
        results = []
        for run, order in zip([forward, reverse], [[0, 1, 2, 3], [3, 2, 1, 0]]):
            assert run["order"] == order
            msg = header + "\n".join(edits[i] for i in order)
            assert hashlib.sha256(msg.encode()).hexdigest() == run["promptSHA256"]
            answers = json.loads(run["output"])
            assert list(answers) == [list(CASES)[i] for i in order]
            aligned = [answers[c] for c in CASES]
            assert all(x in CASES.values() for x in aligned)
            results.append(aligned)
        a, b = results
        changes = sum(x != y for x, y in zip(a, b))
        correct = sum(x == y == z for x, y, z in zip(a, b, CASES.values()))
        records.append([key, *a, *b, changes, correct])
        print(key, *actual, stale, waste, "|", *a, "|", *b, changes, correct)
    with (ROOT / "comparison.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["system", *FIELDS, *CASES, "stale", "waste"])
        writer.writerows(rows)
    print("Total stale, waste:", sum(r[-2] for r in rows), sum(r[-1] for r in rows))
    with (ROOT / "order.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["system", *["forward_" + c for c in CASES],
                         *["reverse_" + c for c in CASES], "changed", "correct_both"])
        writer.writerows(records)
    print("Across orders, changed and correct both:",
          sum(r[-2] for r in records), sum(r[-1] for r in records))


if __name__ == "__main__":
    replay()
    compare()
