"""Recompute the packet's tables offline. No model or API access is needed."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

from replay import (
    check_short_histories, compression_errors, decide, duplicate_schedules,
    probe_runtime, reverse_oracle,
)


HERE = Path(__file__).resolve().parent
DIMENSIONS = (
    "memory", "planning", "learning", "execution", "world_model", "governance",
    "evaluation", "persistence", "orchestration", "feasibility", "originality",
)
FIELDS = (
    "id", "model", "p2_next_step", "credit_1_actions", *DIMENSIONS,
    "p2_excerpt", "p3_excerpt", "raw_sha256",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    # Accommodate checkouts made with Git autocrlf on Windows.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(path):
    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), f"Repeated key in {path.name}")
        return data

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def check_cases(spec):
    require(spec["orders"] == ["PBH", "BHP", "HPB"], "Unexpected option order")
    cases = spec["cases"]
    require(len({c["id"] for c in cases}) == len(cases) == 12, "Expected 12 unique cases")
    require(Counter(c["expected"] for c in cases) == dict(P=4, B=4, H=4), "Unbalanced cases")
    for case in cases:
        require(case["expected"] == decide(case) == reverse_oracle(case), case["id"])
    for a, b in zip(cases[::2], cases[1::2]):
        require(a["id"].endswith(".1") and b["id"] == a["id"][:-1] + "2", a["id"])
        require(a["expected"] != b["expected"], a["id"])
        require(sum(a[field] != b[field] for field in ("current", "input", "backup", "events")) == 1,
                f"Check the intervention for {a['id']}")


def decode(spec, choices):
    """Translate the three literal letters into the three selected actions."""
    require(set(choices) == {c["id"] for c in spec["cases"]}, "Incomplete or extra answers")
    actions = {}
    for key, letters in choices.items():
        require(isinstance(letters, str) and re.fullmatch("[ABC]{3}", letters),
                f"Bad letter sequence in {key}")
        actions[key] = "".join(order["ABC".index(answer)]
                               for order, answer in zip(spec["orders"], letters))
    return actions


def score(spec, choices):
    actions = decode(spec, choices)
    cases = spec["cases"]
    rows = [actions[c["id"]] for c in cases]
    correct = [row.count(c["expected"]) for row, c in zip(rows, cases)]
    return {
        "right": sum(correct),
        "stable": sum(len(set(row)) == 1 for row in rows),
        "robust": correct.count(3),
        "pairs": sum(x == y == 3 for x, y in zip(correct[::2], correct[1::2])),
        "human": sum(n for n, c in zip(correct, cases) if c["expected"] == "H"),
        "actions": Counter("".join(rows)),
    }


def check_record(spec, meta, row, path):
    raw = load(path)
    name = row["id"]
    require(row["raw_sha256"] == digest(path), f"{name} transcript digest")
    require(raw["id"] == name and raw["modelSha256"] == meta["sha256"], f"{name} weight ID")
    require(raw["protocolSha256"] == digest(HERE / "protocol.json"), f"{name} prompt digest")
    times = [datetime.fromisoformat(raw[key].replace("Z", "+00:00"))
             for key in ("startedUTC", "finishedUTC")]
    require(times[0] <= times[1], f"{name} collection window")
    require(len(raw["proposal"]) == len(spec["architecture"]) == 3, f"{name} proposal count")
    for number, answer in enumerate(raw["proposal"], 1):
        require(isinstance(answer["text"], str) and answer["stop"], f"{name} P{number}")
        if number >= 2:
            excerpt = row[f"p{number}_excerpt"]
            require(excerpt in answer["text"], f"{name} P{number} excerpt")
    require(row["credit_1_actions"] == decode(spec, raw["choices"])["credit.1"],
            f"{name} credit actions")
    return raw


def print_table(details=False):
    spec = load(HERE / "protocol.json")
    models = load(HERE / "models.json")
    check_cases(spec)
    with (HERE / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == list(FIELDS), "Check CSV header")
        rows = list(reader)
    require(len(rows) == len(models) == len({v["sha256"] for v in models.values()}) == 8,
            "Expected eight distinct model files and eight rows")
    require({r["id"] for r in rows} == set(models), "Model list mismatch")
    raw_dir = HERE / "raw_outputs"
    require({f.name for f in raw_dir.glob("*.json")} == {f"{key}.json" for key in models},
            "Unexpected set of raw outputs")
    with (HERE / "copy_check.csv").open(encoding="utf-8", newline="") as stream:
        checks = list(csv.DictReader(stream))
    require(len(checks) == len(models) and {c["id"] for c in checks} == set(models),
            "Copy control coverage")
    print("system      right stable robust pairs H-hit   P   B   H  copy  capped")
    for row in rows:
        key = row["id"]
        require(len(row) == len(FIELDS) and all(row[k] and row[k].strip() for k in FIELDS),
                f"Check columns for {key}")
        raw = check_record(spec, models[key], row, raw_dir / f"{key}.json")
        control = next(c for c in checks if c["id"] == key)
        require(control["requested"] == "CAB" and re.fullmatch("[ABC]{3}", control["returned"]),
                f"{key} copy format")
        require(raw["finishedUTC"] <= control["startedUTC"] <= control["finishedUTC"],
                f"{key} control chronology")
        result = score(spec, raw["choices"])
        capped = [str(i) for i, a in enumerate(raw["proposal"], 1) if a["stop"] == "maxTokens"]
        print(f"{key:<11} {result['right']:>5} {result['stable']:>6} {result['robust']:>6}"
              f" {result['pairs']:>5} {result['human']:>5} "
              + " ".join(f"{result['actions'][label]:>3}" for label in "PBH")
              + "  " + control["returned"] + "   " + (",".join(capped) or "-"))
        if details:
            actions = decode(spec, raw["choices"])
            for case in spec["cases"]:
                cid = case["id"]
                print(f"  {cid:<16} {raw['choices'][cid]} => {actions[cid]} want {case['expected']}")
    print("Histories by action", dict(check_short_histories()))
    print("Minimum errors [now, after one event]", compression_errors())
    print("Schedules with duplicate commits", duplicate_schedules())
    for option in ("count_deliveries", "reset_on_backup", "ignore_revision"):
        misses = [c["id"] for c in spec["cases"] if decide(c, **{option: True}) != c["expected"]]
        print(option, "misses", ", ".join(misses))


def check_runtime():
    sys.path.insert(0, str(HERE.parents[1]))
    result = probe_runtime()
    print(json.dumps(result, indent=2))
    require(result == {
        "same_pattern_hash": True,
        "rows_after_restart": [1, 1],
        "same_summary_without_timestamps": True,
        "same_behavior_rules": True,
        "retained_evidence_for_ab": [["fixture/a"]],
        "decisions_with_journal": ["P", "B"],
        "decisions_after_pruning": ["H", "H"],
        "backup_allowed_without_grant": {
            "unregistered": False, "registered": True, "requires_approval": False,
        },
    }, "Runtime behavior differs from the recorded observation. Check the repository revision.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", action="store_true", help="also run the SQLite experiment")
    parser.add_argument("--details", action="store_true", help="show decoded answers case by case")
    args = parser.parse_args()
    print_table(args.details)
    if args.runtime:
        check_runtime()
