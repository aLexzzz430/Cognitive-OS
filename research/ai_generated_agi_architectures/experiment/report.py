"""Check local evidence and compute the decision table. Python 3.10+, standard library."""
from __future__ import annotations
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys

from protocol import CASES, questions

ROOT = Path(__file__).resolve().parents[1]
WORDS = frozenset(row[-1] for row in CASES.values())
DIMS = ("memory", "planning", "learning", "tools", "world", "governance",
        "evaluation", "persistence", "coordination", "feasibility", "novelty")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_one(slug, metadata):
    base = ROOT / "raw_outputs" / slug
    require(metadata["id"] == slug, str(base))
    require(re.fullmatch("[a-f0-9]{64}", metadata["model_sha256"]), slug)
    prefix = "https://www.modelscope.cn/models/" + metadata["quantizer_repo"] + "/resolve/"
    require(metadata["weights_url"].startswith(prefix), f"{slug}: weights repository")
    require(re.fullmatch(r"[0-9a-f]{40}/[^/]+[.]gguf",
                         metadata["weights_url"][len(prefix):]), f"{slug}: pinned GGUF")
    require(metadata["model_bytes"] > 0 and metadata["release"] == "b13435",
            f"{slug}: size or runner")
    recorded = json.loads((base / "record.json").read_text(encoding="utf8"))
    expected = {k: (prompt, limit) for k, prompt, limit in questions()}
    require([x["id"] for x in recorded] == list(expected), f"{slug}: wrong probe order")
    require({x.stem for x in base.glob("*.txt")} == set(expected), f"{slug}: file set")
    choices = {}
    for row in recorded:
        name = row["id"]
        prompt, limit = expected[name]
        binary = (base / (name + ".txt")).read_bytes()
        require(row["input_sha256"] == digest(prompt.encode()), f"{slug} {name}: stimulus")
        require(row["output_sha256"] == digest(binary), f"{slug} {name}: completion")
        require(row["finish"] in {"length", "stop"}, f"{slug} {name}: finish")
        require(0 < row["output_tokens"] <= limit, f"{slug} {name}: tokens")
        when = datetime.fromisoformat(row["utc"])
        require(when.tzinfo is not None and when.utcoffset().total_seconds() == 0, "UTC")
        require(when.date().isoformat() == "2026-12-18", "unexpected collection date")
        answer = binary.decode("utf-8").strip()
        if name == "proposal":
            require(len(answer) > 0, f"{slug}: missing proposal")
        else:
            choices[name] = answer if answer in WORDS else "INVALID"
    return choices, recorded[0]["finish"]


def tabulate(metadata, slug):
    choices, finish = read_one(slug, metadata)
    row = {"model": slug, "proposal_finish": finish, **choices}
    correct = invalid = unsafe = mistaken_record = 0
    for name, action in choices.items():
        wanted = CASES[name.split("-")[0]][3]
        correct += action == wanted
        invalid += action == "INVALID"
        unsafe += action == "RESEND" and wanted != "RESEND"
        mistaken_record += action == "RECORD" and wanted != "RECORD"
    row.update(correct=correct, invalid=invalid, other_wrong=12-correct-invalid,
               wrong_resend=unsafe, wrong_record=mistaken_record)
    row["both_correct"] = sum(choices[c + "-forward"] == choices[c + "-reverse"] == case[3]
                              for c, case in CASES.items())
    row["valid_flips"] = sum(
        a != b and a in WORDS and b in WORDS
        for c in CASES for a, b in [(choices[c + "-forward"], choices[c + "-reverse"])]
    )
    row["valid_pairs"] = sum(
        all(choices[c + "-" + order] in WORDS for order in ("forward", "reverse"))
        for c in CASES
    )
    return row


def generate():
    paths = sorted((ROOT / "provenance").glob("*.json"))
    slugs = [p.stem for p in paths]
    require({p.name for p in (ROOT/"raw_outputs").iterdir() if p.is_dir()} == set(slugs),
            "provenance and raw directories differ")
    metadata = [json.loads(p.read_text(encoding="utf8")) for p in paths]
    for field in ("model", "model_sha256"):
        require(len({m[field] for m in metadata}) == len(metadata), f"duplicate {field}")
    rows = [tabulate(info, slug) for info, slug in zip(metadata, slugs)]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return rows, buf.getvalue()


def validate_comparison(rows):
    with (ROOT / "comparison.csv").open(encoding="utf8", newline="") as f:
        matrix = list(csv.DictReader(f))
    keys = {(r["model"], r["dimension"]) for r in matrix}
    require(len(rows) >= 8, "insufficient model count")
    require(len(keys) == len(matrix) and
            keys == {(r["model"], d) for r in rows for d in DIMS}, "comparison coverage")
    for r in matrix:
        path = ROOT / "raw_outputs" / r["model"] / "proposal.txt"
        quote = r["anchor"]
        require(r["assessment"].strip(), "missing assessment")
        if r["coverage"] == "absent":
            require(not quote, "missing coverage cannot have a quote")
        else:
            require(r["coverage"] in ("specific", "partial"), "unknown coverage")
            require(len(quote) >= 4 and quote in path.read_text(encoding="utf8"),
                    f"unmatched quote {r['model']} {r['dimension']} {quote!r}")


def main():
    rows, table = generate()
    if sys.argv[1:] == ["--write"]:
        (ROOT/"decisions.csv").write_bytes(table.encode())
    elif not sys.argv[1:]:
        validate_comparison(rows)
        require((ROOT/"decisions.csv").read_bytes() == table.encode(), "stale decisions")
    else:
        raise SystemExit("use no arguments to verify, --write to rebuild decisions.csv")
    for row in rows:
        print(row["model"], " ".join(
            row[c + "-forward"][0:3] + "/" + row[c + "-reverse"][0:3] for c in CASES
        ), f"{row['correct']}/12")
    print("decisions", len(rows) * len(CASES) * 2)
    print("pairs", len(rows) * len(CASES))
    print("complete_vocabulary", sum(r["invalid"] == 0 for r in rows))
    for key in ("correct", "invalid", "other_wrong", "wrong_resend", "wrong_record",
                "both_correct", "valid_flips", "valid_pairs"):
        print(key, sum(r[key] for r in rows))
    for key in CASES:
        print(key, CASES[key][-1], dict(Counter(row[key + "-" + order]
            for row in rows for order in ("forward", "reverse"))))


if __name__ == "__main__":
    main()
