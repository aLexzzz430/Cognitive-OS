#!/usr/bin/env python3
"""Zero-dependency integrity verifier for the Cognitive OS multi-model research packet."""
import csv
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REQUIRED_FILES = [
    "README.md",
    "prompts.md",
    "comparison.csv",
    "summary.md",
    "synthesis.md",
    "sources.md",
]

def main() -> int:
    for fn in REQUIRED_FILES:
        p = ROOT / fn
        if not p.exists() or p.stat().st_size == 0:
            print(f"FAIL: missing or empty {fn}")
            return 1

    sources_txt = (ROOT / "sources.md").read_text(encoding="utf-8")
    manifest_hashes = dict(re.findall(r"`(raw_outputs/[^`]+)`\s*\|\s*`([0-9a-f]{64})`", sources_txt))
    if len(manifest_hashes) < 8:
        print(f"FAIL: expected 8 SHA-256 entries in sources.md, found {len(manifest_hashes)}")
        return 1

    for rel_path, expected_sha in manifest_hashes.items():
        target = ROOT / rel_path
        if not target.exists():
            print(f"FAIL: missing raw output {rel_path}")
            return 1
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            print(f"FAIL: SHA-256 mismatch for {rel_path}: {actual_sha} != {expected_sha}")
            return 1

    with (ROOT / "comparison.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 8:
        print(f"FAIL: expected 8 rows in comparison.csv, found {len(rows)}")
        return 1
    if len({r["1_memory"] for r in rows}) < 4:
        print("FAIL: comparison.csv rows are not sufficiently differentiated")
        return 1



    print(f"OK: Verified {len(manifest_hashes)} raw outputs (SHA-256 exact match) and {len(rows)} model comparisons.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
