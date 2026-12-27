"""Probe the Stage 5 context projection with synthetic in-memory entries."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.runtime.evidence_ledger import (
    build_stage5_evidence_entry,
    compact_evidence_entries_for_context,
)


def entry(refs):
    return build_stage5_evidence_entry(
        run_id="ledger-probe",
        action={"function_name": "probe"},
        result={"success": True},
        packet={"claim": "Synthetic observation", "source_refs": refs},
        validation_decision={"decision": "accept_new"},
    )


def main():
    filler = [f"filler:{i}" for i in range(1, 21)]
    originals = ["original:A", "original:B"]
    full = [entry(filler + [ref]) for ref in originals]
    compact = compact_evidence_entries_for_context(full)
    assert [row["source_refs"] for row in full] == [filler + [ref] for ref in originals]
    assert [row["source_refs"] for row in compact] == [filler, filler]
    print("Full reference 21 varies between original:A and original:B.")
    print("Both compact source_refs lists contain the same 20 fillers.")

    for key in ("evidence_id", "ledger_hash"):
        values = [row[key] for row in full]
        assert values[0] != values[1]
        assert [row[key] for row in compact] == values
    print("Each compact entry preserves its distinct evidence ID and ledger hash.")

    control = [entry(filler[:19] + [ref]) for ref in originals]
    visible = compact_evidence_entries_for_context(control)
    assert [row["source_refs"][19] for row in visible] == originals
    print("Moving the originals to position 20 makes both visible.")

    nine = [entry([f"source:{i}"]) for i in range(1, 10)]
    recent = compact_evidence_entries_for_context(nine, limit=8)
    assert [row["source_refs"] for row in recent] == [
        [f"source:{i}"] for i in range(2, 10)
    ]
    print("With limit 8, entries 2 through 9 survive in input order.")


if __name__ == "__main__":
    main()
