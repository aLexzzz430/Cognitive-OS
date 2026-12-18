"""Executable design sketch, using two independent SQLite files and no network."""
from __future__ import annotations

from dataclasses import dataclass
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import unittest

from protocol import CASES


@dataclass(frozen=True)
class Evidence:
    receipt: str
    approval: str
    dedup: str
    lease_current: bool = True


def decide(e: Evidence) -> str:
    """Only the worker holding the lease can change the local projection."""
    if not e.lease_current:
        return "HOLD"
    if e.receipt == "conflicting":
        return "ISOLATE"
    if e.receipt == "matching":
        return "RECORD"
    if e.receipt == "missing" and e.approval == "valid" and e.dedup == "guaranteed":
        return "RESEND"
    return "HOLD"


class LostAck:
    """An external effect and the local record have separate commit boundaries.

    The remote table models a provider that enforces a unique idempotency
    key for the recovery window. Evidence retrieval may still be unavailable.
    Both databases are real files so that a second session can reopen them.
    """

    def __init__(self, root: Path):
        self.root = root
        with closing(self.local()) as db, db:
            db.execute("CREATE TABLE intent (op TEXT PRIMARY KEY, digest TEXT, phase TEXT)")
            db.execute("CREATE TABLE history (op TEXT PRIMARY KEY, receipt TEXT)")
            db.execute("INSERT INTO intent VALUES ('toner:41', 'payload-A', 'UNCERTAIN')")
        with closing(self.remote()) as db, db:
            db.execute("CREATE TABLE effects (op TEXT PRIMARY KEY, digest TEXT)")

    def local(self):
        return sqlite3.connect(self.root / "local.sqlite")

    def remote(self):
        return sqlite3.connect(self.root / "provider.sqlite")

    def send(self, key: str, digest: str):
        with closing(self.remote()) as db, db:
            db.execute("INSERT OR IGNORE INTO effects VALUES (?,?)", (key, digest))
            actual = db.execute("SELECT digest FROM effects WHERE op=?", (key,)).fetchone()[0]
            if actual != digest:
                raise ValueError("same key, different payload")
        return key, actual

    def effect_count(self):
        with closing(self.remote()) as db:
            return db.execute("SELECT count(*) FROM effects").fetchone()[0]

    def resume(self, approval="valid", dedup="guaranteed", *,
               observable=True, lease=True, crash=None):
        with closing(self.local()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            key, digest, phase = db.execute("SELECT op, digest, phase FROM intent").fetchone()
            if phase != "UNCERTAIN":
                return phase
            receipt = "missing"
            if observable:
                with closing(self.remote()) as provider:
                    proof = provider.execute(
                        "SELECT op, digest FROM effects WHERE op=?", (key,)
                    ).fetchone()
                if proof:
                    receipt = "matching" if proof == (key, digest) else "conflicting"
            action = decide(Evidence(receipt, approval, dedup, lease))
            if action == "HOLD":
                return action
            if action == "ISOLATE":
                db.execute("UPDATE intent SET phase='ISOLATED' WHERE op=?", (key,))
                return action
            if action == "RESEND":
                try:
                    proof = self.send(key, digest)
                except ValueError:
                    db.execute("UPDATE intent SET phase='ISOLATED' WHERE op=?", (key,))
                    return "ISOLATE"
                if crash == "after_send":
                    raise InterruptedError("provider committed, acknowledgement lost")
            if proof != (key, digest):
                raise ValueError("receipt mismatch")
            db.execute("INSERT INTO history VALUES (?, ?)", proof)
            if crash == "before_local_commit":
                raise InterruptedError("receipt recorded but local transaction incomplete")
            db.execute("UPDATE intent SET phase='DONE' WHERE op=?", (key,))
            return action

    def snapshot(self):
        with closing(self.local()) as db:
            phase = db.execute("SELECT phase FROM intent").fetchone()[0]
            entries = db.execute("SELECT count(*) FROM history").fetchone()[0]
        return self.effect_count(), entries, phase


class Tests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.sim = LostAck(Path(folder.name))

    def test_frozen_answers(self):
        for key, (receipt, auth, window, expected) in CASES.items():
            with self.subTest(key):
                self.assertEqual(decide(Evidence(receipt, auth, window)), expected)

    def test_revocation_between_send_and_recovery(self):
        with self.assertRaises(InterruptedError):
            self.sim.resume(crash="after_send")
        self.assertEqual(self.sim.snapshot(), (1, 0, "UNCERTAIN"))
        self.assertEqual(self.sim.resume("revoked", observable=False), "HOLD")
        self.assertEqual(self.sim.resume("revoked"), "RECORD")
        self.assertEqual(self.sim.resume("revoked"), "DONE")
        self.assertEqual(self.sim.snapshot(), (1, 1, "DONE"))

    def test_lost_ack_with_safe_retry(self):
        for _ in range(3):
            with self.assertRaises(InterruptedError):
                self.sim.resume(observable=False, crash="after_send")
        self.assertEqual(self.sim.resume(observable=False), "RESEND")
        self.assertEqual(self.sim.snapshot(), (1, 1, "DONE"))

    def test_receipt_and_phase_are_atomic(self):
        with self.assertRaises(InterruptedError):
            self.sim.resume(crash="before_local_commit")
        self.assertEqual(self.sim.snapshot(), (1, 0, "UNCERTAIN"))
        self.assertEqual(self.sim.resume(), "RECORD")
        self.assertEqual(self.sim.snapshot(), (1, 1, "DONE"))

    def test_conflict_with_or_without_lookup(self):
        self.sim.send("toner:41", "payload-B")
        self.assertEqual(self.sim.resume(), "ISOLATE")
        self.assertEqual(self.sim.resume(), "ISOLATED")
        self.assertEqual(self.sim.snapshot(), (1, 0, "ISOLATED"))
        with TemporaryDirectory() as tmp:
            other = LostAck(Path(tmp))
            other.send("toner:41", "payload-B")
            self.assertEqual(other.resume(observable=False), "ISOLATE")
            self.assertEqual(other.snapshot(), (1, 0, "ISOLATED"))

    def test_missing_evidence_does_not_prove_failure(self):
        for opts in ({"dedup": "absent"}, {"dedup": "expired"},
                     {"lease": False}, {"approval": "revoked"},
                     {"approval": "unknown"}):
            self.assertEqual(self.sim.resume(**opts), "HOLD")
            self.assertEqual(self.sim.snapshot(), (0, 0, "UNCERTAIN"))

    def test_dedup_is_not_authority(self):
        self.sim.send("toner:41", "payload-A")
        self.assertEqual(self.sim.resume("revoked", observable=False), "HOLD")
        self.assertEqual(self.sim.snapshot(), (1, 0, "UNCERTAIN"))
        self.assertEqual(self.sim.resume("revoked", lease=False), "HOLD")
        self.assertEqual(self.sim.resume("revoked", "expired"), "RECORD")

    def test_blind_retry_control(self):
        self.sim.send("toner:41", "payload-A")
        self.sim.send("toner:42", "payload-A")
        self.assertEqual(self.sim.effect_count(), 2)


if __name__ == "__main__":
    unittest.main()
