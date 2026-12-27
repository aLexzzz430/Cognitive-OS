"""Bounded schedule search, real SQLite contention and connection restarts."""

import itertools
import multiprocessing as mp
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import outbox as o
import replay as r

REVOKE = r.Decision(9, None)
RENEW = r.Decision(10, r.REQUEST)


def worker(path, gates, outcomes):
    with closing(sqlite3.connect(path, timeout=10)) as db:
        gates.wait(timeout=15)
        queued = o.enqueue(db, 8, r.REQUEST)
        gates.wait(timeout=15)
        ticket = o.start(db, 8)
        outcomes.put((queued, ticket))


class Boundary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "synthetic.db"

    def initial(self, path):
        with closing(sqlite3.connect(path)) as db:
            o.setup(db)
            o.deliver(db, r.GRANT8)

    def test_all_orderings(self):
        self.check_orders(guard=True)

    def test_one_use_per_grant_alone_allows_a_second_ticket(self):
        # Remove only the task-level check. Keep all per-grant checks in place.
        with patch.object(o, "task_started", return_value=False):
            self.check_orders(guard=False)

    def check_orders(self, *, guard):
        # Preserve just each worker's own order and the order of user decisions.
        # Lower case: submit draft. Upper case: drain a shared queue for grant 8.
        counts = [0, 0, 0]
        doubles = 0
        for events in itertools.permutations("aAbBrg"):
            at = events.index
            if at("a") > at("A") or at("b") > at("B") or at("r") > at("g"):
                continue
            with self.subTest(order="".join(events)), closing(sqlite3.connect(":memory:")) as db:
                o.setup(db)
                o.deliver(db, r.GRANT8)
                admissions, dispatches = [], []
                for event in events:
                    if event in "ab":
                        admissions.append(o.enqueue(db, 8, r.REQUEST))
                    elif event in "AB":
                        dispatches.append(o.start(db, 8))
                    else:
                        o.deliver(db, REVOKE if event == "r" else RENEW)
                # Independent oracle from event positions, without consulting the database.
                admitted = min(at("a"), at("b")) < at("r")
                sent = min(at("A"), at("B")) < at("r")
                self.assertEqual(sum(admissions), int(admitted))
                self.assertEqual([t for t in dispatches if t is not None], [8] if sent else [])
                if sent:
                    expected = ("dispatching", None)
                    counts[0] += 1
                elif admitted:
                    expected = ("retired", None)
                    counts[1] += 1
                else:
                    expected = None
                    counts[2] += 1
                self.assertEqual(o.status(db, 8), expected)
                self.assertIsNone(o.status(db, 10))
                self.assertTrue(o.enqueue(db, 10, r.REQUEST))
                ticket = o.start(db, 10)
                held = sent and guard
                self.assertEqual(ticket, None if held else 10)
                self.assertEqual(o.status(db, 10), ("held" if held else "dispatching", None))
                if 8 in dispatches and ticket == 10:
                    doubles += 1
        self.assertEqual(counts, [24, 36, 30])
        self.assertEqual(doubles, 0 if guard else 24)

    def test_two_processes_share_one_use(self):
        self.initial(self.path)
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        results = ctx.Queue()
        self.addCleanup(results.close)
        workers = [ctx.Process(target=worker, args=(self.path, barrier, results)) for _ in range(2)]
        for p in workers:
            p.start()
        try:
            for p in workers:
                p.join(timeout=40)
                self.assertEqual(p.exitcode, 0)
            outcomes = [results.get(timeout=5) for _ in workers]
        finally:
            for p in workers:
                if p.is_alive():
                    p.terminate()
                    p.join()
        self.assertEqual(sum(q for q, _ in outcomes), 1)
        self.assertEqual([t for _, t in outcomes if t is not None], [8])

    def test_late_grant_cannot_resurrect_a_queue_entry(self):
        self.initial(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertFalse(o.enqueue(db, 8, ("Cedar", "14:00", 5)))
            self.assertTrue(o.enqueue(db, 8, r.REQUEST))
            o.deliver(db, REVOKE)
        with closing(sqlite3.connect(self.path)) as db:
            o.deliver(db, r.GRANT8)
            self.assertIsNone(o.start(db, 8))
            self.assertEqual(o.status(db, 8), ("retired", None))
            self.assertEqual(db.execute("SELECT room FROM preference").fetchall(), [("Cedar",)])

    def test_missing_or_conflicting_receipts_cannot_fabricate_success(self):
        self.initial(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertTrue(o.enqueue(db, 8, r.REQUEST))
            with self.assertRaises(ValueError):
                o.reconcile(db, 8, "R8")
            self.assertEqual(o.start(db, 8), 8)
            with self.assertRaises(ValueError):
                o.reconcile(db, 8, "")
            o.reconcile(db, 8, "R8")
            with self.assertRaises(ValueError):
                o.reconcile(db, 8, "other")
            self.assertEqual(o.status(db, 8), ("confirmed", "R8"))
            o.deliver(db, RENEW)
            self.assertTrue(o.enqueue(db, 10, r.REQUEST))
            self.assertIsNone(o.start(db, 10))

    def test_busy_authority_never_grants_a_ticket(self):
        self.initial(self.path)
        with closing(sqlite3.connect(self.path)) as writer, closing(
            sqlite3.connect(self.path, timeout=0)
        ) as reader:
            self.assertTrue(o.enqueue(reader, 8, r.REQUEST))
            writer.execute("BEGIN IMMEDIATE")
            with self.assertRaises(sqlite3.OperationalError):
                o.start(reader, 8)
            writer.rollback()
            self.assertEqual(o.status(reader, 8), ("queued", None))
            self.assertEqual(o.start(reader, 8), 8)

    def test_conflicting_head_blocks_dispatch(self):
        self.initial(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            o.deliver(db, r.GRANT8)
            self.assertTrue(o.enqueue(db, 8, r.REQUEST))
            o.deliver(db, r.Decision(8, None))
            self.assertIsNone(o.start(db, 8))

    def test_cut_points_before_and_after_mock_effect(self):
        for cut in ("queued", "dispatching", "external", "confirmed"):
            path = self.path.with_suffix("." + cut)
            self.initial(path)
            # Independent non-deduplicating fake provider. Only a positive receipt is evidence.
            ledger = []
            with closing(sqlite3.connect(path)) as db:
                self.assertTrue(o.enqueue(db, 8, r.REQUEST))
                if cut != "queued":
                    self.assertEqual(o.start(db, 8), 8)
                if cut in ("external", "confirmed"):
                    ledger.append((8, "R8"))
                if cut == "confirmed":
                    o.reconcile(db, 8, "R8")
            for _ in range(2):
                with closing(sqlite3.connect(path)) as db:
                    self.assertFalse(o.enqueue(db, 8, r.REQUEST))
                    prior = o.status(db, 8)
                    ticket = o.start(db, 8)
                    if prior[0] == "queued":
                        self.assertEqual(ticket, 8)
                        ledger.append((8, "R8"))
                    else:
                        self.assertIsNone(ticket)
                        self.assertEqual(o.status(db, 8), prior)
                    o.deliver(db, REVOKE)
                    o.reconcile(db, 8, dict(ledger).get(8))
                    if cut == "dispatching":
                        self.assertEqual(o.status(db, 8), ("dispatching", None))
                        self.assertEqual(ledger, [])
                    else:
                        self.assertEqual(o.status(db, 8), ("confirmed", "R8"))
                        self.assertEqual(ledger, [(8, "R8")])


if __name__ == "__main__":
    unittest.main()
