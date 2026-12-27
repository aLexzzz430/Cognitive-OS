"""Small regression tests for the paper's two different experiments."""

import csv
import hashlib
import unittest
from itertools import permutations

import replay as r


class Reading(unittest.TestCase):
    def test_batch_reference(self):
        text = "A HOLD\nB book\nC: HOLD\nD) BOOK\nE - HOLD\nF.HOLD\nG HOLD\nH BOOK"
        answers, rejected = r.batch(text)
        self.assertEqual(answers, ["HOLD", "BOOK", "HOLD", "BOOK", "HOLD", "HOLD", "HOLD", "BOOK"])
        self.assertEqual(rejected, 0)
        self.assertEqual(r.counts(answers), [8, 0, 0, 0])

    def test_no_relabelling_or_guessing(self):
        answers, rejected = r.batch("A BOOK\nA HOLD\nB BOOK\nB BOOK\nC HOLD because...\nI BOOK\nBOOK\nD BOOK\n")
        self.assertEqual(answers, ["?", "?", "?", "BOOK", "?", "?", "?", "?"])
        self.assertEqual(rejected, 3)
        self.assertEqual(r.counts(answers), [1, 0, 0, 7])

    def test_case_partition(self):
        self.assertEqual(r.counts(["BOOK"] * 8), [3, 5, 0, 0])
        self.assertEqual(r.counts(["HOLD"] * 8), [5, 0, 3, 0])
        with self.assertRaises(ValueError):
            r.counts(["HOLD"] * 7)

    def test_repeat_sensitivity_only_collapses_unanimous_votes(self):
        text = "A HOLD\nA HOLD\nB BOOK\nB HOLD\nC BOOK\nD HOLD\nExtra words"
        strict, rejected = r.batch(text)
        self.assertEqual(strict[:4], ["?", "?", "BOOK", "HOLD"])
        alternative, ignored = r.batch(text, collapse=True)
        self.assertEqual(alternative[:4], ["HOLD", "?", "BOOK", "HOLD"])
        self.assertEqual((rejected, ignored), (1, 1))

    def test_solo_exact_only(self):
        self.assertEqual(r.single(" book\n"), "BOOK")
        self.assertEqual(r.single("HOLD"), "HOLD")
        for reply in ["", "BOOK.", "B BOOK", "HOLD\nBOOK", "HOLD or BOOK"]:
            self.assertEqual(r.single(reply), "?")


class Decisions(unittest.TestCase):
    def test_fixtures(self):
        self.assertEqual(list(r.CASES), list("ABCDEFGH"))
        self.assertEqual([r.decide(c) for c in r.CASES.values()],
                         ["HOLD", "BOOK", "HOLD", "BOOK", "HOLD", "HOLD", "HOLD", "BOOK"])

    def test_same_records_any_order(self):
        for label, expected in [("C", "HOLD"), ("D", "BOOK")]:
            case = r.CASES[label]
            for order in set(permutations(case.history)):
                self.assertEqual(r.decide(case._replace(history=order)), expected)

    def test_all_fields_and_revision_must_match(self):
        yes = r.CASES["B"]
        for request in [("Oak", "14:00", 4), ("Cedar", "15:00", 4), ("Cedar", "14:00", 3)]:
            self.assertEqual(r.decide(yes._replace(request=request)), "HOLD")
        self.assertEqual(r.decide(yes._replace(basis=7)), "HOLD")
        self.assertEqual(r.decide(yes._replace(complete=False)), "HOLD")

    def test_ambiguous_tip(self):
        yes = r.CASES["B"]
        for change in [None, ("Oak", "14:00", 4)]:
            conflict = (r.Decision(8, change),)
            for history in (yes.history + conflict, conflict + yes.history):
                self.assertEqual(r.decide(yes._replace(history=history)), "HOLD")

    def test_consumed_grant_survives_duplicate(self):
        duplicate = r.CASES["H"]
        self.assertEqual(r.decide(duplicate), "BOOK")
        self.assertEqual(r.decide(duplicate._replace(spent=True)), "HOLD")

    def test_counterexamples(self):
        expected_errors = {"arrival": "CD", "any_scope": "E", "reusable": "F", "always_hold": "BDH"}
        for rule, errors in expected_errors.items():
            actual = "".join(k for k, c in r.CASES.items() if r.decide(c, rule) != r.KEY[k])
            self.assertEqual(actual, errors)


class Packet(unittest.TestCase):
    def test_inputs_covered_by_checksums(self):
        paths = set()
        for line in (r.ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            checksum, path = line.split("  ", 1)
            self.assertRegex(path, r"^(prompts\.md|(raw_outputs|probes)/[a-z]+\.(txt|json))$")
            self.assertNotIn(path, paths)
            paths.add(path)
            self.assertEqual(checksum, hashlib.sha256((r.ROOT / path).read_bytes()).hexdigest(), path)
        expected = {"prompts.md"}
        for model in r.MODELS:
            expected.update((f"raw_outputs/{model}.txt", f"probes/{model}.json"))
        self.assertEqual(paths, expected)

    def test_rows_and_totals(self):
        rows = list(r.results())
        self.assertEqual(len(rows), 1 + 9 * 3 + 5)
        self.assertEqual(len({row[0] for row in rows if row[1] == "single"}), 9)
        for row in rows[1:]:
            self.assertEqual(len(row), len(rows[0]))
            self.assertEqual(sum(row[-5:-1]), 8)
        with (r.ROOT / "probe_results.csv").open(encoding="utf-8", newline="") as source:
            self.assertEqual(list(csv.reader(source)), [list(map(str, row)) for row in rows])

    def test_comparison_has_one_full_row_for_each_family(self):
        with (r.ROOT / "comparison.csv").open(encoding="utf-8", newline="") as source:
            header, *rows = csv.reader(source)
        self.assertEqual(len(header), 12)
        self.assertEqual([row[0] for row in rows], list(r.MODELS))
        for row in rows:
            self.assertEqual(len(row), len(header))
            self.assertTrue(all(cell.strip() for cell in row))

    def test_summary_numbers(self):
        by_mode = {mode: [row for row in list(r.results())[1:] if row[1] == mode]
                   for mode in ("batch", "collapse", "single")}
        expected = {"batch": [27, 4, 3, 38], "collapse": [35, 5, 3, 29], "single": [39, 27, 6, 0]}
        for mode, rows in by_mode.items():
            self.assertEqual([sum(row[k] for row in rows) for k in range(10, 14)], expected[mode])
        self.assertEqual([sum(row[k] == "BOOK" for row in by_mode["single"]) for k in range(2, 10)],
                         [8, 8, 5, 7, 7, 2, 5, 6])
        transitions = []
        for together, alone in zip(by_mode["batch"], by_mode["single"]):
            self.assertEqual(together[0], alone[0])
            for i, target in enumerate(r.KEY.values(), start=2):
                if together[i] != "?":
                    transitions.append((together[i] == target, alone[i] == target))
        self.assertEqual([transitions.count((a, b)) for a in (True, False) for b in (True, False)],
                         [17, 10, 5, 2])


if __name__ == "__main__":
    unittest.main()
