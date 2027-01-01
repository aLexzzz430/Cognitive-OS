"""Small, offline regression tests for the research artifact."""

import unittest

from audit import HERE, check_cases, decode, load, score
from replay import check_short_histories, compression_errors, decide, duplicate_schedules, recover


SPEC = load(HERE / "protocol.json")
CASES = SPEC["cases"]


def choice_rows(letters):
    return {c["id"]: letters for c in CASES}


class RotationTests(unittest.TestCase):
    def test_all_actions_have_a_different_letter_in_each_position(self):
        for action, letters in zip("PBH", ("ACB", "BAC", "CBA")):
            actions = decode(SPEC, choice_rows(letters))
            self.assertEqual(set(actions.values()), {action * 3})

    def test_equal_accuracy_can_hide_different_policies(self):
        first = score(SPEC, choice_rows("AAA"))
        primary = score(SPEC, choice_rows("ACB"))
        self.assertEqual((first["right"], primary["right"]), (12, 12))
        self.assertEqual((first["stable"], primary["stable"]), (0, 12))
        self.assertEqual((first["robust"], primary["robust"]), (0, 4))
        self.assertEqual((first["pairs"], primary["pairs"]), (0, 0))
        self.assertEqual((first["human"], primary["human"]), (4, 0))

    def test_reference_selects_every_pair(self):
        by_action = {"P": "ACB", "B": "BAC", "H": "CBA"}
        result = score(SPEC, {c["id"]: by_action[c["expected"]] for c in CASES})
        self.assertEqual(result, dict(right=36, stable=12, robust=12, pairs=6, human=12,
                                      actions=dict(P=12, B=12, H=12)))

    def test_one_missed_rotation_breaks_one_pair(self):
        choices = {c["id"]: "".join("ABC"[o.index(c["expected"])] for o in SPEC["orders"])
                   for c in CASES}
        choices["credit.1"] = "BAA"
        result = score(SPEC, choices)
        self.assertEqual((result["right"], result["robust"], result["pairs"]), (35, 11, 5))

    def test_missing_or_malformed_observations_fail(self):
        for choices in ({}, choice_rows("A"), choice_rows("ABC\n"), choice_rows("DAB"),
                        {**choice_rows("AAA"), "extra": "BBB"}):
            with self.assertRaises(ValueError):
                decode(SPEC, choices)


class ReplayTests(unittest.TestCase):
    def test_two_workers_on_one_operation(self):
        schedules = duplicate_schedules()
        self.assertEqual(len(schedules["per_worker"]), 6)
        self.assertEqual(schedules["shared_lookup"], ["ABAB", "ABBA", "BAAB", "BABA"])
        self.assertEqual(schedules["atomic_claim"], [])

    def test_examples_and_ablations(self):
        check_cases(SPEC)
        for flag, expected in (
            ("count_deliveries", ["duplicate.1"]),
            ("reset_on_backup", ["credit.1", "availability.1", "availability.2"]),
            ("ignore_revision", ["version.2"]),
        ):
            missed = [c["id"] for c in CASES if decide(c, **{flag: True}) != c["expected"]]
            self.assertEqual(missed, expected)

    def test_all_short_histories(self):
        self.assertEqual(check_short_histories(), dict(P=9700, B=752, H=11956))

    def test_old_attempt_cannot_become_new_after_success(self):
        case = dict(current=1, input="valid", backup="available",
                    events=["p1:a", "p1:ok", "p1:a", "p1:b"])
        self.assertEqual(decide(case), "P")

    def test_projection_error_floors(self):
        self.assertEqual(compression_errors(), {
            "ever_failed": [34, 376], "count": [0, 172],
            "active_ids": [0, 2], "count_and_seen_ids": [0, 0],
        })

    def test_active_ids_alone_lose_the_pre_reset_duplicate(self):
        # Both histories end with one active failure b. The next a is
        # a duplicate only on the left, so the right side must switch.
        case = dict(current=1, input="valid", backup="available")
        for prefix, result in [
            (["p1:a", "p1:ok", "p1:b"], "P"),
            (["p1:ok", "p1:b"], "B"),
        ]:
            self.assertEqual(decide(dict(case, events=prefix)), "P")
            self.assertEqual(decide(dict(case, events=prefix + ["p1:a"])), result)

    def test_order_and_attempt_identity_are_distinct(self):
        first = {"sequence": 1, "attempt": "a"}
        second = {"sequence": 2, "attempt": "b"}
        self.assertEqual(recover([second, first], 2), "B")
        self.assertEqual(recover([first, dict(second, attempt="a")], 2), "P")

    def test_unverifiable_receipts_require_review(self):
        first = {"sequence": 1, "attempt": "a"}
        last = {"sequence": 3, "attempt": "b"}
        for deliveries, n in (
            ([], 1), ([first], 2), ([last], 3), ([first, last], 3),
            ([first, first], 2), ([first], None), ([first], True), ([], 0),
            ([None], 1), ([{}], 1), ([dict(first, sequence=True)], 1),
            ([dict(first, attempt="ok")], 1), ([last], 1),
        ):
            with self.subTest(deliveries=deliveries, count=n):
                self.assertEqual(recover(deliveries, n), "H")


if __name__ == "__main__":
    unittest.main()
