"""Boundary cases for the synthetic schedule. No external services."""
import unittest

from replay import platform, run, views


def notice(key, rev, value, route="R", start=10, end=13):
    return dict(event_id=key, event_type="demo.notice", data=dict(
        route=route, revision=rev, platform=value, start=start, end=end))


def plan(seen):
    return dict(event_id="p", event_type="demo.plan", data=dict(read_through=seen))


class TestReplay(unittest.TestCase):
    def test_reopen_cases(self):
        errors = run()
        self.assertEqual(errors["at read"], [0, 0])
        self.assertEqual(errors["at save"], [132, 154])
        self.assertEqual(errors["last arrival"], [16, 40])
        self.assertEqual(errors["whole tick"], [200, 240])

    def test_delayed_receipt(self):
        old = notice("a", 1, "A")
        new = notice("b", 3, "B", start=11, end=12)
        late = notice("c", 2, "A")
        rows = [old, new, plan("a"), late]
        read, save = views(rows)
        self.assertEqual(platform(read, 11), ("A", ("a",)))
        self.assertEqual(platform(save, 11), ("B", ("b",)))
        self.assertEqual(platform(rows, 11), ("B", ("b",)))
        self.assertEqual(platform(rows, 12), ("A", ("c",)))
        self.assertEqual(platform(rows, 13), ("UNKNOWN", ()))

    def test_disagreement_blocks_until_resolved(self):
        rows = [notice("a", 1, "A"), notice("b", 1, "B"), notice("z", 9, "B", route="Z")]
        self.assertEqual(platform(rows, 10), ("CONFLICT", ("a", "b")))
        self.assertEqual(platform(rows + [notice("c", 2, "A")], 10), ("A", ("c",)))

    def test_invalid_boundaries_never_default_to_today(self):
        a = notice("a", 1, "A")
        for rows in ([a], [a, plan("x")], [plan("a"), a], [a, a, plan("a")],
                     [a, plan("a"), plan("a")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                views(rows)


if __name__ == "__main__":
    unittest.main()
