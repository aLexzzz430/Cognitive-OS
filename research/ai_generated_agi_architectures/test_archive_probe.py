import unittest

from archive_probe import Box, apply_change, decisions, evaluate


class ArchiveProbeTests(unittest.TestCase):
    def test_edit_to_runner_up_can_overtake_valid_incumbent(self) -> None:
        before = {"A": Box(4), "B": Box(5)}
        after = {**before, "B": apply_change(before["B"], "urgent")}
        picks = decisions(before, after, "B")
        self.assertEqual(picks["Recheck the chosen box"], ("A", False))
        self.assertEqual(picks["Compare changed priority to the incumbent"], ("B", True))

    def test_note_edit_leaves_plan_valid(self) -> None:
        before = {"A": Box(4), "B": Box(5)}
        after = {**before, "A": apply_change(before["A"], "note")}
        self.assertEqual(decisions(before, after, "A")["Compare changed priority to the incumbent"], ("A", False))

    def test_closed_world_oracle(self) -> None:
        outcomes = evaluate()
        for result in outcomes.values():
            self.assertEqual(result["cases"], 384)
        frontier = outcomes["Compare changed priority to the incumbent"]
        self.assertEqual(frontier["correct"], 384)
        self.assertEqual(frontier["withdrawn"], 0)
        self.assertLess(frontier["rescans"], outcomes["Replan on every version change"]["rescans"])
        self.assertLess(outcomes["Recheck the chosen box"]["correct"], 384)
