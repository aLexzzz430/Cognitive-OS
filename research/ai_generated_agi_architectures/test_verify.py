"""Regression checks for matched probes and paired scoring."""
import contextlib
import io
import json
import unittest

from verify import digest, read_calls, score


class TestControls(unittest.TestCase):
    def setUp(self):
        self.messages = {"east-08-10-full": "east text", "west-08-10-full": "west text"}
        self.rows = [
            dict(model="example", request=key, output_tokens="2", prompt_tokens="90",
                 finish="stop", probe_json=json.dumps(reply), output_sha256=digest(reply),
                 prompt_sha256=digest(text))
            for (key, text), reply in zip(self.messages.items(), ("A", "B"))
        ]

    def read(self, rows):
        return read_calls(rows, self.messages, ["example"], {}, constrained=True)

    def test_missing_or_duplicate(self):
        calls, _ = self.read(self.rows)
        self.assertEqual(len(calls), 2)
        for rows in (self.rows[:1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.read(rows)

    def test_non_letter_even_with_matching_hash(self):
        reply = "A because"
        self.rows[0].update(probe_json=json.dumps(reply), output_sha256=digest(reply))
        with self.assertRaisesRegex(ValueError, "invalid control"):
            self.read(self.rows)

    def test_tampered_control(self):
        for key, value in (("probe_json", '"B"'), ("prompt_sha256", digest("substitution")),
                           ("output_tokens", "13"), ("finish", "length")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read([{**self.rows[0], key: value}, self.rows[1]])

    def test_label_swap(self):
        # A fixed answer scores half on individual queries but solves no pair.
        calls = {("example", f"{name}-{hour}-{departure}-{view}"): "A"
                 for name in ("east", "west") for departure in ("10", "11")
                 for hour, view in (("08", "full"), ("08", "asof"), ("10", "full"))}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(score(["example"], calls), [12, 6, 0, 0, 0, 0])
            calls["example", "east-10-11-full"] = "B with an explanation"
            self.assertEqual(score(["example"], calls), [11, 6, 0, 0, 0, 0])
            self.assertEqual(score(["example"], calls, leading=True), [12, 7, 0, 0, 1, 1])
