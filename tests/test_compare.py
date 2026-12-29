"""Paired comparison of two saved runs."""

from __future__ import annotations

import unittest
from dataclasses import replace

from asrbench.compare import compare, render_comparison
from asrbench.manifest import Utterance
from asrbench.report import ResultsError, UtteranceResult, score


def _run(provider: str, wrong: set[int], size: int = 12) -> list[UtteranceResult]:
    """`size` four-word clips; those in `wrong` have one word substituted."""
    rows = []
    for index in range(size):
        utterance = Utterance(
            utt_id=f"u{index:02d}",
            audio_path="unused.wav",
            reference="one two three four",
            language="hi" if index % 2 else "en",
            domain="read-speech",
            dataset="unit-test",
        )
        text = "one two three nope" if index in wrong else "one two three four"
        rows.append(score(utterance, text, provider))
    return rows


class CompareTests(unittest.TestCase):
    def test_point_estimates_and_interval_order(self) -> None:
        stats = compare(_run("a", {0}), _run("b", {0, 1, 2}), resamples=500)
        self.assertAlmostEqual(stats["first"].value, 1 / 48)
        self.assertAlmostEqual(stats["second"].value, 3 / 48)
        self.assertAlmostEqual(stats["gap"].value, 2 / 48)
        for interval in stats.values():
            self.assertLessEqual(interval.low, interval.value)
            self.assertGreaterEqual(interval.high, interval.value)

    def test_identical_runs_have_a_zero_width_gap(self) -> None:
        # Only true when both systems are resampled with the same clips.
        gap = compare(_run("a", {3, 4}), _run("b", {3, 4}), resamples=200)["gap"]
        self.assertEqual((gap.value, gap.low, gap.high), (0.0, 0.0, 0.0))

    def test_row_order_does_not_matter(self) -> None:
        first, second = _run("a", {0}), _run("b", {5})
        self.assertEqual(
            compare(first, second, resamples=100),
            compare(first[::-1], second, resamples=100),
        )

    def test_mismatched_runs_are_refused(self) -> None:
        run = _run("a", set())
        with self.assertRaisesRegex(ResultsError, "different clips: u11"):
            compare(run, run[:-1])
        edited = [replace(run[0], reference="other"), *run[1:]]
        with self.assertRaisesRegex(ResultsError, "different references for u00"):
            compare(run, edited)
        with self.assertRaisesRegex(ResultsError, "empty"):
            render_comparison([], [])

    def test_table_has_a_row_per_language_and_overall(self) -> None:
        table = render_comparison(_run("a", {0}), _run("b", {1}), resamples=50)
        rows = [line.split("|")[1].strip() for line in table.splitlines() if "[" in line]
        self.assertEqual(rows, ["en", "hi", "all"])


if __name__ == "__main__":
    unittest.main()
