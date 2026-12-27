"""Uniqueness sections count valid and invalid generated puzzles separately."""

import json
import tempfile
import unittest
from pathlib import Path

from analysis import analysis_countdown_uniqueness as countdown
from analysis import analysis_sokoban_uniqueness as sokoban


def generation(problem, answer):
    return f"<problem>{json.dumps(problem)}</problem><solution>{answer}</solution>"


class UniquenessTest(unittest.TestCase):
    def test_sections_and_counts_across_iterations(self):
        cases = [
            (countdown, {"numbers": [2, 3, 4], "target": 20},
             {"numbers": [], "target": -1}, "(2+3)*4", "2+3+4"),
            (sokoban, {"board": ["+++++", "+*@X+", "+---+", "+++++"]},
             {"board": ["+++++", "+-@-+", "+---+", "+++++"]}, "R", "D"),
        ]
        for module, valid, invalid, right, wrong in cases:
            with self.subTest(task=module.__name__), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                (run / "samples").mkdir()
                good = generation(valid, right)
                iterations = [
                    [good, good, generation(valid, wrong), generation(invalid, right)],
                    [good + "<problem> </problem>", "malformed", generation(valid, "")],
                ]
                for i, texts in enumerate(iterations):
                    (run / "samples" / f"iter_{i:04d}.json").write_text(json.dumps({
                        "conjectures": [{"completion": text} for text in texts]}))
                counts = module.analyze_run(run)
                self.assertEqual(counts["Valid puzzles"], {
                    "Generated": 7, "Counted pairs": 4, "Excluded": 3,
                    "Unique problems": 1, "Unique answers": 2,
                    "Unique question+answer pairs": 2})
                self.assertEqual(counts["All puzzles (valid and invalid)"], {
                    "Generated": 7, "Counted pairs": 5, "Excluded": 2,
                    "Unique problems": 2, "Unique answers": 2,
                    "Unique question+answer pairs": 3})

    def test_question_normalization_and_answer_text(self):
        first = countdown.parse_pair(generation({"numbers": [2, 2, 3], "target": 7}, "2+2+3"))
        reordered = countdown.parse_pair(generation({"numbers": [3, 2, 2], "target": 7}, "2 + 2 + 3"))
        self.assertEqual(first[0], reordered[0])
        self.assertNotEqual(first[1], reordered[1])
        self.assertNotEqual(first[0], countdown.parse_pair(
            generation({"numbers": [2, 3], "target": 7}, "2+3"))[0])
        board = ["+++++", "+*@X+", "+---+", "+++++"]
        self.assertEqual(sokoban.parse_pair(generation({"board": board}, "R")),
                         sokoban.parse_pair(generation({"board": [" ".join(r) for r in board]}, " R ")))

    def test_empty_runs_and_plot_sections(self):
        for module in (countdown, sokoban):
            with self.subTest(task=module.__name__), tempfile.TemporaryDirectory() as tmp:
                counts = module.analyze_run(Path(tmp))
                self.assertTrue(all(value == 0 for section in counts.values()
                                    for value in section.values()))
                output = Path(tmp) / "uniqueness.png"
                module.plot_results([("L1", counts)], output)
                self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
