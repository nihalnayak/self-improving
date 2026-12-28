"""Generator filtering, split isolation, failures and real Reasoning Gym smoke checks.

    source env.sh && "$PYTHON" tests/test_gen_rg_data.py
"""

import json
import signal
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from _trace import run
from misc.gen_rg_data import generate, generation_timeout, main, problem_key
from misc.rg_levels import LEVELS
from sgs.tasks import TASKS


def countdown_entry(numbers, target, solution):
    return {"metadata": {"numbers": numbers, "target": target}, "answer": solution}


ENTRIES = [countdown_entry([2, 3, 4], 20, "(2 + 3) * 4"),
           countdown_entry([2, 3, 5], 25, "(2 + 3) * 5")]


def test_filtering_and_split_isolation():
    duplicate = countdown_entry([4, 2, 3], 20, "4 * (2 + 3)")
    invalid = countdown_entry([2, 3, 4], 20, "4 * 5")
    entries = [invalid, ENTRIES[0], duplicate, ENTRIES[1]]
    calls = []

    def factory(task, **kwargs):
        calls.append((task, kwargs))
        return entries

    with patch.dict(sys.modules, {"reasoning_gym.factory": SimpleNamespace(create_dataset=factory)}):
        rows = generate("countdown", [1], [2], max_attempts=4)
        assert len(rows) == 2 and len({problem_key("countdown", p) for p in rows}) == 2
        assert calls[0][1]["max_value"] == LEVELS["countdown"][0]["max_value"]
        # Same puzzle is excluded even with a different level and number ordering.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation.jsonl"
            path.write_text(json.dumps({"numbers": [4, 3, 2], "target": 20, "level": 10}) + "\n")
            rows = generate("countdown", [1], [1], exclude=[path], max_attempts=4)
            assert rows[0]["target"] == 25
    with patch.dict(sys.modules, {"reasoning_gym.factory": SimpleNamespace(create_dataset=lambda *a, **k: ENTRIES)}):
        rows = generate("countdown", [1, 2], [1, 1], max_attempts=2)
        assert len({problem_key("countdown", p) for p in rows}) == 2


def test_sokoban_conversion():
    board = ["+++++", "+*@X+", "+---+", "+++++"]
    entries = [{"metadata": {"gamestr": "\n".join(" ".join(row) for row in board)}, "answer": "R"}]
    with patch.dict(sys.modules, {"reasoning_gym.factory": SimpleNamespace(create_dataset=lambda *a, **k: entries)}):
        rows = generate("sokoban", [1], [1], max_attempts=1)
    assert rows == [{"board": board, "level": 1, "solution": "R"}]
    assert problem_key("sokoban", rows[0]) == problem_key("sokoban", {"board": [" ".join(row) for row in board]})


def test_retry_limits_and_no_partial_output():
    class RetryDataset:
        def __getitem__(self, index):
            if index == 0:
                raise ValueError("Generation exhausted")
            if index == 1:
                raise TimeoutError("Search took too long")
            return ENTRIES[0]

    with patch.dict(sys.modules, {"reasoning_gym.factory": SimpleNamespace(create_dataset=lambda *a, **k: RetryDataset())}):
        assert len(generate("countdown", [1], [1], max_attempts=3)) == 1
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out.jsonl"
            out.write_text("existing output\n")
            try:
                main(["--task", "countdown", "--levels", "1", "--n", "2",
                      "--max-attempts", "3", "--out", str(out)])
            except RuntimeError as error:
                assert "1/2" in str(error)
            else:
                raise AssertionError("Generation should have exhausted its attempt budget")
            assert out.read_text() == "existing output\n"
    previous = signal.getsignal(signal.SIGALRM)
    try:
        with generation_timeout(0.01):
            signal.pause()
    except TimeoutError:
        pass
    else:
        raise AssertionError("Generation timeout did not interrupt the wait")
    assert signal.getsignal(signal.SIGALRM) == previous


def test_cli_validation():
    with tempfile.TemporaryDirectory() as directory:
        out = str(Path(directory) / "out.jsonl")
        base = ["--task", "countdown", "--out", out]
        for args in (["--levels", "0"], ["--levels", "1,1"], ["--levels", "11"],
                     ["--levels", ""], ["--levels", "bad"], ["--n", "0"],
                     ["--n", "1"], ["--levels", "1", "--n", "2", "--max-attempts", "1"],
                     ["--exclude", out]):
            try:
                main(base + args)
            except SystemExit as error:
                assert error.code == 2
            else:
                raise AssertionError(f"Accepted invalid options: {args}")
        assert not Path(out).exists()


def test_reasoning_gym_smoke():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for task, levels in (("countdown", "1,3,10"), ("sokoban", "1,2")):
            validation, training = root / f"{task}_val.jsonl", root / f"{task}_train.jsonl"
            options = ["--task", task, "--levels", levels, "--seed", "42", "--timeout", "10", "--max-attempts", "100"]
            main(options + ["--per-level", "1", "--out", str(validation)])
            # Reuse the same seed to make this a strong test of --exclude.
            n = len(levels.split(",")) * 2 + 1
            main(options + ["--n", str(n), "--exclude", str(validation), "--out", str(training)])
            rows = [json.loads(line) for line in training.read_text().splitlines()]
            problems = TASKS[task].load(training)
            assert len(rows) == len(problems) == n
            counts = Counter(p["level"] for p in problems)
            assert max(counts.values()) - min(counts.values()) <= 1
            keys = {problem_key(task, p) for p in problems}
            assert len(keys) == n
            assert not keys & {problem_key(task, p) for p in TASKS[task].load(validation)}
            for row, p in zip(rows, problems):
                assert TASKS[task].verify("\\boxed{" + row["solution"] + "}", p)
            repeat = root / f"{task}_repeat.jsonl"
            main(options + ["--n", str(n), "--exclude", str(validation), "--out", str(repeat)])
            assert repeat.read_bytes() == training.read_bytes()


if __name__ == "__main__":
    run(globals())
