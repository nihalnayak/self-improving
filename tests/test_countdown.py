"""Countdown task: JSONL, prompts, exact arithmetic, conjectures and verl rewards.

    source env.sh && "$PYTHON" tests/test_countdown.py
"""

import json
import tempfile
from pathlib import Path

from _trace import benchmark_defs, run, show_prompt
from sgs.tasks import Countdown, TASKS, TASK_BY_SOURCE, parse_countdown

P = {"numbers": [2, 3, 4], "target": 20, "level": 1}


def boxed(expression):
    return "\\boxed{" + expression + "}"


def conjecture(problem, solution):
    return "<problem>" + json.dumps(problem) + "</problem><solution>" + solution + "</solution>"


def test_load_and_prompts():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "countdown.jsonl"
        path.write_text(json.dumps({**P, "answer": "ignored"}) + "\n\n")
        assert Countdown.load(path) == [P]
        for bad in ({**P, "numbers": [True, 3, 4]}, {**P, "target": 0},
                    {**P, "numbers": [2]}, {**P, "level": 0}, {**P, "level": True}):
            path.write_text(json.dumps(bad) + "\n")
            try:
                Countdown.load(path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Accepted invalid problem: {bad}")
    assert Countdown.level(P) == 1
    assert TASKS["countdown"] is TASK_BY_SOURCE["countdown"] is Countdown
    show_prompt("Solver", Countdown.solver_messages(P))
    assert "Numbers: [2, 3, 4]" in Countdown.solver_messages(P)[0]["content"]
    show_prompt("Conjecturer", Countdown.conj_messages(P, 0, 10000))
    show_prompt("Guide", Countdown.guide_messages(P, "Numbers: [2, 3]\nTarget: 5"))


def test_solver_checking():
    examples = [
        (P, "(2 + 3) * 4", True),
        (P, "4 * (3 + 2)", True),
        (P, "2 + 3 + 4", False),
        (P, "4 * 5", False),
        (P, "20", False),
        (P, "(2 + 3) * 4 + 0", False),
        (P, "2 ** 3 + 4", False),
        (P, "(2 + 3) * 4 // 1", False),
        (P, "(2 + 3) * 4.0", False),
        (P, "__import__('os').getcwd()", False),
        (P, "(2 + 3) * 4 # comment", False),
        ({"numbers": [1, 1, 2], "target": 4, "level": 1}, "1 + 1 + 2", True),
        ({"numbers": [1, 1, 2], "target": 4, "level": 1}, "2 + 2", False),
        ({"numbers": [1, 3, 4, 6], "target": 24, "level": 3}, "6 / (1 - 3 / 4)", True),
        ({"numbers": [1, 1, 2], "target": 4, "level": 1}, "2 / (1 - 1)", False),
        ({"numbers": [1000000, 3], "target": 333333, "level": 10}, "1000000 / 3", False),
    ]
    for problem, expression, expected in examples:
        text = boxed(expression)
        assert Countdown.verify(text, problem) is expected, expression
        assert Countdown.check(text, Countdown.answer(problem)) is expected, expression
    assert parse_countdown("<think>" + boxed("0") + "</think>" + boxed("(2 + 3) * 4")) == "(2 + 3) * 4"
    for text in ("(2 + 3) * 4", boxed(""), "\\boxed{(2 + 3) * 4", boxed("1") + boxed("(2 + 3) * 4")):
        assert not Countdown.verify(text, P)


def test_conjectures():
    statement, problem = Countdown.conjecture(conjecture(P, "(2 + 3) * 4"))
    assert problem == P and statement == "Numbers: [2, 3, 4]\nTarget: 20"
    # Model-supplied levels cannot override the inferred envelope.
    _, problem = Countdown.conjecture(conjecture({**P, "level": 10}, "(2 + 3) * 4"))
    assert problem["level"] == 1
    # Acceptance depends on the question, not on the supplied solution.
    for solution in ("4 * 5", "20", "not an expression", ""):
        assert Countdown.conjecture(conjecture(P, solution))[1] == P
    question_only = "<problem>" + json.dumps(P) + "</problem>"
    assert Countdown.conjecture(question_only)[1] == P
    assert Countdown.conjecture(question_only + "<problem> </problem>")[1] == P
    unsolvable = {"numbers": [2, 2], "target": 7, "level": 1}
    assert Countdown.conjecture(conjecture(unsolvable, "2 + 2"))[1] == unsolvable
    for bad, solution in [({"numbers": [True, 3], "target": 4}, "1 + 3"),
                          ({"numbers": [2], "target": 2}, "2"),
                          ({"numbers": [2, 3], "target": 0}, "2 - 3"),
                          ({"numbers": [301, 2], "target": 303}, "301 + 2"),
                          ({"numbers": [1] * 7, "target": 7}, "+".join(["1"] * 7))]:
        assert Countdown.conjecture(conjecture(bad, solution)) == (None, None)
    for text in ("", "<problem>{bad}</problem><solution>1</solution>",
                 "<problem>[]</problem><solution>1</solution>", "<problem>{}</problem>"):
        assert Countdown.conjecture(text) == (None, None)
    _, problem = Countdown.conjecture(conjecture({"numbers": [20, 30, 40], "target": 90}, "20 + 30 + 40"))
    assert problem["level"] == 2


def test_generated_answer_correctness():
    from analysis.analysis_countdown_correctness import correct_generation

    assert correct_generation(conjecture(P, "(2 + 3) * 4"))
    for solution in ("4 * 5", "20", "not an expression", ""):
        assert not correct_generation(conjecture(P, solution))
    assert not correct_generation("<problem>" + json.dumps(P) + "</problem>")
    assert not correct_generation("malformed generation")


def test_verl_path():
    import pandas as pd
    # Exercise the actual data/reward functions without importing GPU workers.
    write_parquet, compute_score = benchmark_defs("sgs/solver_simple.py", ["write_parquet", "compute_score"])
    compute_score.__globals__["TASK_BY_SOURCE"] = TASK_BY_SOURCE
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "val.parquet"
        write_parquet([P], path, Countdown, source_prefix="val_")
        row = pd.read_parquet(path).iloc[0]
    gold = row.reward_model["ground_truth"]
    assert isinstance(gold, str) and json.loads(gold) == {"numbers": [2, 3, 4], "target": 20}
    assert row.prompt[0]["content"] == Countdown.solver_messages(P)[0]["content"]
    assert row.data_source == "val_countdown_len_1"
    for source in ("countdown_len_1", row.data_source):
        assert compute_score(source, boxed("(2 + 3) * 4"), gold) == 1.0
        assert compute_score(source, boxed("4 * 5"), gold) == 0.0


if __name__ == "__main__":
    run(globals())
