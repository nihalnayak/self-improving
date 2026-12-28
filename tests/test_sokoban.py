"""Sokoban task: JSONL, prompts, move replay, conjectures and verl rewards.

    source env.sh && "$PYTHON" tests/test_sokoban.py
"""

import json
import tempfile
from pathlib import Path

from _trace import benchmark_defs, run, show_prompt
from sgs.tasks import Sokoban, TASKS, TASK_BY_SOURCE, parse_sokoban

P = {"board": ["+++++", "+*@X+", "+---+", "+++++"], "level": 1}


def boxed(moves):
    return "\\boxed{" + moves + "}"


def conjecture(problem, solution):
    return "<problem>" + json.dumps(problem) + "</problem><solution>" + solution + "</solution>"


def test_load_and_prompts():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "sokoban.jsonl"
        path.write_text(json.dumps({**P, "answer": "ignored"}) + "\n\n")
        assert Sokoban.load(path) == [P]
        spaced = {**P, "board": [" ".join(row) for row in P["board"]]}
        path.write_text(json.dumps(spaced) + "\n")
        assert Sokoban.load(path) == [P]
        for bad in ({**P, "level": 0}, {**P, "level": True},
                    {**P, "board": ["+++++", "+*@X", "+---+", "+++++"]},
                    {**P, "board": ["+++++", "+*@-+", "+---+", "+++++"]},
                    {**P, "board": ["+++++", "+*@X+", "+*--+", "+++++"]},
                    {**P, "board": ["+++++", "+*@X-", "+---+", "+++++"]}):
            path.write_text(json.dumps(bad) + "\n")
            try:
                Sokoban.load(path)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Accepted invalid problem: {bad}")
    assert TASKS["sokoban"] is TASK_BY_SOURCE["sokoban"] is Sokoban
    assert Sokoban.level(P) == 1
    show_prompt("Solver", Sokoban.solver_messages(P))
    assert "\n".join(P["board"]) in Sokoban.solver_messages(P)[0]["content"]
    show_prompt("Conjecturer", Sokoban.conj_messages(P, 0, 10000))
    show_prompt("Guide", Sokoban.guide_messages(P, "Board:\n" + "\n".join(P["board"])))


def test_solver_checking():
    for moves, expected in [("R", True), ("DUR", True), ("UR", True),
                            ("D", False), ("L", False), ("LL", False),
                            ("", False), ("r", False), ("R D", False), ("Rgarbage", False)]:
        text = boxed(moves)
        assert Sokoban.verify(text, P) is expected, moves
        assert Sokoban.check(text, Sokoban.answer(P)) is expected, moves
    assert parse_sokoban("<think>" + boxed("D") + "</think>" + boxed("R")) == "R"
    assert not Sokoban.verify("R", P)
    assert not Sokoban.verify(boxed("D") + boxed("R"), P)
    # A player on a goal and a box already on a goal keep their goal locations.
    on_goal = {"board": ["++++++", "+%-@-+", "+----+", "++++++"], "level": 1}
    assert Sokoban.verify(boxed("DRRRULL"), on_goal)
    placed_box = {"board": ["+++++++", "+*@X--+", "+--$--+", "+++++++"], "level": 3}
    assert Sokoban.verify(boxed("R"), placed_box)
    # A box cannot be pushed through a wall or another box, and cannot be pulled.
    wall = {"board": ["++++++", "+*@+X+", "+----+", "++++++"], "level": 1}
    assert not Sokoban.verify(boxed("RR"), wall)
    adjacent = {"board": ["+++++++", "+*@@XX+", "+-----+", "+++++++"], "level": 3}
    assert not Sokoban.verify(boxed("RR"), adjacent)
    assert not Sokoban.verify(boxed("L"), P)


def test_conjectures():
    statement, problem = Sokoban.conjecture(conjecture(P, "R"))
    assert problem == P and statement == "Board:\n" + "\n".join(P["board"])
    _, problem = Sokoban.conjecture(conjecture({**P, "level": 7}, "R"))
    assert problem["level"] == 1
    # Acceptance depends on the question, not on the supplied solution.
    for moves in ("D", "R}garbage", "U" * 81 + "R", ""):
        assert Sokoban.conjecture(conjecture(P, moves))[1] == P
    question_only = "<problem>" + json.dumps(P) + "</problem>"
    assert Sokoban.conjecture(question_only)[1] == P
    assert Sokoban.conjecture(question_only + "<problem> </problem>")[1] == P
    unsolvable = {"board": ["+++++", "+*X@+", "+---+", "+++++"], "level": 1}
    assert Sokoban.conjecture(conjecture(unsolvable, "R"))[1] == unsolvable
    for bad, moves in [({"board": ["+++++", "+*$-+", "+---+", "+++++"]}, "R"),
                       ({"board": ["+++++", "+*@X+", "+*--+", "+++++"]}, "R"),
                       ({"board": ["+++++", "+*@-+", "+---+", "+++++"]}, "R"),
                       ({"board": ["+" * 11, "+*@X------+", "+" * 11]}, "R")]:
        assert Sokoban.conjecture(conjecture(bad, moves)) == (None, None)
    for text in ("", "<problem>{bad}</problem><solution>R</solution>",
                 "<problem>[]</problem><solution>R</solution>", "<problem>{}</problem>"):
        assert Sokoban.conjecture(text) == (None, None)


def test_generated_answer_correctness():
    from analysis.analysis_sokoban_correctness import correct_generation

    assert correct_generation(conjecture(P, "R"))
    assert correct_generation(conjecture(P, "UR"))
    for moves in ("D", "R}garbage", "U" * 81 + "R", ""):
        assert not correct_generation(conjecture(P, moves))
    assert not correct_generation("<problem>" + json.dumps(P) + "</problem>")
    assert not correct_generation("malformed generation")


def test_verl_path():
    import pandas as pd
    # Exercise the actual data/reward functions without importing GPU workers.
    write_parquet, compute_score = benchmark_defs("sgs/solver_simple.py", ["write_parquet", "compute_score"])
    compute_score.__globals__["TASK_BY_SOURCE"] = TASK_BY_SOURCE
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "val.parquet"
        write_parquet([P], path, Sokoban, source_prefix="val_")
        row = pd.read_parquet(path).iloc[0]
    gold = row.reward_model["ground_truth"]
    assert isinstance(gold, str) and json.loads(gold) == {"board": P["board"]}
    assert row.prompt[0]["content"] == Sokoban.solver_messages(P)[0]["content"]
    assert row.data_source == "val_sokoban_len_1"
    for source in ("sokoban_len_1", row.data_source):
        assert compute_score(source, boxed("DUR"), gold) == 1.0
        assert compute_score(source, boxed("D"), gold) == 0.0


if __name__ == "__main__":
    run(globals())
